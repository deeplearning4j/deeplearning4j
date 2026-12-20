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

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Meta Muse Glimmer 1.0 / 1.5 ({@code meta-models/Muse-Glimmer-1.5-30B}) chat template.
 *
 * <p>Mirrors the official {@code chat_template.jinja} published in
 * {@code meta-models/Muse-Glimmer-1.5-30B}:</p>
 * <ul>
 *   <li>Opens with {@code <|begin_of_text|>} when {@code addBosToken} is enabled.</li>
 *   <li>Always emits a {@code <|start|>system<|message|>...<|eot|>} block with the model
 *       identity, knowledge cutoff ({@code 2026-02-28}), optional caller system instructions
 *       (normalizing "Reasoning effort" to "Reasoning strength"), default reasoning strength
 *       ({@code Reasoning strength: 512.}), and valid recipients block.</li>
 *   <li>Neutralizes control sequences ({@code <|} -> {@code < |}, {@code <image>} -> {@code < image>},
 *       {@code <video>} -> {@code < video>}) in caller-supplied text.</li>
 *   <li>Renders user messages as {@code <|start|>user<|message|>content<|eot|>}, assistant
 *       reasoning as {@code <|start|>assistant to=self<|message|>reasoning<|eom|>}, assistant
 *       answers as {@code <|start|>assistant to=user<|message|>content<|eot|>}, and generation
 *       prompt as {@code <|start|>assistant}.</li>
 * </ul>
 */
public final class MuseGlimmerFamilyChatTemplate implements FamilyChatTemplate {

    public static final String BOS_TOKEN = "<|begin_of_text|>";
    public static final String START = "<|start|>";
    public static final String MESSAGE = "<|message|>";
    public static final String EOT = "<|eot|>";
    public static final String EOM = "<|eom|>";
    public static final String DEFAULT_CUTOFF_DATE = "2026-02-28";

    private static final String DEFAULT_IDENTITY =
            "You are an open source large language model trained by Meta Superintelligence Labs";

    private static final String VALID_RECIPIENTS_NO_TOOLS =
            "Use the appropriate recipient for each message:\n\n"
                    + "- \"self\": private reasoning and tool planning.\n"
                    + "- \"commentary\": user-visible intermediate updates while the assistant will continue working, "
                    + "including messages sent to the user before or between tool calls.\n"
                    + "- \"user\": messages that end the assistant turn, such as a completed response or clarification "
                    + "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
                    + "# Valid recipients: \"self\", \"commentary\", \"user\".";

    private static final MuseGlimmerFamilyChatTemplate INSTANCE = new MuseGlimmerFamilyChatTemplate();

    public static MuseGlimmerFamilyChatTemplate instance() {
        return INSTANCE;
    }

    @Override
    public Family family() {
        return Family.MUSE_GLIMMER;
    }

    @Override
    public String apply(List<FamilyMessage> messages, FamilyChatOptions options) {
        if (messages == null || messages.isEmpty()) {
            throw new IllegalArgumentException("Muse Glimmer chat template requires at least one message");
        }
        FamilyChatOptions opts = options != null ? options : FamilyChatOptions.defaults();
        StringBuilder sb = new StringBuilder();
        if (opts.isAddBosToken()) {
            sb.append(BOS_TOKEN);
        }

        String instructions = null;
        int startIdx = 0;
        FamilyMessage first = messages.get(0);
        if (FamilyMessage.ROLE_SYSTEM.equals(first.getRole()) || "developer".equals(first.getRole())) {
            instructions = normalizeReasoningStrength(escape(first.getContent()));
            startIdx = 1;
        }

        List<String> sysParts = new ArrayList<>();
        sysParts.add(DEFAULT_IDENTITY);
        sysParts.add("Knowledge cutoff: " + DEFAULT_CUTOFF_DATE + ".");
        if (instructions != null && !instructions.isEmpty()) {
            sysParts.add(instructions);
        }
        if (instructions == null || !instructions.toLowerCase(Locale.ROOT).contains("reasoning strength:")) {
            sysParts.add("Reasoning strength: " + reasoningStrength(opts) + ".");
        }
        sysParts.add(VALID_RECIPIENTS_NO_TOOLS);

        sb.append(START).append("system").append(MESSAGE)
                .append(String.join("\n\n", sysParts))
                .append(EOT);

        for (int i = startIdx; i < messages.size(); i++) {
            FamilyMessage msg = messages.get(i);
            String role = msg.getRole();
            if (FamilyMessage.ROLE_SYSTEM.equals(role) || "developer".equals(role)) {
                sb.append(START).append(role).append(MESSAGE)
                        .append(escape(msg.getContent()))
                        .append(EOT);
            } else if (FamilyMessage.ROLE_USER.equals(role)) {
                sb.append(START).append("user").append(MESSAGE)
                        .append(escape(msg.getContent()))
                        .append(EOT);
            } else if (FamilyMessage.ROLE_TOOL.equals(role)) {
                String tname = msg.getToolCallId() != null && !msg.getToolCallId().isEmpty()
                        ? msg.getToolCallId() : "tool";
                sb.append(START).append("tool ").append(escapeHeader(tname)).append(MESSAGE)
                        .append("<tool_output name=\"").append(escapeAttr(tname)).append("\">\n")
                        .append(escape(msg.getContent()))
                        .append("\n</tool_output>").append(EOT);
            } else if (FamilyMessage.ROLE_ASSISTANT.equals(role)) {
                String reasoning = msg.getReasoningContent();
                if (reasoning != null && !reasoning.isEmpty()) {
                    sb.append(START).append("assistant to=self").append(MESSAGE)
                            .append(escape(reasoning))
                            .append(EOM);
                }
                String body = escape(msg.getContent());
                if (!body.isEmpty() || reasoning == null || reasoning.isEmpty()) {
                    sb.append(START).append("assistant to=user").append(MESSAGE)
                            .append(body)
                            .append(EOT);
                }
            } else {
                throw new IllegalArgumentException("Muse Glimmer chat template does not support role: " + role);
            }
        }

        if (opts.isAddGenerationPrompt()) {
            sb.append(START).append("assistant");
        }
        return sb.toString();
    }

    private static int reasoningStrength(FamilyChatOptions opts) {
        if (!opts.isEnableThinking()) {
            return 8;
        }
        switch (opts.getQwenReasoningEffort()) {
            case LOW:
                return 8;
            case MEDIUM:
                return 32;
            case HIGH:
                return 256;
            case XHIGH:
            default:
                return 512;
        }
    }

    private static String normalizeReasoningStrength(String text) {
        return text
                .replace("Reasoning effort", "Reasoning strength")
                .replace("Reasoning Effort", "Reasoning Strength")
                .replace("reasoning effort", "reasoning strength")
                .replace("REASONING EFFORT", "REASONING STRENGTH");
    }

    static String escape(String value) {
        if (value == null) {
            return "";
        }
        return value
                .replace("<|", "< |")
                .replace("<image>", "< image>")
                .replace("<video>", "< video>");
    }

    private static String escapeHeader(String value) {
        return escape(value).replace("\r", " ").replace("\n", " ");
    }

    private static String escapeAttr(String value) {
        return escapeHeader(value)
                .replace("&", "&amp;")
                .replace("\"", "&quot;")
                .replace("'", "&#39;")
                .replace("<", "&lt;")
                .replace(">", "&gt;");
    }
}
