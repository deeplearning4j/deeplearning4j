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
 * Mistral 5 / NemoChonk ({@code mistralai/NemoChonk-Nano-95B-A7B-Preview},
 * {@code mistralai/NemoChonk-Flash-422B-A24B-Preview}, {@code ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF})
 * official chat template.
 *
 * <p>Mirrors the official Tekken/Mistral-5 Jinja template verbatim:</p>
 * <ul>
 *   <li>Opens with {@code <s>} when {@code addBosToken} is enabled.</li>
 *   <li>System messages render as {@code [SYSTEM_PROMPT]content[/SYSTEM_PROMPT]}.</li>
 *   <li>Before the first user turn, emits optional {@code [AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]}
 *       and {@code [MODEL_SETTINGS]{"reasoning_effort":"high"}[/MODEL_SETTINGS]} (supporting
 *       {@code low}, {@code high}, {@code max} via {@link FamilyChatOptions#getGlmReasoningEffort()}
 *       or defaulting to {@code high}).</li>
 *   <li>Consecutive user messages merge inside a single {@code [INST]...[/INST]} block separated
 *       by {@code \n\n}.</li>
 *   <li>Assistant messages emit optional {@code [THINK]reasoning[/THINK]}, answer text,
 *       {@code [TOOL_CALLS]name[ARGS]arguments} for each tool call, and close with {@code </s>}.</li>
 *   <li>Tool responses emit {@code [TOOL_RESULTS]content[/TOOL_RESULTS]} ordered by the preceding
 *       assistant's tool call IDs when present.</li>
 * </ul>
 */
public final class NemoChonkFamilyChatTemplate implements FamilyChatTemplate {

    public static final String BOS_TOKEN = "<s>";
    public static final String EOS_TOKEN = "</s>";
    public static final String SYSTEM_START = "[SYSTEM_PROMPT]";
    public static final String SYSTEM_END = "[/SYSTEM_PROMPT]";
    public static final String AVAILABLE_TOOLS_START = "[AVAILABLE_TOOLS]";
    public static final String AVAILABLE_TOOLS_END = "[/AVAILABLE_TOOLS]";
    public static final String MODEL_SETTINGS_START = "[MODEL_SETTINGS]";
    public static final String MODEL_SETTINGS_END = "[/MODEL_SETTINGS]";
    public static final String INST_START = "[INST]";
    public static final String INST_END = "[/INST]";
    public static final String THINK_START = "[THINK]";
    public static final String THINK_END = "[/THINK]";
    public static final String TOOL_CALLS = "[TOOL_CALLS]";
    public static final String ARGS = "[ARGS]";
    public static final String TOOL_RESULTS_START = "[TOOL_RESULTS]";
    public static final String TOOL_RESULTS_END = "[/TOOL_RESULTS]";

    private static final NemoChonkFamilyChatTemplate INSTANCE = new NemoChonkFamilyChatTemplate();

    private NemoChonkFamilyChatTemplate() {
    }

    public static NemoChonkFamilyChatTemplate instance() {
        return INSTANCE;
    }

    @Override
    public Family family() {
        return Family.NEMOCHONK;
    }

    @Override
    public String apply(List<FamilyMessage> messages, FamilyChatOptions options) {
        if (messages == null || messages.isEmpty()) {
            throw new IllegalArgumentException("NemoChonk chat template requires at least one message");
        }
        FamilyChatOptions opts = options != null ? options : FamilyChatOptions.defaults();
        StringBuilder sb = new StringBuilder();
        if (opts.isAddBosToken()) {
            sb.append(BOS_TOKEN);
        }

        // Collect toolsJson attached to the first system/developer message (matching DeepSeek/Qwen convention).
        String toolsJson = null;
        for (FamilyMessage m : messages) {
            if (m.getToolsJson() != null && !m.getToolsJson().isEmpty()) {
                toolsJson = m.getToolsJson();
                break;
            }
        }

        boolean firstUser = true;
        boolean hasText = false;
        List<FamilyMessage.ToolCall> pendingCalls = new ArrayList<>();
        List<FamilyMessage> pendingResults = new ArrayList<>();

        int n = messages.size();
        for (int i = 0; i < n; i++) {
            FamilyMessage msg = messages.get(i);
            String role = msg.getRole();
            boolean first = (i == 0) || !messages.get(i - 1).getRole().equals(role);
            boolean last = (i == n - 1) || !messages.get(i + 1).getRole().equals(role);

            if (first || FamilyMessage.ROLE_SYSTEM.equals(role) || FamilyMessage.ROLE_DEVELOPER.equals(role)) {
                hasText = false;
            }

            if (FamilyMessage.ROLE_SYSTEM.equals(role) || FamilyMessage.ROLE_DEVELOPER.equals(role)) {
                sb.append(SYSTEM_START);
                hasText = appendContent(sb, msg.getContent(), hasText);
                sb.append(SYSTEM_END);
            } else if (FamilyMessage.ROLE_USER.equals(role)) {
                if (firstUser) {
                    firstUser = false;
                    if (toolsJson != null && !toolsJson.isEmpty()) {
                        sb.append(AVAILABLE_TOOLS_START).append(toolsJson).append(AVAILABLE_TOOLS_END);
                    }
                    String effort = resolveEffort(opts);
                    sb.append(MODEL_SETTINGS_START)
                            .append("{\"reasoning_effort\": \"").append(effort).append("\"}")
                            .append(MODEL_SETTINGS_END);
                }
                if (first) {
                    sb.append(INST_START);
                }
                hasText = appendContent(sb, msg.getContent(), hasText);
                if (last) {
                    sb.append(INST_END);
                }
            } else if (FamilyMessage.ROLE_ASSISTANT.equals(role)) {
                if (msg.getReasoningContent() != null && !msg.getReasoningContent().isEmpty()) {
                    sb.append(THINK_START).append(msg.getReasoningContent()).append(THINK_END);
                    hasText = false;
                }
                hasText = appendContent(sb, msg.getContent(), hasText);
                if (first) {
                    pendingCalls.clear();
                }
                if (msg.getToolCalls() != null && !msg.getToolCalls().isEmpty()) {
                    pendingCalls.addAll(msg.getToolCalls());
                }
                if (last) {
                    for (FamilyMessage.ToolCall call : pendingCalls) {
                        String args = (call.getArgumentsJson() == null || call.getArgumentsJson().isEmpty())
                                ? "{}" : call.getArgumentsJson();
                        sb.append(TOOL_CALLS).append(call.getName()).append(ARGS).append(args);
                    }
                    sb.append(EOS_TOKEN);
                }
            } else if (FamilyMessage.ROLE_TOOL.equals(role)) {
                pendingResults.add(msg);
                if (last) {
                    List<String> callIds = new ArrayList<>();
                    for (FamilyMessage.ToolCall call : pendingCalls) {
                        if (call.getId() != null && !call.getId().isEmpty()) {
                            callIds.add(call.getId());
                        }
                    }
                    for (String id : callIds) {
                        for (FamilyMessage res : pendingResults) {
                            if (id.equals(res.getToolCallId())) {
                                sb.append(TOOL_RESULTS_START).append(res.getContent()).append(TOOL_RESULTS_END);
                            }
                        }
                    }
                    for (FamilyMessage res : pendingResults) {
                        if (res.getToolCallId() == null || res.getToolCallId().isEmpty()
                                || !callIds.contains(res.getToolCallId())) {
                            sb.append(TOOL_RESULTS_START).append(res.getContent()).append(TOOL_RESULTS_END);
                        }
                    }
                    pendingResults.clear();
                    pendingCalls.clear();
                }
            } else {
                throw new IllegalArgumentException("Unsupported role for NemoChonk template: " + role);
            }
        }
        return sb.toString();
    }

    private static boolean appendContent(StringBuilder sb, String content, boolean hasText) {
        if (content != null && !content.isEmpty()) {
            if (hasText) {
                sb.append("\n\n");
            }
            sb.append(content);
            return true;
        }
        return hasText;
    }

    private static String resolveEffort(FamilyChatOptions opts) {
        if (!opts.isEnableThinking()) {
            return "low";
        }
        if (opts.getGlmReasoningEffort() != null) {
            String name = opts.getGlmReasoningEffort().name().toLowerCase(Locale.ROOT);
            if ("low".equals(name) || "high".equals(name) || "max".equals(name)) {
                return name;
            }
        }
        return "high";
    }
}
