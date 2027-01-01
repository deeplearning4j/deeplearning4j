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

import org.eclipse.deeplearning4j.llm.tokenizer.ChatTemplate;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Contract tests for {@link NemoChonkFamilyChatTemplate} and {@link ChatTemplate} auto-detection
 * of the official Mistral 5 / NemoChonk chat template.
 */
@Tag(TagNames.BACKEND_FREE)
@DisplayName("NemoChonk (Mistral 5) chat template contract")
class NemoChonkFamilyChatTemplateTest {

    @Test
    @DisplayName("FamilyChatTemplates.nemochonk renders system, tools, reasoning_effort, thinking, tool calls, and results")
    void familyTemplateFullConversation() {
        FamilyChatTemplate tpl = FamilyChatTemplates.forFamily(Family.NEMOCHONK);
        assertEquals(Family.NEMOCHONK, tpl.family());

        String toolsJson = "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Lookup\"}}]";
        FamilyMessage sys = FamilyMessage.builder()
                .role(FamilyMessage.ROLE_SYSTEM)
                .content("You are NemoChonk.")
                .toolsJson(toolsJson)
                .build();
        FamilyMessage user = FamilyMessage.user("Weather in Tokyo?");
        FamilyMessage assistantCall = FamilyMessage.builder()
                .role(FamilyMessage.ROLE_ASSISTANT)
                .reasoningContent("Need to call get_weather.")
                .toolCalls(List.of(new FamilyMessage.ToolCall("call_1", "get_weather", "{\"city\":\"Tokyo\"}")))
                .build();
        FamilyMessage toolRes = FamilyMessage.toolResult("call_1", "{\"temp_c\":18}");
        FamilyMessage userFollow = FamilyMessage.user("Thanks!");

        String rendered = tpl.apply(
                List.of(sys, user, assistantCall, toolRes, userFollow),
                FamilyChatOptions.builder().glmReasoningEffort(FamilyChatOptions.GlmReasoningEffort.MAX).build());

        String expected = "<s>"
                + "[SYSTEM_PROMPT]You are NemoChonk.[/SYSTEM_PROMPT]"
                + "[AVAILABLE_TOOLS]" + toolsJson + "[/AVAILABLE_TOOLS]"
                + "[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS]"
                + "[INST]Weather in Tokyo?[/INST]"
                + "[THINK]Need to call get_weather.[/THINK]"
                + "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Tokyo\"}</s>"
                + "[TOOL_RESULTS]{\"temp_c\":18}[/TOOL_RESULTS]"
                + "[INST]Thanks![/INST]";
        assertEquals(expected, rendered);
    }

    @Test
    @DisplayName("ChatTemplate auto-detects NemoChonk [MODEL_SETTINGS] + [INST] framing instead of Llama-2")
    void chatTemplateAutoDetectsNemoChonk() {
        String rawJinja = "{{- bos_token -}}[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][MODEL_SETTINGS]...[/MODEL_SETTINGS][INST]...[/INST]";
        ChatTemplate ct = new ChatTemplate(rawJinja, "<s>", "</s>");
        assertTrue(ct.isNemoChonkTemplate());

        String out = ct.apply(List.of(
                ChatTemplate.Message.system("Be concise."),
                ChatTemplate.Message.user("Say OK")
        ), true);

        assertEquals(
                "<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Say OK[/INST]",
                out);
    }
}
