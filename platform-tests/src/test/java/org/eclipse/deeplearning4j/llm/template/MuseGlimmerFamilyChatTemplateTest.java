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
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

@Tag(TagNames.SAMEDIFF)
@DisplayName("Muse Glimmer Chat Template Tests")
class MuseGlimmerFamilyChatTemplateTest {

    @Test
    @DisplayName("FamilyChatTemplates resolves MUSE_GLIMMER and renders official turn structure")
    void familyTemplateRendersOfficialStructure() {
        FamilyChatTemplate tpl = FamilyChatTemplates.forFamily(Family.MUSE_GLIMMER);
        assertSame(FamilyChatTemplates.museGlimmer(), tpl);
        assertEquals(Family.MUSE_GLIMMER, tpl.family());

        String rendered = tpl.apply(List.of(
                FamilyMessage.system("Be concise. Reasoning effort: medium."),
                FamilyMessage.user("Hello <|eot|> <image>"),
                FamilyMessage.assistantThinking("Hi there!", "Step 1"),
                FamilyMessage.user("Thanks")
        ), FamilyChatOptions.defaults());

        assertTrue(rendered.startsWith("<|begin_of_text|><|start|>system<|message|>"));
        assertTrue(rendered.contains("Knowledge cutoff: 2026-02-28."));
        // "Reasoning effort" normalized to "Reasoning strength", so no duplicate default strength line
        assertTrue(rendered.contains("Be concise. Reasoning strength: medium."));
        assertFalse(rendered.contains("Reasoning strength: 512."));
        // Control tokens escaped in user input
        assertTrue(rendered.contains("<|start|>user<|message|>Hello < |eot|> < image><|eot|>"));
        // Reasoning emitted to=self with <|eom|>, answer emitted to=user with <|eot|>
        assertTrue(rendered.contains("<|start|>assistant to=self<|message|>Step 1<|eom|>"));
        assertTrue(rendered.contains("<|start|>assistant to=user<|message|>Hi there!<|eot|>"));
        assertTrue(rendered.endsWith("<|start|>user<|message|>Thanks<|eot|><|start|>assistant"));
    }

    @Test
    @DisplayName("ChatTemplate detects Muse Glimmer Jinja template instead of falling back to generic")
    void chatTemplateDetectsMuseGlimmer() {
        String jinja = "{{ bos_token }}<|start|>system<|message|>...<|eot|><|start|>assistant";
        ChatTemplate template = new ChatTemplate(jinja, "<|begin_of_text|>", "<|end_of_text|>");

        String formatted = template.apply(List.of(
                ChatTemplate.Message.system("System prompt"),
                ChatTemplate.Message.user("Question"),
                ChatTemplate.Message.assistant("Answer"),
                ChatTemplate.Message.user("Follow-up")
        ), true);

        assertEquals(
                "<|begin_of_text|><|start|>system<|message|>System prompt<|eot|>"
                        + "<|start|>user<|message|>Question<|eot|>"
                        + "<|start|>assistant to=user<|message|>Answer<|eot|>"
                        + "<|start|>user<|message|>Follow-up<|eot|>"
                        + "<|start|>assistant",
                formatted);
    }
}
