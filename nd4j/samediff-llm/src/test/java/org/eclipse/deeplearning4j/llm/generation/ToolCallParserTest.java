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
package org.eclipse.deeplearning4j.llm.generation;

import org.eclipse.deeplearning4j.llm.generation.constraint.NativeToolCallConstraint;
import org.eclipse.deeplearning4j.llm.generation.constraint.XmlToolCallConstraint;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.tokenizer.ChatTemplate;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class ToolCallParserTest {
    private static final List<ChatTemplate.Tool> TOOLS = List.of(
            ChatTemplate.Tool.function(
                    "search_graph",
                    "Search the graph",
                    Map.of(
                            "type", "object",
                            "properties", Map.of("query", Map.of(
                                    "type", "string",
                                    "enum", List.of("M. Chen"))),
                            "required", List.of("query"))));
    private static final List<ChatTemplate.Tool> ENTITY_TOOLS = List.of(
            ChatTemplate.Tool.function(
                    "submit_entities",
                    "Submit extracted entities",
                    Map.of(
                            "type", "object",
                            "properties", Map.of("names", Map.of(
                                    "type", "array",
                                    "minItems", 1,
                                    "maxItems", 4,
                                    "uniqueItems", true,
                                    "items", Map.of(
                                            "type", "string",
                                            "maxLength", 32))),
                            "required", List.of("names"))));
    private static final List<ChatTemplate.Tool> UNBOUNDED_QUERY_TOOLS = List.of(
            ChatTemplate.Tool.function(
                    "search_graph",
                    "Search the graph",
                    Map.of(
                            "type", "object",
                            "properties", Map.of("query", Map.of("type", "string")),
                            "required", List.of("query"))));

    @Test
    void parsesJsonEnvelopeAndRetainsContent() {
        String raw = "{\"tool_calls\":[{\"id\":\"call_1\",\"function\":"
                + "{\"name\":\"search_graph\",\"arguments\":{\"query\":\"M. Chen\"}}}]}";
        ToolCallParser.ParseResult result = ToolCallParser.parse(raw, TOOLS);

        assertEquals(1, result.getToolCalls().size());
        assertEquals("call_1", result.getToolCalls().get(0).getId());
        assertEquals("search_graph", result.getToolCalls().get(0).getName());
        assertEquals("M. Chen", result.getToolCalls().get(0).getArguments().get("query"));
        assertEquals("", result.getContent());
        assertTrue(result.getErrors().isEmpty());
    }

    @Test
    void requiredJsonModeRejectsMissingCanonicalEnvelopeWithoutTokenSniffing() {
        ToolCallParser.ParseResult result = ToolCallParser.parse(
                "search_graph(query='M. Chen')", TOOLS,
                ChatTemplate.ToolCallFormat.JSON, ChatTemplate.ToolChoice.REQUIRED);

        assertTrue(result.getToolCalls().isEmpty());
        assertFalse(result.getErrors().isEmpty());
    }

    @Test
    void decodesEscapedStringsInLfmNativeArguments() {
        ToolCallParser.ParseResult result = ToolCallParser.parse(
                "<|tool_call_start|>[search_graph("
                        + "query=\"The status is \\\"Do not use\\\".\")]<|tool_call_end|>",
                UNBOUNDED_QUERY_TOOLS, ChatTemplate.ToolCallFormat.NATIVE);

        assertEquals(1, result.getToolCalls().size());
        assertEquals("The status is \"Do not use\".",
                result.getToolCalls().get(0).getArguments().get("query"));
        assertTrue(result.getErrors().isEmpty());
    }

    @Test
    void parsesTemplateDeclaredXmlFunctionEnvelope() {
        String raw = "I found two explicit entities.\n<tool_call>\n"
                + "<function=submit_entities>\n"
                + "<parameter=names>\n[\"M. Chen\",\"J. Park\"]\n"
                + "</parameter>\n</function>\n</tool_call>";

        ToolCallParser.ParseResult result = ToolCallParser.parse(
                raw, ENTITY_TOOLS, ChatTemplate.ToolCallFormat.XML,
                ChatTemplate.ToolChoice.REQUIRED);

        assertEquals("I found two explicit entities.", result.getContent());
        assertEquals(1, result.getToolCalls().size());
        assertEquals("submit_entities", result.getToolCalls().get(0).getName());
        assertEquals(List.of("M. Chen", "J. Park"),
                result.getToolCalls().get(0).getArguments().get("names"));
        assertTrue(result.getErrors().isEmpty());
    }

    @Test
    void rejectsIncompleteOrSchemaInvalidXmlFunctionEnvelope() {
        ToolCallParser.ParseResult incomplete = ToolCallParser.parse(
                "<tool_call>\n<function=submit_entities>\n"
                        + "<parameter=names>\n[\"M. Chen\"]\n</parameter>",
                ENTITY_TOOLS, ChatTemplate.ToolCallFormat.XML,
                ChatTemplate.ToolChoice.REQUIRED);
        ToolCallParser.ParseResult duplicate = ToolCallParser.parse(
                "<tool_call>\n<function=submit_entities>\n"
                        + "<parameter=names>\n[\"M. Chen\",\"M. Chen\"]\n"
                        + "</parameter>\n</function>\n</tool_call>",
                ENTITY_TOOLS, ChatTemplate.ToolCallFormat.XML,
                ChatTemplate.ToolChoice.REQUIRED);

        assertEquals(List.of("incomplete XML tool-call envelope"), incomplete.getErrors());
        assertTrue(duplicate.getToolCalls().isEmpty());
        assertTrue(duplicate.getErrors().get(0).contains("unique items"));
    }

    @Test
    void ignoresSchemaDeclarationsAndReportsUndeclaredCalls() {
        ToolCallParser.ParseResult declaration = ToolCallParser.parse(
                "function search_graph(query: string) -> object", TOOLS);
        assertTrue(declaration.getToolCalls().isEmpty());

        ToolCallParser.ParseResult undeclared = ToolCallParser.parse(
                "{\"tool\":\"delete_everything\",\"args\":{}}", TOOLS);
        assertTrue(undeclared.getToolCalls().isEmpty());
        assertFalse(undeclared.getErrors().isEmpty());
    }

    @Test
    void rejectsMalformedJsonEnvelopeWithoutInventingCall() {
        ToolCallParser.ParseResult result = ToolCallParser.parse(
                "{\"tool\":\"search_graph\",\"args\":", TOOLS);
        assertTrue(result.getToolCalls().isEmpty());
        assertFalse(result.getErrors().isEmpty());
    }

    @Test
    void reportsMalformedNativeEnvelopeInsteadOfSilentlyIgnoringIt() {
        ToolCallParser.ParseResult result = ToolCallParser.parse(
                "<|tool_call_start|>[search_g_g_graph(query=\"M. Chen\")]"
                        + "<|tool_call_end|>",
                TOOLS, ChatTemplate.ToolCallFormat.NATIVE);

        assertTrue(result.getToolCalls().isEmpty());
        assertEquals(List.of("undeclared tool search_g_g_graph"),
                result.getErrors());
    }

    @Test
    void rejectsTruncatedNativeCallsWithoutRecoveringInnerPythonFragments() {
        List<String> malformed = List.of(
                "<|tool_call_start|>[submit_entities(names=\"submit_entities()"
                        + "<|endoftext|><|startoftext|>",
                "<|tool_call_start|>[submit_entities( names=\"submit_entities. "
                        + "I will now submit the distinct entities...");

        for (String raw : malformed) {
            ToolCallParser.ParseResult result = ToolCallParser.parse(
                    raw, ENTITY_TOOLS, ChatTemplate.ToolCallFormat.NATIVE);
            assertTrue(result.getToolCalls().isEmpty(), raw);
            assertEquals(List.of("incomplete native tool-call envelope"),
                    result.getErrors(), raw);
        }
    }

    @Test
    void rejectsClosedNativeEnvelopeWithUnterminatedArgumentString() {
        ToolCallParser.ParseResult result = ToolCallParser.parse(
                "<|tool_call_start|>[submit_entities(names=\"truncated)]"
                        + "<|tool_call_end|>",
                ENTITY_TOOLS, ChatTemplate.ToolCallFormat.NATIVE);

        assertTrue(result.getToolCalls().isEmpty());
        assertEquals(List.of("invalid arguments for tool submit_entities"),
                result.getErrors());
    }

    @Test
    void configuredFormatsNeverFallThroughToAnotherProtocol() {
        String json = "{\"tool\":\"search_graph\",\"args\":{\"query\":\"M. Chen\"}}";
        String nativeCall = "<|tool_call_start|>[search_graph(query=\"M. Chen\")]"
                + "<|tool_call_end|>";
        String barePython = "search_graph(query='M. Chen')";

        ToolCallParser.ParseResult nativeRejectsJson = ToolCallParser.parse(
                json, TOOLS, ChatTemplate.ToolCallFormat.NATIVE,
                ChatTemplate.ToolChoice.REQUIRED);
        ToolCallParser.ParseResult nativeRejectsBarePython = ToolCallParser.parse(
                barePython, TOOLS, ChatTemplate.ToolCallFormat.NATIVE);
        ToolCallParser.ParseResult jsonRejectsNative = ToolCallParser.parse(
                nativeCall, TOOLS, ChatTemplate.ToolCallFormat.JSON,
                ChatTemplate.ToolChoice.REQUIRED);
        ToolCallParser.ParseResult jsonRejectsBarePython = ToolCallParser.parse(
                barePython, TOOLS, ChatTemplate.ToolCallFormat.JSON);

        assertTrue(nativeRejectsJson.getToolCalls().isEmpty());
        assertFalse(nativeRejectsJson.getErrors().isEmpty());
        assertTrue(nativeRejectsBarePython.getToolCalls().isEmpty());
        assertTrue(jsonRejectsNative.getToolCalls().isEmpty());
        assertFalse(jsonRejectsNative.getErrors().isEmpty());
        assertTrue(jsonRejectsBarePython.getToolCalls().isEmpty());
    }

    @Test
    void callsCannotExecuteWithoutADeclaration() {
        ToolCallParser.ParseResult json = ToolCallParser.parse(
                "{\"tool\":\"search_graph\",\"args\":{\"query\":\"M. Chen\"}}",
                List.of(), ChatTemplate.ToolCallFormat.JSON);
        ToolCallParser.ParseResult nativeCall = ToolCallParser.parse(
                "<|tool_call_start|>[search_graph(query=\"M. Chen\")]<|tool_call_end|>",
                List.of(), ChatTemplate.ToolCallFormat.NATIVE);

        assertTrue(json.getToolCalls().isEmpty());
        assertEquals(List.of("undeclared tool search_graph"), json.getErrors());
        assertTrue(nativeCall.getToolCalls().isEmpty());
        assertEquals(List.of("undeclared tool search_graph"), nativeCall.getErrors());
    }

    @Test
    void requiredNativeChatDerivesExactToolConstraint() {
        ChatTemplate.Request request = ChatTemplate.Request.builder()
                .messages(List.of(ChatTemplate.Message.user("Search")))
                .tools(TOOLS)
                .toolCallFormat(ChatTemplate.ToolCallFormat.NATIVE)
                .toolChoice(ChatTemplate.ToolChoice.REQUIRED)
                .build();
        SamplingConfig base = SamplingConfig.greedy();

        SamplingConfig resolved = GenerationPipeline.samplingForChat(request, base);

        assertFalse(base.hasConstraint());
        assertTrue(resolved.hasConstraint());
        assertEquals(NativeToolCallConstraint.TYPE,
                resolved.getConstraintConfig().getType());
        assertEquals(List.of("search_graph"),
                resolved.getConstraintConfig().getToolNames());
        assertEquals(Map.of("search_graph", List.of("query")),
                resolved.getConstraintConfig().getToolArgumentNames());
        assertEquals(Map.of("search_graph", Map.of("query", List.of("M. Chen"))),
                resolved.getConstraintConfig().getToolArgumentValues());
        assertTrue(resolved.getConstraintConfig().buildConstraint().isAccepting(
                "<|tool_call_start|>[search_graph(query=\"M. Chen\")]"
                        + "<|tool_call_end|>"));
        assertFalse(resolved.getConstraintConfig().buildConstraint().isAccepting(
                "<|tool_call_start|>[search_graph(other=\"M. Chen\")]"
                        + "<|tool_call_end|>"));
        assertFalse(resolved.getConstraintConfig().buildConstraint().isAccepting(
                "<|tool_call_start|>[search_graph(query=\"Someone else\")]"
                        + "<|tool_call_end|>"));
    }

    @Test
    void requiredXmlChatDerivesTemplateProtocolConstraint() {
        ChatTemplate.Request request = ChatTemplate.Request.builder()
                .messages(List.of(ChatTemplate.Message.user("Extract")))
                .tools(ENTITY_TOOLS)
                .toolCallFormat(ChatTemplate.ToolCallFormat.XML)
                .toolChoice(ChatTemplate.ToolChoice.REQUIRED)
                .build();

        SamplingConfig resolved =
                GenerationPipeline.samplingForChat(request, SamplingConfig.greedy());
        assertEquals(XmlToolCallConstraint.TYPE,
                resolved.getConstraintConfig().getType());
        var constraint = resolved.getConstraintConfig().buildConstraint();
        String valid = "<tool_call>\n<function=submit_entities>\n"
                + "<parameter=names>\n[\"M. Chen\",\"J. Park\"]\n"
                + "</parameter>\n</function>\n</tool_call>";
        String invalid = "<tool_call>\n<function=submit_entities>\n"
                + "<parameter=names>\n[\"M. Chen\",\"M. Chen\"]\n"
                + "</parameter>\n</function>\n</tool_call>";

        assertTrue(constraint.isAccepting(valid));
        assertFalse(constraint.isAccepting(invalid));
        assertFalse(constraint.canExtend(
                "<tool_call>\n<function=submit_entities>\n<parameter=other>", "\n"));
        String valuePrefix = "<tool_call>\n<function=submit_entities>\n"
                + "<parameter=names>\n";
        assertFalse(constraint.canExtend(valuePrefix, "- PERSON"),
                "array values must be constrained before the closing tag");
        assertTrue(constraint.canExtend(valuePrefix, "[\"M. Chen\""));
        assertFalse(constraint.canExtend(
                valuePrefix + "[\"M. Chen\"", "\n</parameter>\n"),
                "an incomplete schema value must not enter the closing tag");
        String openValue = valuePrefix + "[\"M. Chen\",\"J. Park\"]";
        assertFalse(constraint.canExtend(
                openValue, "\n</parameter=names>\n"));
        assertFalse(constraint.allowsSpecialToken(openValue, "<|im_end|>"));
        assertTrue(constraint.canExtend(openValue, "\n</parameter>\n"));
    }

    @Test
    void requiredNativeChatPreservesArraySchemaDuringTokenMasking() {
        ChatTemplate.Request request = ChatTemplate.Request.builder()
                .messages(List.of(ChatTemplate.Message.user("Extract")))
                .tools(ENTITY_TOOLS)
                .toolCallFormat(ChatTemplate.ToolCallFormat.NATIVE)
                .toolChoice(ChatTemplate.ToolChoice.REQUIRED)
                .build();

        SamplingConfig resolved =
                GenerationPipeline.samplingForChat(request, SamplingConfig.greedy());
        assertEquals(ENTITY_TOOLS.get(0).getParameters(),
                resolved.getConstraintConfig().getToolParameterSchemas()
                        .get("submit_entities"));

        var constraint = resolved.getConstraintConfig().buildConstraint();
        String prefix = "<|tool_call_start|>[submit_entities(names=[";
        assertFalse(constraint.canExtend(prefix, "M"),
                "array string items must begin with a JSON string quote");
        assertTrue(constraint.canExtend(prefix, "\"M. Chen\""));
        assertTrue(constraint.isAccepting(
                prefix + "\"M. Chen\",\"J. Park\"])]<|tool_call_end|>"));
        assertFalse(constraint.isAccepting(
                prefix + "\"M. Chen\",\"M. Chen\"])]<|tool_call_end|>"),
                "uniqueItems must reject duplicate entities");
        assertFalse(constraint.canExtend(
                prefix + "\"M. Chen\",", "\"M. Chen\""),
                "the duplicate must be masked before a complete call is emitted");
        assertFalse(constraint.isAccepting(
                prefix + "\"A\",\"B\",\"C\",\"D\",\"E\"])]<|tool_call_end|>"),
                "maxItems must cap runaway arrays");
        assertFalse(constraint.canExtend(
                prefix + "\"A\",\"B\",\"C\",\"D\"", ","),
                "a fifth item separator must be masked at maxItems");
        assertFalse(constraint.isAccepting(
                prefix + "\"" + "x".repeat(33) + "\"])]<|tool_call_end|>"),
                "item maxLength must cap a runaway quoted value");
        assertFalse(constraint.canExtend(
                prefix + "\"" + "x".repeat(32), "x"),
                "the next character must be masked at item maxLength");
    }

    @Test
    void nativeSchemaAllowsDeclaredOptionalArgumentsWithoutRequiringThem() {
        ChatTemplate.Tool graphQuery = ChatTemplate.Tool.function(
                "query_graph", "Query graph",
                Map.of(
                        "type", "object",
                        "properties", Map.of(
                                "operation", Map.of(
                                        "type", "string",
                                        "enum", List.of("LOOKUP")),
                                "query", Map.of("type", "string")),
                        "required", List.of("operation")));
        ChatTemplate.Request request = ChatTemplate.Request.builder()
                .messages(List.of(ChatTemplate.Message.user("Query")))
                .tools(List.of(graphQuery))
                .toolCallFormat(ChatTemplate.ToolCallFormat.NATIVE)
                .toolChoice(ChatTemplate.ToolChoice.REQUIRED)
                .build();
        var constraint = GenerationPipeline.samplingForChat(
                request, SamplingConfig.greedy())
                .getConstraintConfig().buildConstraint();
        String prefix = "<|tool_call_start|>[query_graph(";

        assertTrue(constraint.isAccepting(
                prefix + "operation=\"LOOKUP\")]<|tool_call_end|>"));
        assertTrue(constraint.isAccepting(
                prefix + "query=\"M. Chen\",operation=\"LOOKUP\")]<|tool_call_end|>"));
        assertFalse(constraint.isAccepting(
                prefix + "operation=\"LOOKUP\",unknown=\"x\")]<|tool_call_end|>"));
        assertFalse(constraint.isAccepting(
                prefix + "operation=\"LOOKUP\",operation=\"LOOKUP\")]<|tool_call_end|>"));
    }

    @Test
    void parserRejectsCompleteCallsWhoseArgumentsViolateTheDeclaredSchema() {
        ToolCallParser.ParseResult scalar = ToolCallParser.parse(
                "<|tool_call_start|>[submit_entities(names=\"M. Chen\")]"
                        + "<|tool_call_end|>",
                ENTITY_TOOLS, ChatTemplate.ToolCallFormat.NATIVE);
        ToolCallParser.ParseResult duplicates = ToolCallParser.parse(
                "<|tool_call_start|>[submit_entities("
                        + "names=[\"M. Chen\",\"M. Chen\"])]<|tool_call_end|>",
                ENTITY_TOOLS, ChatTemplate.ToolCallFormat.NATIVE);
        ToolCallParser.ParseResult valid = ToolCallParser.parse(
                "<|tool_call_start|>[submit_entities("
                        + "names=[\"M. Chen\",\"J. Park\"])]<|tool_call_end|>",
                ENTITY_TOOLS, ChatTemplate.ToolCallFormat.NATIVE);
        ToolCallParser.ParseResult trailingNative = ToolCallParser.parse(
                "<|tool_call_start|>[submit_entities("
                        + "names=[\"M. Chen\"]?)]<|tool_call_end|>",
                ENTITY_TOOLS, ChatTemplate.ToolCallFormat.NATIVE);
        ToolCallParser.ParseResult trailingJson = ToolCallParser.parse(
                "{\"tool\":\"search_graph\",\"args\":{\"query\":\"M. Chen\"}} ignored",
                TOOLS, ChatTemplate.ToolCallFormat.JSON,
                ChatTemplate.ToolChoice.REQUIRED);

        assertTrue(scalar.getToolCalls().isEmpty());
        assertTrue(scalar.getErrors().get(0).contains("$.names must be an array"));
        assertTrue(duplicates.getToolCalls().isEmpty());
        assertTrue(duplicates.getErrors().get(0).contains("unique items"));
        assertEquals(List.of("M. Chen", "J. Park"),
                valid.getToolCalls().get(0).getArguments().get("names"));
        assertTrue(valid.getErrors().isEmpty());
        assertTrue(trailingNative.getToolCalls().isEmpty());
        assertFalse(trailingNative.getErrors().isEmpty());
        assertTrue(trailingNative.getErrors().get(0).contains("$.names must be an array"));
        assertTrue(trailingJson.getToolCalls().isEmpty());
        assertFalse(trailingJson.getErrors().isEmpty());
    }

    @Test
    void automaticToolChoiceDoesNotForceAConstraint() {
        ChatTemplate.Request request = ChatTemplate.Request.builder()
                .messages(List.of(ChatTemplate.Message.user("Maybe search")))
                .tools(TOOLS)
                .toolCallFormat(ChatTemplate.ToolCallFormat.NATIVE)
                .toolChoice(ChatTemplate.ToolChoice.AUTO)
                .build();
        SamplingConfig base = SamplingConfig.greedy();

        assertSame(base, GenerationPipeline.samplingForChat(request, base));
    }

    @Test
    void requiredToolChoiceRejectsAnEmptyToolSet() {
        ChatTemplate.Request request = ChatTemplate.Request.builder()
                .messages(List.of(ChatTemplate.Message.user("Search")))
                .toolCallFormat(ChatTemplate.ToolCallFormat.NATIVE)
                .toolChoice(ChatTemplate.ToolChoice.REQUIRED)
                .build();

        assertThrows(IllegalArgumentException.class,
                () -> GenerationPipeline.samplingForChat(
                        request, SamplingConfig.greedy()));
    }

    @Test
    void parsesMuseGlimmerRecipientBlocksAndAtemToolCalls() {
        String museTemplate =
                "{%- for message in messages -%}<|start|>{{ message.role }}<|message|>{{ message.content }}<|eot|>{%- endfor -%}\n"
                        + "{# <atem:function_calls><atem:invoke name=\"x\"><atem:parameter name=\"y\">z</atem:parameter></atem:invoke></atem:function_calls> #}\n"
                        + "{%- if add_generation_prompt -%}<|start|>assistant{%- endif -%}";
        ChatTemplate template = new ChatTemplate(museTemplate, "<|begin_of_text|>", "<|end_of_text|>");
        assertTrue(template.isMuseGlimmerTemplate());
        assertEquals(ChatTemplate.ToolCallFormat.ATEM, template.toolCallFormat());

        // Exact multi-recipient shape: private self reasoning + user-visible commentary.
        String rawReasoningAndCommentary =
                "to=self<|message|>Need recall first alone.<|eom|>"
                        + "<|start|>assistant to=commentary<|message|>Memory recall first, then I'll survey dis";
        ChatTemplate.AssistantOutput parsedProse = template.parseAssistantOutput(rawReasoningAndCommentary);
        assertTrue(parsedProse.getErrors().isEmpty());
        assertEquals("Need recall first alone.", parsedProse.getReasoningContent());
        assertEquals("Memory recall first, then I'll survey dis", parsedProse.getContent());

        // Multi-recipient turn with self reasoning, commentary, and two parallel ATEM tool calls.
        List<ChatTemplate.Tool> atemTools = List.of(
                ChatTemplate.Tool.function(
                        "search",
                        "Search files",
                        Map.of(
                                "type", "object",
                                "properties", Map.of(
                                        "query", Map.of("type", "string"),
                                        "limit", Map.of("type", "integer")),
                                "required", List.of("query"))));
        String rawWithTools = " to=self<|message|>Plan step 1.<|eom|>"
                + "<|start|>assistant to=commentary<|message|>Searching now.<|eom|>"
                + "<|start|>assistant to=search<|message|><atem:function_calls>\n"
                + "<atem:invoke name=\"search\">\n"
                + "<atem:parameter name=\"query\">  exact spaces  </atem:parameter>\n"
                + "<atem:parameter name=\"limit\">5</atem:parameter>\n"
                + "</atem:invoke>\n"
                + "</atem:function_calls><|eom|>"
                + "<|start|>assistant to=search<|message|><atem:function_calls>\n"
                + "<atem:invoke name=\"search\">\n"
                + "<atem:parameter name=\"query\">second</atem:parameter>\n"
                + "</atem:invoke>\n"
                + "</atem:function_calls><|eot|>";
        ChatTemplate.AssistantOutput normalized = template.parseAssistantOutput(rawWithTools);
        assertTrue(normalized.getErrors().isEmpty());
        assertEquals("Plan step 1.", normalized.getReasoningContent());

        ChatGenerationResult result = new ChatGenerationResult(
                rawWithTools, normalized, atemTools, template.toolCallFormat(), ChatTemplate.ToolChoice.AUTO);
        assertTrue(result.isParsedCleanly(), () -> "errors=" + result.getParseErrors());
        assertEquals("Plan step 1.", result.getReasoningContent());
        assertEquals("Searching now.", result.getContent());
        assertEquals(2, result.getToolCalls().size());
        assertEquals("search", result.getToolCalls().get(0).getName());
        assertEquals("  exact spaces  ", result.getToolCalls().get(0).getArguments().get("query"));
        assertEquals(5, result.getToolCalls().get(0).getArguments().get("limit"));
        assertEquals("second", result.getToolCalls().get(1).getArguments().get("query"));
    }

    @Test
    void atemStreamParserEmitsIncrementalToolStartAndArgumentDeltas() {
        ToolCallParser.AtemStreamParser parser = new ToolCallParser.AtemStreamParser();
        String[] chunks = {
                "Writing file now.",
                "<atem:funct",
                "ion_calls><atem:invoke name=\"write_file\">",
                "<atem:parameter name=\"path\">index.html</atem:par",
                "ameter><atem:parameter name=\"content\"><h1>Hel",
                "lo</h1></atem:parameter></atem:invoke></atem:function_calls>Done!"
        };
        List<ToolCallParser.AtemStreamEvent> all = new ArrayList<>();
        for (String c : chunks) {
            all.addAll(parser.feed(c));
        }
        all.addAll(parser.finish());

        StringBuilder content = new StringBuilder();
        StringBuilder pathArg = new StringBuilder();
        StringBuilder contentArg = new StringBuilder();
        int starts = 0;
        int ends = 0;
        int contentDeltas = 0;
        for (ToolCallParser.AtemStreamEvent ev : all) {
            switch (ev.getKind()) {
                case CONTENT:
                    content.append(ev.getDelta());
                    break;
                case TOOL_START:
                    starts++;
                    assertEquals("write_file", ev.getToolName());
                    assertEquals(0, ev.getCallIndex());
                    break;
                case TOOL_ARGS_DELTA:
                    if ("path".equals(ev.getParamName())) pathArg.append(ev.getDelta());
                    if ("content".equals(ev.getParamName())) {
                        contentArg.append(ev.getDelta());
                        contentDeltas++;
                    }
                    break;
                case TOOL_END:
                    ends++;
                    assertEquals("write_file", ev.getToolName());
                    break;
            }
        }
        assertEquals("Writing file now.Done!", content.toString());
        assertEquals(1, starts);
        assertEquals(1, ends);
        assertEquals("index.html", pathArg.toString());
        assertEquals("<h1>Hello</h1>", contentArg.toString());
        assertTrue(contentDeltas >= 2, "Large parameter body must stream incrementally across chunks");
    }

    @Test
    void atemToolCallParserFailsClosedOnUndeclaredOrIncompleteCalls() {
        String undeclared = "<atem:function_calls>\n"
                + "<atem:invoke name=\"unknown_tool\">\n"
                + "<atem:parameter name=\"query\">hello</atem:parameter>\n"
                + "</atem:invoke>\n</atem:function_calls>";
        ToolCallParser.ParseResult undeclaredResult = ToolCallParser.parse(
                undeclared, TOOLS, ChatTemplate.ToolCallFormat.ATEM, ChatTemplate.ToolChoice.AUTO);
        assertTrue(undeclaredResult.getToolCalls().isEmpty());
        assertFalse(undeclaredResult.getErrors().isEmpty());

        String incomplete = "<atem:function_calls>\n<atem:invoke name=\"search\">";
        ToolCallParser.ParseResult incompleteResult = ToolCallParser.parse(
                incomplete, TOOLS, ChatTemplate.ToolCallFormat.ATEM, ChatTemplate.ToolChoice.AUTO);
        assertTrue(incompleteResult.getToolCalls().isEmpty());
        assertFalse(incompleteResult.getErrors().isEmpty());
    }
}
