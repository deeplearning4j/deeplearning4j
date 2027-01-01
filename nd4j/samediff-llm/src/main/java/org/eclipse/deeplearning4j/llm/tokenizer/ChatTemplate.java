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

package org.eclipse.deeplearning4j.llm.tokenizer;

import lombok.Builder;
import lombok.Data;
import org.eclipse.deeplearning4j.llm.config.TokenizerConfig;
import org.eclipse.deeplearning4j.llm.generation.constraint.GemmaToolCallCodec;
import org.nd4j.shade.jackson.databind.ObjectMapper;
import org.nd4j.shade.jackson.databind.SerializationFeature;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Chat template processor for instruction-following models.
 *
 * Handles the conversion of conversation messages into the format expected
 * by different LLM architectures. Supports common formats like ChatML,
 * Llama-2, Vicuna, and Alpaca.
 *
 * <p>Example usage:</p>
 * <pre>{@code
 * ChatTemplate template = ChatTemplate.chatML();
 *
 * List<Message> messages = List.of(
 *     new Message("system", "You are a helpful assistant."),
 *     new Message("user", "Hello!"),
 *     new Message("assistant", "Hi there!")
 * );
 *
 * String formatted = template.apply(messages, true);
 * }</pre>
 *
 * @author Eclipse Deeplearning4j Contributors
 */
public class ChatTemplate {

    /** Canonical sentinel/function tool-call delimiters used by model templates such as LFM. */
    public static final String NATIVE_TOOL_CALL_START = "<|tool_call_start|>";
    public static final String NATIVE_TOOL_CALL_END = "<|tool_call_end|>";
    /** Canonical XML function-call delimiters declared by templates such as Qwen 3.5. */
    public static final String XML_TOOL_CALL_START = "<tool_call>";
    public static final String XML_TOOL_CALL_END = "</tool_call>";
    public static final String XML_FUNCTION_START = "<function=";
    public static final String XML_PARAMETER_START = "<parameter=";
    /** Gemma tool protocol markers, detected from the model-owned template. */
    public static final String GEMMA_TOOL_CALL_START = "<|tool_call>";
    public static final String GEMMA_TOOL_CALL_END = "<tool_call|>";
    public static final String GEMMA_STRING = "<|\"|>";
    public static final String GEMMA_THOUGHT_START = "<|channel>thought\n";
    public static final String GEMMA_CHANNEL_END = "<channel|>";
    /** Legacy aliases for the common thinking block; block discovery itself is delimiter-generic. */
    public static final String THINKING_START = "<think>";
    public static final String THINKING_END = "</think>";
    /** Meta Muse Glimmer recipient framing and ATEM tool-call delimiters. */
    public static final String MUSE_START = "<|start|>";
    public static final String MUSE_MESSAGE = "<|message|>";
    public static final String MUSE_EOM = "<|eom|>";
    public static final String MUSE_EOT = "<|eot|>";
    public static final String ATEM_TOOL_CALL_START = "<atem:function_calls>";
    public static final String ATEM_TOOL_CALL_END = "</atem:function_calls>";
    public static final String ATEM_INVOKE_START = "<atem:invoke";
    public static final String ATEM_PARAMETER_START = "<atem:parameter";
    /** Mistral 5 / NemoChonk markers. */
    public static final String NEMOCHONK_SYSTEM_START = "[SYSTEM_PROMPT]";
    public static final String NEMOCHONK_MODEL_SETTINGS_START = "[MODEL_SETTINGS]";

    private static final Pattern OUTPUT_BLOCK_TAG_PATTERN = Pattern.compile(
            "<([A-Za-z][A-Za-z0-9_.:-]*)>|</([A-Za-z][A-Za-z0-9_.:-]*)>");
    private static final Pattern MUSE_RECIPIENT_HEADER = Pattern.compile(
            "(?:(?:<\\|start\\|>\\s*)?assistant\\s+)?to=([^\\s<]+)\\s*<\\|message\\|>");

    private final String template;
    private final String bosToken;
    private final String eosToken;

    // Compiled pattern for simple variable substitution
    private static final Pattern VARIABLE_PATTERN = Pattern.compile("\\{\\{\\s*(\\w+)\\s*}}");
    private static final ObjectMapper JSON_MAPPER = new ObjectMapper()
            .enable(SerializationFeature.ORDER_MAP_ENTRIES_BY_KEYS);

    /**
     * Create a chat template from a Jinja2-style template string.
     *
     * @param template the template string
     * @param bosToken the beginning-of-sequence token
     * @param eosToken the end-of-sequence token
     */
    public ChatTemplate(String template, String bosToken, String eosToken) {
        this.template = template;
        this.bosToken = bosToken != null ? bosToken : "";
        this.eosToken = eosToken != null ? eosToken : "";
    }

    /**
     * Create a chat template from tokenizer configuration.
     *
     * @param config the tokenizer configuration
     * @return the chat template
     */
    public static ChatTemplate fromConfig(TokenizerConfig config) {
        if (config == null || !config.hasChatTemplate()) {
            throw new IllegalArgumentException("Tokenizer configuration does not declare a chat template");
        }
        return new ChatTemplate(
                config.getChatTemplate(),
                config.getBosToken(),
                config.getEosToken()
        );
    }

    /**
     * Apply the template to a list of messages.
     *
     * @param messages the conversation messages
     * @param addGenerationPrompt whether to add prompt for assistant response
     * @return the formatted string
     */
    public String apply(List<Message> messages, boolean addGenerationPrompt) {
        // Simple template processing for common patterns
        // Note: Full Jinja2 support would require a dedicated library

        StringBuilder result = new StringBuilder();

        // Check for common template patterns
        if (template.contains("<end_of_utterance>")) {
            // Idefics3/SmolDocling multimodal format
            return applyIdefics3(messages, addGenerationPrompt);
        } else if (template.contains("<|start|>") && template.contains("<|message|>")
                && template.contains("<|eot|>")) {
            // Meta Muse Glimmer format
            return applyMuseGlimmer(messages, addGenerationPrompt);
        } else if (template.contains("<|im_start|>")) {
            // ChatML format
            return applyChatML(messages, addGenerationPrompt);
        } else if (isNemoChonkTemplate()) {
            // Mistral 5 / NemoChonk format ([SYSTEM_PROMPT] + [MODEL_SETTINGS] + [INST])
            return applyNemoChonk(messages, addGenerationPrompt);
        } else if (template.contains("[INST]")) {
            // Llama-2/Mistral format
            return applyLlama2(messages, addGenerationPrompt);
        } else if (template.contains("### ")) {
            // Alpaca format
            return applyAlpaca(messages, addGenerationPrompt);
        } else if (template.contains("USER:") || template.contains("ASSISTANT:")) {
            // Vicuna format
            return applyVicuna(messages, addGenerationPrompt);
        }

        // Generic simple processing
        return applyGeneric(messages, addGenerationPrompt);
    }

    /**
     * Apply a complete structured request. Tool definitions are made visible to
     * the template as a deterministic system-side JSON block while preserving
     * the original ordered conversation and tool-call messages.
     */
    public String apply(Request request) {
        if (request == null) {
            throw new IllegalArgumentException("Chat request must not be null");
        }
        List<Message> messages = new ArrayList<>(request.getMessages());
        if (!request.getTools().isEmpty()) {
            ToolDefinitionFormat format = request.getToolDefinitionFormat() == null
                    ? ToolDefinitionFormat.STANDARD : request.getToolDefinitionFormat();
            boolean lfmNativeProtocol = usesLfmNativeToolProtocol(request);
            ToolCallFormat callFormat = request.getToolCallFormat() == null
                    ? toolCallFormat() : request.getToolCallFormat();
            String definitions = callFormat == ToolCallFormat.GEMMA
                    ? renderGemmaToolDefinitions(request.getTools())
                    : renderToolDefinitions(request.getTools(), format, lfmNativeProtocol);
            int system = -1;
            for (int i = 0; i < messages.size(); i++) {
                if ("system".equals(messages.get(i).getRole())) {
                    system = i;
                    break;
                }
            }
            if (system >= 0) {
                Message original = messages.get(system);
                String systemContent = original.getContent() == null
                        ? "" : original.getContent();
                messages.set(system, new Message("system", lfmNativeProtocol
                        ? appendSection(systemContent, definitions)
                        : definitions + systemContent));
            } else {
                messages.add(0, Message.system(definitions));
            }
        }
        return apply(messages, request.isAddGenerationPrompt());
    }

    private boolean usesLfmNativeToolProtocol(Request request) {
        return request.getToolCallFormat() == ToolCallFormat.NATIVE
                || toolCallFormat() == ToolCallFormat.NATIVE;
    }

    /**
     * Resolve the tool-call envelope from the imported model template. An explicit
     * request/config value may still override this, but callers never need to inspect
     * model names or protocol sentinels themselves.
     */
    public ToolCallFormat toolCallFormat() {
        if (template.contains(GEMMA_TOOL_CALL_START)
                && template.contains(GEMMA_TOOL_CALL_END)) {
            return ToolCallFormat.GEMMA;
        }
        if (template.contains(ATEM_TOOL_CALL_START)
                && template.contains(ATEM_TOOL_CALL_END)
                && template.contains(ATEM_INVOKE_START)) {
            return ToolCallFormat.ATEM;
        }
        if (template.contains(NATIVE_TOOL_CALL_START)
                && template.contains(NATIVE_TOOL_CALL_END)) {
            return ToolCallFormat.NATIVE;
        }
        if (template.contains(XML_TOOL_CALL_START)
                && template.contains(XML_TOOL_CALL_END)
                && template.contains(XML_FUNCTION_START)
                && template.contains(XML_PARAMETER_START)) {
            return ToolCallFormat.XML;
        }
        return ToolCallFormat.JSON;
    }

    /** True when the template uses Meta Muse Glimmer recipient framing ({@code <|start|>...<|message|>...<|eot|>}). */
    public boolean isMuseGlimmerTemplate() {
        return template != null
                && template.contains(MUSE_START)
                && template.contains(MUSE_MESSAGE)
                && template.contains(MUSE_EOT);
    }

    /** True when the template uses Mistral 5 / NemoChonk framing ({@code [MODEL_SETTINGS]} + {@code [INST]}). */
    public boolean isNemoChonkTemplate() {
        return template != null
                && template.contains(NEMOCHONK_MODEL_SETTINGS_START)
                && template.contains("[INST]");
    }

    /**
     * Discover output blocks which the rendered generation prefix opened but did not close.
     *
     * <p>This is derived from the imported template's actual rendered prefix, not a model name
     * or a hard-coded block type. Multiple nested block kinds are retained in outer-to-inner
     * order. Turn-control sentinels such as {@code <|im_start|>} are deliberately ignored;
     * Gemma's template-owned thought channel is recognized separately.</p>
     */
    public List<OutputBlockDefinition> prefilledOutputBlocks(
            String promptWithoutGeneration, String promptWithGeneration) {
        String base = promptWithoutGeneration == null ? "" : promptWithoutGeneration;
        String rendered = promptWithGeneration == null ? "" : promptWithGeneration;
        int common = 0;
        int maximum = Math.min(base.length(), rendered.length());
        while (common < maximum && base.charAt(common) == rendered.charAt(common)) {
            common++;
        }
        String generationPrefix = rendered.substring(common);
        List<OutputBlockDefinition> openBlocks = new ArrayList<>();
        if (toolCallFormat() == ToolCallFormat.GEMMA
                && template.contains(GEMMA_CHANNEL_END)) {
            int thought = generationPrefix.lastIndexOf(GEMMA_THOUGHT_START);
            if (thought >= 0 && generationPrefix.indexOf(GEMMA_CHANNEL_END, thought) < 0) {
                openBlocks.add(new OutputBlockDefinition(
                        "think", GEMMA_THOUGHT_START, GEMMA_CHANNEL_END));
            }
        }
        Matcher matcher = OUTPUT_BLOCK_TAG_PATTERN.matcher(generationPrefix);
        while (matcher.find()) {
            String openingName = matcher.group(1);
            String closingName = matcher.group(2);
            if (openingName != null) {
                String closingDelimiter = "</" + openingName + ">";
                if (template.contains(closingDelimiter)) {
                    openBlocks.add(new OutputBlockDefinition(
                            openingName, "<" + openingName + ">", closingDelimiter));
                }
            } else if (closingName != null && !openBlocks.isEmpty()
                    && closingName.equals(openBlocks.get(openBlocks.size() - 1).getType())) {
                openBlocks.remove(openBlocks.size() - 1);
            }
        }
        return List.copyOf(openBlocks);
    }

    /**
     * Parse model-owned terminal and output-block delimiters without leaking those
     * details into callers. Ordinary answer text is otherwise left untouched.
     */
    public AssistantOutput parseAssistantOutput(String rawText) {
        return parseAssistantOutput(rawText, List.of());
    }

    /**
     * Parse output after a template generation prefix pre-opened one or more blocks.
     * Generated text closes the innermost block first; every block is retained independently.
     */
    public AssistantOutput parseAssistantOutput(
            String rawText, List<OutputBlockDefinition> prefilledBlocks) {
        String raw = rawText == null ? "" : rawText;
        String value = stripTerminalToken(raw, eosToken).trim();
        List<String> errors = new ArrayList<>();
        List<OutputBlock> blocks = new ArrayList<>();
        List<OutputBlockDefinition> definitions = prefilledBlocks == null
                ? List.of() : List.copyOf(prefilledBlocks);

        for (int index = definitions.size() - 1; index >= 0; index--) {
            OutputBlockDefinition definition = definitions.get(index);
            int end = value.indexOf(definition.getClosingDelimiter());
            if (end < 0) {
                errors.add("incomplete model output block: " + definition.getType());
                return new AssistantOutput(raw, "", blocks, errors);
            }
            blocks.add(new OutputBlock(definition.getType(), value.substring(0, end).trim()));
            value = value.substring(end + definition.getClosingDelimiter().length()).trim();
        }

        if (definitions.isEmpty() && toolCallFormat() == ToolCallFormat.GEMMA) {
            final String gemmaThoughtPrefix = "<|channel>thought";
            while (value.startsWith(gemmaThoughtPrefix)) {
                int bodyStart = gemmaThoughtPrefix.length();
                if (value.startsWith("\r\n", bodyStart)) {
                    bodyStart += 2;
                } else if (value.startsWith("\n", bodyStart)) {
                    bodyStart += 1;
                }
                int end = value.indexOf(GEMMA_CHANNEL_END, bodyStart);
                if (end < 0) {
                    errors.add("incomplete model output block: think");
                    return new AssistantOutput(raw, "", blocks, errors);
                }
                blocks.add(new OutputBlock("think",
                        value.substring(bodyStart, end).trim()));
                value = value.substring(end + GEMMA_CHANNEL_END.length()).trim();
            }
        }

        // Meta Muse Glimmer multi-recipient framing:
        // [ <|start|>assistant ] to=<recipient><|message|>body(<|eom|>|<|eot|>)
        if (definitions.isEmpty() && isMuseGlimmerTemplate()) {
            AssistantOutput muse = parseMuseGlimmerAssistantOutput(raw, value);
            if (muse != null) {
                return muse;
            }
            value = stripTerminalToken(stripTerminalToken(value, MUSE_EOT), MUSE_EOM).trim();
        }

        // Backward-compatible parsing for outputs which include their own complete think block.
        if (definitions.isEmpty() && template.contains(THINKING_START)
                && template.contains(THINKING_END) && value.startsWith(THINKING_START)) {
            int end = value.indexOf(THINKING_END, THINKING_START.length());
            if (end < 0) {
                errors.add("incomplete model output block: think");
                return new AssistantOutput(raw, "", blocks, errors);
            }
            blocks.add(new OutputBlock(
                    "think", value.substring(THINKING_START.length(), end).trim()));
            value = value.substring(end + THINKING_END.length()).trim();
        }
        return new AssistantOutput(raw, value, blocks, errors);
    }

    private static AssistantOutput parseMuseGlimmerAssistantOutput(String raw, String value) {
        Matcher first = MUSE_RECIPIENT_HEADER.matcher(value);
        if (!first.lookingAt()) {
            return null;
        }
        List<OutputBlock> blocks = new ArrayList<>();
        List<String> proseParts = new ArrayList<>();
        List<String> toolParts = new ArrayList<>();
        int cursor = 0;
        while (cursor < value.length()) {
            while (cursor < value.length() && Character.isWhitespace(value.charAt(cursor))) {
                cursor++;
            }
            if (cursor >= value.length()) {
                break;
            }
            if (value.startsWith(MUSE_EOT, cursor)) {
                cursor += MUSE_EOT.length();
                continue;
            }
            if (value.startsWith(MUSE_EOM, cursor)) {
                cursor += MUSE_EOM.length();
                continue;
            }
            Matcher header = MUSE_RECIPIENT_HEADER.matcher(value);
            header.region(cursor, value.length());
            if (!header.lookingAt()) {
                String tail = stripTerminalToken(
                        stripTerminalToken(value.substring(cursor), MUSE_EOT), MUSE_EOM).trim();
                if (!tail.isEmpty()) {
                    proseParts.add(tail);
                }
                break;
            }
            String recipient = header.group(1).trim();
            int bodyStart = header.end();
            int bodyEnd = findNextMuseBoundary(value, bodyStart);
            String body = value.substring(bodyStart, bodyEnd).trim();
            if ("self".equalsIgnoreCase(recipient)) {
                if (!body.isEmpty()) {
                    blocks.add(new OutputBlock("think", body));
                }
            } else if ("commentary".equalsIgnoreCase(recipient) || "user".equalsIgnoreCase(recipient)) {
                if (!body.isEmpty()) {
                    proseParts.add(body);
                }
            } else {
                // Tool recipient (e.g. to=read or to=ns.fn): retain ATEM tool call payload for ToolCallParser.
                if (!body.isEmpty()) {
                    toolParts.add(body);
                }
            }
            cursor = bodyEnd;
            if (cursor < value.length()) {
                if (value.startsWith(MUSE_EOM, cursor)) {
                    cursor += MUSE_EOM.length();
                } else if (value.startsWith(MUSE_EOT, cursor)) {
                    cursor += MUSE_EOT.length();
                }
            }
        }
        StringBuilder content = new StringBuilder();
        for (String part : proseParts) {
            if (content.length() > 0) {
                content.append("\n\n");
            }
            content.append(part);
        }
        for (String toolPart : toolParts) {
            if (content.length() > 0) {
                content.append('\n');
            }
            content.append(toolPart);
        }
        return new AssistantOutput(raw, content.toString().trim(), blocks, List.of());
    }

    private static int findNextMuseBoundary(String text, int fromIndex) {
        int eom = text.indexOf(MUSE_EOM, fromIndex);
        int eot = text.indexOf(MUSE_EOT, fromIndex);
        int start = text.indexOf(MUSE_START, fromIndex);
        int best = text.length();
        if (eom >= 0 && eom < best) best = eom;
        if (eot >= 0 && eot < best) best = eot;
        if (start >= 0 && start < best) best = start;
        return best;
    }

    private static String stripTerminalToken(String value, String terminalToken) {
        if (value == null || value.isEmpty() || terminalToken == null || terminalToken.isEmpty()) {
            return value == null ? "" : value;
        }
        String result = value;
        while (result.endsWith(terminalToken)) {
            result = result.substring(0, result.length() - terminalToken.length()).stripTrailing();
        }
        return result;
    }

    /** One template-declared output block and its exact delimiters. */
    @Data
    public static final class OutputBlockDefinition {
        private final String type;
        private final String openingDelimiter;
        private final String closingDelimiter;

        public OutputBlockDefinition(
                String type, String openingDelimiter, String closingDelimiter) {
            if (type == null || type.isBlank()) {
                throw new IllegalArgumentException("Output block type must not be blank");
            }
            if (openingDelimiter == null || openingDelimiter.isEmpty()
                    || closingDelimiter == null || closingDelimiter.isEmpty()) {
                throw new IllegalArgumentException(
                        "Output block delimiters must not be empty for " + type);
            }
            this.type = type;
            this.openingDelimiter = openingDelimiter;
            this.closingDelimiter = closingDelimiter;
        }
    }

    /** Parsed content from one template-declared output block. */
    @Data
    public static final class OutputBlock {
        private final String type;
        private final String content;

        public OutputBlock(String type, String content) {
            this.type = type == null ? "" : type;
            this.content = content == null ? "" : content;
        }
    }

    /** Model-normalized assistant output with every prefix block kept separate from content. */
    public static final class AssistantOutput {
        private final String rawText;
        private final String content;
        private final List<OutputBlock> outputBlocks;
        private final List<String> errors;

        public AssistantOutput(String rawText, String content, List<OutputBlock> outputBlocks,
                               List<String> errors) {
            this.rawText = rawText == null ? "" : rawText;
            this.content = content == null ? "" : content;
            this.outputBlocks = outputBlocks == null ? List.of() : List.copyOf(outputBlocks);
            this.errors = errors == null ? List.of() : List.copyOf(errors);
        }

        public String getRawText() { return rawText; }
        public String getContent() { return content; }
        public List<OutputBlock> getOutputBlocks() { return outputBlocks; }
        public String getReasoningContent() {
            StringBuilder reasoning = new StringBuilder();
            for (OutputBlock block : outputBlocks) {
                if ("think".equals(block.getType()) && !block.getContent().isEmpty()) {
                    if (reasoning.length() > 0) {
                        reasoning.append("\n\n");
                    }
                    reasoning.append(block.getContent());
                }
            }
            return reasoning.toString();
        }
        public List<String> getErrors() { return errors; }
    }

    /** Serialize the complete request for the native model-owned MiniJinja renderer. */
    public static String requestContextJson(Request request) {
        if (request == null) {
            throw new IllegalArgumentException("Chat request must not be null");
        }
        Map<String, Object> context = new LinkedHashMap<>(request.getTemplateArguments());
        List<Object> messages = new ArrayList<>();
        for (Message message : request.getMessages()) {
            Map<String, Object> value = new LinkedHashMap<>();
            value.put("role", message.getRole());
            value.put("content", message.getContent());
            if (message.getReasoningContent() != null && !message.getReasoningContent().isEmpty()) {
                value.put("reasoning_content", message.getReasoningContent());
            }
            if (!message.getToolCalls().isEmpty()) {
                List<Object> calls = new ArrayList<>();
                for (ToolCall call : message.getToolCalls()) {
                    Map<String, Object> function = new LinkedHashMap<>();
                    function.put("name", call.getName());
                    function.put("arguments", call.getArguments());
                    Map<String, Object> encoded = new LinkedHashMap<>();
                    if (call.getId() != null) encoded.put("id", call.getId());
                    encoded.put("type", "function");
                    encoded.put("function", function);
                    calls.add(encoded);
                }
                value.put("tool_calls", calls);
            }
            if (message.getToolCallId() != null) value.put("tool_call_id", message.getToolCallId());
            if (message.getToolName() != null) value.put("name", message.getToolName());
            messages.add(value);
        }
        context.put("messages", messages);

        List<Object> tools = new ArrayList<>();
        ToolDefinitionFormat definitionFormat = request.getToolDefinitionFormat() == null
                ? ToolDefinitionFormat.STANDARD : request.getToolDefinitionFormat();
        for (Tool tool : request.getTools()) {
            Map<String, Object> function = new LinkedHashMap<>();
            function.put("name", tool.getName());
            function.put("description", tool.getDescription());
            function.put("parameters", tool.getParameters());
            tools.add(definitionFormat == ToolDefinitionFormat.FLAT
                    ? function : Map.of("type", "function", "function", function));
        }
        context.put("tools", tools.isEmpty() ? null : tools);
        context.put("add_generation_prompt", request.isAddGenerationPrompt());
        context.put("tool_choice", request.getToolChoice().name().toLowerCase(java.util.Locale.ROOT));
        return toJson(context);
    }

    private static String renderToolDefinitions(
            List<Tool> tools,
            ToolDefinitionFormat format,
            boolean lfmNativeProtocol) {
        List<String> definitions = new ArrayList<>(tools.size());
        for (Tool tool : tools) {
            Map<String, Object> function = new LinkedHashMap<>();
            function.put("name", tool.getName());
            function.put("description", tool.getDescription());
            function.put("parameters", tool.getParameters());
            Object definition = format == ToolDefinitionFormat.FLAT
                    ? function
                    : Map.of("type", "function", "function", function);
            definitions.add(toJson(definition));
        }
        if (lfmNativeProtocol) {
            return "List of tools: [" + String.join(", ", definitions) + "]";
        }
        return "Available tools:\n" + String.join("\n", definitions) + "\n";
    }

    private static String renderGemmaToolDefinitions(List<Tool> tools) {
        StringBuilder result = new StringBuilder();
        for (Tool tool : tools) {
            if (!GemmaToolCallCodec.validName(tool.getName())) {
                throw new IllegalArgumentException("Unsupported Gemma tool name: " + tool.getName());
            }
            Map<String, Object> declaration = new LinkedHashMap<>();
            declaration.put("description", tool.getDescription());
            declaration.put("parameters", gemmaSchema(tool.getParameters()));
            result.append("<|tool>declaration:").append(tool.getName())
                    .append(GemmaToolCallCodec.encode(declaration)).append("<tool|>");
        }
        return result.append('\n').toString();
    }

    /** Convert only schema type keywords to Gemma's uppercase spelling. */
    private static Map<String, Object> gemmaSchema(Map<?, ?> source) {
        return gemmaSchema(source, 0);
    }

    private static Map<String, Object> gemmaSchema(Map<?, ?> source, int depth) {
        if (depth > GemmaToolCallCodec.MAX_DEPTH) {
            throw new IllegalArgumentException("Gemma schema is too deeply nested");
        }
        Map<String, Object> result = new java.util.TreeMap<>();
        source.forEach((key, value) -> {
            String name = String.valueOf(key);
            if ("type".equals(name) && value instanceof String) {
                result.put(name, ((String) value).toUpperCase(java.util.Locale.ROOT));
            } else if ("properties".equals(name) && value instanceof Map<?, ?>) {
                Map<String, Object> properties = new java.util.TreeMap<>();
                ((Map<?, ?>) value).forEach((property, schema) -> properties.put(
                        String.valueOf(property), schema instanceof Map<?, ?>
                                ? gemmaSchema((Map<?, ?>) schema, depth + 1) : schema));
                result.put(name, properties);
            } else if (("items".equals(name) || "additionalProperties".equals(name))
                    && value instanceof Map<?, ?>) {
                result.put(name, gemmaSchema((Map<?, ?>) value, depth + 1));
            } else if ("prefixItems".equals(name) && value instanceof java.util.Collection<?>) {
                List<Object> schemas = new ArrayList<>();
                for (Object schema : (java.util.Collection<?>) value) {
                    schemas.add(schema instanceof Map<?, ?> ? gemmaSchema((Map<?, ?>) schema, depth + 1) : schema);
                }
                result.put(name, schemas);
            } else {
                result.put(name, value);
            }
        });
        return result;
    }

    private static String appendSection(String first, String second) {
        if (first == null || first.isBlank()) {
            return second;
        }
        if (second == null || second.isBlank()) {
            return first;
        }
        return first + "\n" + second;
    }

    private static String toJson(Object value) {
        try {
            return JSON_MAPPER.writeValueAsString(value);
        } catch (Exception e) {
            throw new IllegalArgumentException("Tool schema is not JSON serializable", e);
        }
    }

    /**
     * Apply Meta Muse Glimmer format ({@code <|start|>role<|message|>content<|eot|>}).
     */
    private String applyMuseGlimmer(List<Message> messages, boolean addGenerationPrompt) {
        StringBuilder sb = new StringBuilder();
        if (template.contains("bos_token") && bosToken != null && !bosToken.isEmpty()) {
            sb.append(bosToken);
        }
        for (Message msg : messages) {
            String role = msg.getRole();
            if ("assistant".equals(role)) {
                sb.append("<|start|>assistant to=user<|message|>");
            } else {
                sb.append("<|start|>").append(role).append("<|message|>");
            }
            String content = msg.getContent() == null ? "" : msg.getContent()
                    .replace("<|", "< |")
                    .replace("<image>", "< image>")
                    .replace("<video>", "< video>");
            sb.append(content).append("<|eot|>");
        }
        if (addGenerationPrompt) {
            sb.append("<|start|>assistant");
        }
        return sb.toString();
    }

    /**
     * Apply Mistral 5 / NemoChonk format ({@code [SYSTEM_PROMPT]...[MODEL_SETTINGS]...[INST]...[/INST]}).
     */
    private String applyNemoChonk(List<Message> messages, boolean addGenerationPrompt) {
        StringBuilder sb = new StringBuilder();
        if (template.contains("bos_token") && bosToken != null && !bosToken.isEmpty()) {
            sb.append(bosToken);
        }
        boolean firstUser = true;
        int n = messages.size();
        for (int i = 0; i < n; i++) {
            Message msg = messages.get(i);
            String role = msg.getRole();
            String content = msg.getContent() == null ? "" : msg.getContent();
            boolean first = (i == 0) || !messages.get(i - 1).getRole().equals(role);
            boolean last = (i == n - 1) || !messages.get(i + 1).getRole().equals(role);
            if ("system".equals(role) || "developer".equals(role)) {
                sb.append("[SYSTEM_PROMPT]").append(content).append("[/SYSTEM_PROMPT]");
            } else if ("user".equals(role)) {
                if (firstUser) {
                    firstUser = false;
                    sb.append("[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]");
                }
                if (first) {
                    sb.append("[INST]");
                } else if (!content.isEmpty()) {
                    sb.append("\n\n");
                }
                sb.append(content);
                if (last) {
                    sb.append("[/INST]");
                }
            } else if ("assistant".equals(role)) {
                sb.append(content);
                if (last && eosToken != null && !eosToken.isEmpty()) {
                    sb.append(eosToken);
                }
            } else if ("tool".equals(role)) {
                sb.append("[TOOL_RESULTS]").append(content).append("[/TOOL_RESULTS]");
            }
        }
        return sb.toString();
    }

    /**
     * Apply ChatML format.
     */
    private String applyChatML(List<Message> messages, boolean addGenerationPrompt) {
        StringBuilder sb = new StringBuilder();
        if (template.contains("bos_token") && bosToken != null && !bosToken.isEmpty()) {
            sb.append(bosToken);
        }

        for (Message msg : messages) {
            sb.append("<|im_start|>").append(msg.getRole()).append("\n");
            sb.append(msg.getContent());
            sb.append("<|im_end|>\n");
        }

        if (addGenerationPrompt) {
            sb.append("<|im_start|>assistant\n");
        }

        return sb.toString();
    }

    /**
     * Apply Idefics3/SmolDocling multimodal format.
     *
     * <p>Template pattern: {@code <|im_start|>Role:content<end_of_utterance>\nAssistant:}</p>
     * <p>Roles are capitalized. Colon has no trailing space when first content is image type.</p>
     * <p>Supports multimodal messages with interleaved image and text content parts.</p>
     *
     * @see ContentPart
     */
    private String applyIdefics3(List<Message> messages, boolean addGenerationPrompt) {
        StringBuilder sb = new StringBuilder();
        sb.append(bosToken);

        for (Message msg : messages) {
            List<ContentPart> parts = msg.resolveContentParts();

            // Role with capitalized first letter (Jinja2 capitalize filter)
            sb.append(capitalize(msg.getRole()));

            // Colon placement: no space if first content part is image, space otherwise
            if (!parts.isEmpty() && "image".equals(parts.get(0).getType())) {
                sb.append(":");
            } else {
                sb.append(": ");
            }

            // Render content parts
            for (ContentPart part : parts) {
                if ("text".equals(part.getType())) {
                    if (part.getText() != null) {
                        sb.append(part.getText());
                    }
                } else if ("image".equals(part.getType())) {
                    // Use pre-expanded image tokens if provided, otherwise single <image> placeholder
                    sb.append(part.getText() != null ? part.getText() : "<image>");
                }
            }

            sb.append("<end_of_utterance>\n");
        }

        if (addGenerationPrompt) {
            sb.append("Assistant:");
        }

        return sb.toString();
    }

    /**
     * Capitalize the first letter of a string (matches Jinja2 capitalize filter behavior).
     */
    private static String capitalize(String s) {
        if (s == null || s.isEmpty()) return s;
        return Character.toUpperCase(s.charAt(0)) + s.substring(1);
    }

    /**
     * Apply Llama-2/Mistral format.
     */
    private String applyLlama2(List<Message> messages, boolean addGenerationPrompt) {
        StringBuilder sb = new StringBuilder();
        String systemPrompt = null;

        // Extract system message
        List<Message> nonSystemMessages = new ArrayList<>();
        for (Message msg : messages) {
            if ("system".equals(msg.getRole())) {
                systemPrompt = msg.getContent();
            } else {
                nonSystemMessages.add(msg);
            }
        }

        sb.append(bosToken);

        for (int i = 0; i < nonSystemMessages.size(); i++) {
            Message msg = nonSystemMessages.get(i);

            if ("user".equals(msg.getRole())) {
                sb.append("[INST] ");
                if (i == 0 && systemPrompt != null) {
                    sb.append("<<SYS>>\n").append(systemPrompt).append("\n<</SYS>>\n\n");
                }
                sb.append(msg.getContent()).append(" [/INST]");
            } else if ("assistant".equals(msg.getRole())) {
                sb.append(" ").append(msg.getContent()).append(eosToken);
            }
        }

        return sb.toString();
    }

    /**
     * Apply Alpaca format.
     */
    private String applyAlpaca(List<Message> messages, boolean addGenerationPrompt) {
        StringBuilder sb = new StringBuilder();

        for (Message msg : messages) {
            String role = msg.getRole();
            if ("system".equals(role)) {
                sb.append("### System:\n").append(msg.getContent()).append("\n\n");
            } else if ("user".equals(role)) {
                sb.append("### Instruction:\n").append(msg.getContent()).append("\n\n");
            } else if ("assistant".equals(role)) {
                sb.append("### Response:\n").append(msg.getContent()).append("\n\n");
            }
        }

        if (addGenerationPrompt) {
            sb.append("### Response:\n");
        }

        return sb.toString();
    }

    /**
     * Apply Vicuna format.
     */
    private String applyVicuna(List<Message> messages, boolean addGenerationPrompt) {
        StringBuilder sb = new StringBuilder();

        for (Message msg : messages) {
            String role = msg.getRole();
            if ("system".equals(role)) {
                sb.append(msg.getContent()).append("\n\n");
            } else if ("user".equals(role)) {
                sb.append("USER: ").append(msg.getContent()).append("\n");
            } else if ("assistant".equals(role)) {
                sb.append("ASSISTANT: ").append(msg.getContent()).append(eosToken).append("\n");
            }
        }

        if (addGenerationPrompt) {
            sb.append("ASSISTANT:");
        }

        return sb.toString();
    }

    /**
     * Apply generic template processing.
     */
    private String applyGeneric(List<Message> messages, boolean addGenerationPrompt) {
        StringBuilder sb = new StringBuilder();
        sb.append(bosToken);

        for (Message msg : messages) {
            sb.append(msg.getRole()).append(": ").append(msg.getContent()).append("\n");
        }

        if (addGenerationPrompt) {
            sb.append("assistant: ");
        }

        return sb.toString();
    }

    /**
     * Create a single formatted message.
     *
     * @param role the message role
     * @param content the message content
     * @return the formatted message
     */
    public String applySingle(String role, String content) {
        return apply(List.of(new Message(role, content)), false);
    }

    // ========== Built-in Templates ==========

    /**
     * Create a ChatML template.
     *
     * @return ChatML template
     */
    public static ChatTemplate chatML() {
        return new ChatTemplate(
                "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
                "",
                "<|im_end|>"
        );
    }

    /**
     * Create a Llama-2 template.
     *
     * @return Llama-2 template
     */
    public static ChatTemplate llama2() {
        return new ChatTemplate(
                "{% for message in messages %}{% if message.role == 'user' %}[INST] {{ message.content }} [/INST]{% elif message.role == 'assistant' %} {{ message.content }}{% endif %}{% endfor %}",
                "<s>",
                "</s>"
        );
    }

    /**
     * Create a Vicuna template.
     *
     * @return Vicuna template
     */
    public static ChatTemplate vicuna() {
        return new ChatTemplate(
                "{% for message in messages %}{% if message.role == 'user' %}USER: {{ message.content }}\n{% elif message.role == 'assistant' %}ASSISTANT: {{ message.content }}</s>\n{% endif %}{% endfor %}{% if add_generation_prompt %}ASSISTANT:{% endif %}",
                "",
                "</s>"
        );
    }

    /**
     * Create an Alpaca template.
     *
     * @return Alpaca template
     */
    public static ChatTemplate alpaca() {
        return new ChatTemplate(
                "{% for message in messages %}{% if message.role == 'system' %}### System:\n{{ message.content }}\n\n{% elif message.role == 'user' %}### Instruction:\n{{ message.content }}\n\n{% elif message.role == 'assistant' %}### Response:\n{{ message.content }}\n\n{% endif %}{% endfor %}{% if add_generation_prompt %}### Response:\n{% endif %}",
                "",
                ""
        );
    }

    /** Shape used when function tools are exposed to a model-owned template. */
    public enum ToolDefinitionFormat {
        STANDARD,
        FLAT
    }

    /** Output envelope selected by a model's native chat protocol. */
    public enum ToolCallFormat {
        NATIVE,
        XML,
        JSON,
        GEMMA,
        ATEM
    }

    /** Whether tools are optional, required, or disabled for this turn. */
    public enum ToolChoice {
        AUTO,
        REQUIRED,
        NONE
    }

    /** A portable function tool definition. */
    public static final class Tool {
        private final String name;
        private final String description;
        private final Map<String, Object> parameters;

        public Tool(String name, String description, Map<String, Object> parameters) {
            if (name == null || name.isBlank()) {
                throw new IllegalArgumentException("Tool name must not be blank");
            }
            this.name = name;
            this.description = description == null ? "" : description;
            this.parameters = parameters == null ? Map.of() : Map.copyOf(parameters);
        }

        public static Tool function(String name, String description,
                                    Map<String, Object> parameters) {
            return new Tool(name, description, parameters);
        }

        public String getName() { return name; }
        public String getDescription() { return description; }
        public Map<String, Object> getParameters() { return parameters; }
        public Map<String, Object> getArgumentsSchema() { return parameters; }
    }

    /** A parsed model tool call. */
    public static final class ToolCall {
        private final String id;
        private final String name;
        private final Map<String, Object> arguments;

        public ToolCall(String id, String name, Map<String, Object> arguments) {
            if (name == null || name.isBlank()) {
                throw new IllegalArgumentException("Tool-call name must not be blank");
            }
            this.id = id;
            this.name = name;
            // JSON/Gemma null is a valid argument value; Map.copyOf rejects it.
            this.arguments = arguments == null ? Map.of()
                    : java.util.Collections.unmodifiableMap(new LinkedHashMap<>(arguments));
        }

        public static ToolCall function(String id, String name,
                                        Map<String, Object> arguments) {
            return new ToolCall(id, name, arguments);
        }

        public String getId() { return id; }
        public String getName() { return name; }
        public String getToolName() { return name; }
        public Map<String, Object> getArguments() { return arguments; }
        public Map<String, Object> getArgs() { return arguments; }
    }

    /** Complete runtime input to the model-owned chat template. */
    public static final class Request {
        private final List<Message> messages;
        private final List<Tool> tools;
        private final boolean addGenerationPrompt;
        private final ToolDefinitionFormat toolDefinitionFormat;
        private final ToolCallFormat toolCallFormat;
        private final ToolChoice toolChoice;
        private final Map<String, Object> templateArguments;

        private Request(Builder builder) {
            this.messages = builder.messages == null ? List.of() : List.copyOf(builder.messages);
            this.tools = builder.tools == null ? List.of() : List.copyOf(builder.tools);
            this.addGenerationPrompt = builder.addGenerationPrompt;
            this.toolDefinitionFormat = builder.toolDefinitionFormat;
            this.toolCallFormat = builder.toolCallFormat;
            this.toolChoice = builder.toolChoice == null ? ToolChoice.AUTO : builder.toolChoice;
            this.templateArguments = builder.templateArguments == null
                    ? Map.of() : Map.copyOf(builder.templateArguments);
        }

        public static Builder builder() { return new Builder(); }
        public List<Message> getMessages() { return messages; }
        public List<Tool> getTools() { return tools; }
        public boolean isAddGenerationPrompt() { return addGenerationPrompt; }
        public ToolDefinitionFormat getToolDefinitionFormat() { return toolDefinitionFormat; }
        public ToolCallFormat getToolCallFormat() { return toolCallFormat; }
        public ToolChoice getToolChoice() { return toolChoice; }
        public Map<String, Object> getTemplateArguments() { return templateArguments; }

        public static final class Builder {
            private List<Message> messages = List.of();
            private List<Tool> tools = List.of();
            private boolean addGenerationPrompt = true;
            private ToolDefinitionFormat toolDefinitionFormat;
            private ToolCallFormat toolCallFormat;
            private ToolChoice toolChoice = ToolChoice.AUTO;
            private Map<String, Object> templateArguments = Map.of();

            public Builder messages(List<Message> value) {
                this.messages = value == null ? List.of() : value;
                return this;
            }
            public Builder tools(List<Tool> value) {
                this.tools = value == null ? List.of() : value;
                return this;
            }
            public Builder addGenerationPrompt(boolean value) {
                this.addGenerationPrompt = value;
                return this;
            }
            public Builder toolDefinitionFormat(ToolDefinitionFormat value) {
                this.toolDefinitionFormat = value;
                return this;
            }
            public Builder toolCallFormat(ToolCallFormat value) {
                this.toolCallFormat = value;
                return this;
            }
            public Builder toolChoice(ToolChoice value) {
                this.toolChoice = value == null ? ToolChoice.AUTO : value;
                return this;
            }
            public Builder templateArguments(Map<String, Object> value) {
                this.templateArguments = value == null ? Map.of() : value;
                return this;
            }
            public Request build() { return new Request(this); }
        }
    }

    /**
     * Represents a content part in a multimodal message.
     * Used by Idefics3/SmolDocling templates where message content is an array
     * of typed parts (text, image, etc.).
     */
    @Data
    public static class ContentPart {
        private final String type;
        private final String text;

        public ContentPart(String type, String text) {
            this.type = type;
            this.text = text;
        }

        public static ContentPart text(String text) {
            return new ContentPart("text", text);
        }

        public static ContentPart image() {
            return new ContentPart("image", null);
        }

        public static ContentPart image(String expandedImageTokens) {
            return new ContentPart("image", expandedImageTokens);
        }
    }

    /**
     * Represents a chat message with optional multimodal content.
     *
     * <p>For text-only messages, use the two-arg constructor or factory methods
     * ({@link #user(String)}, {@link #system(String)}, {@link #assistant(String)}).
     * For multimodal messages (e.g., image + text), use the list constructor or
     * {@link #userMultimodal(List)}.</p>
     */
    @Data
    public static class Message {
        private final String role;
        private final String content;
        private final List<ContentPart> contentParts;
        private final List<ToolCall> toolCalls;
        private final String toolCallId;
        private final String toolName;
        private final String reasoningContent;

        @Builder
        public Message(String role, String content, List<ContentPart> contentParts) {
            this(role, content, contentParts, List.of(), null, null, null);
        }

        public Message(String role, String content, List<ContentPart> contentParts,
                       List<ToolCall> toolCalls, String toolCallId, String toolName) {
            this(role, content, contentParts, toolCalls, toolCallId, toolName, null);
        }

        public Message(String role, String content, List<ContentPart> contentParts,
                       List<ToolCall> toolCalls, String toolCallId, String toolName,
                       String reasoningContent) {
            this.role = role;
            this.content = content;
            this.contentParts = contentParts;
            this.toolCalls = toolCalls == null ? List.of() : List.copyOf(toolCalls);
            this.toolCallId = toolCallId;
            this.toolName = toolName;
            this.reasoningContent = reasoningContent;
        }

        public Message(String role, String content) {
            this(role, content, null);
        }

        public Message(String role, List<ContentPart> contentParts) {
            this(role, null, contentParts);
        }

        /**
         * Resolve content as a list of parts.
         * For text-only messages, wraps the string content in a single text part.
         */
        public List<ContentPart> resolveContentParts() {
            if (contentParts != null && !contentParts.isEmpty()) return contentParts;
            if (content != null) return List.of(ContentPart.text(content));
            return List.of();
        }

        /**
         * Check if this message contains multimodal content (images).
         */
        public boolean isMultimodal() {
            if (contentParts == null) return false;
            for (ContentPart p : contentParts) {
                if ("image".equals(p.getType())) return true;
            }
            return false;
        }

        /**
         * Create a system message.
         */
        public static Message system(String content) {
            return new Message("system", content);
        }

        /**
         * Create a user message.
         */
        public static Message user(String content) {
            return new Message("user", content);
        }

        /**
         * Create an assistant message.
         */
        public static Message assistant(String content) {
            return new Message("assistant", content);
        }

        public static Message assistantToolCalls(String rawContent, List<ToolCall> calls) {
            return new Message("assistant", rawContent, null,
                    calls == null ? List.of() : calls, null, null);
        }

        public static Message toolResult(String toolCallId, String toolName, String content) {
            return new Message("tool", content, null, List.of(), toolCallId, toolName);
        }

        public List<ToolCall> getToolCalls() {
            return toolCalls;
        }

        public String getToolCallId() {
            return toolCallId;
        }

        public String getToolName() {
            return toolName;
        }

        /**
         * Create a multimodal user message with image and text content parts.
         */
        public static Message userMultimodal(List<ContentPart> parts) {
            return new Message("user", parts);
        }
    }
}
