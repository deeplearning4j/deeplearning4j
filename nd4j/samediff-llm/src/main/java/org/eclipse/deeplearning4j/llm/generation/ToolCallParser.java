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

import org.nd4j.shade.jackson.databind.DeserializationFeature;
import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;
import org.eclipse.deeplearning4j.llm.tokenizer.ChatTemplate;
import org.eclipse.deeplearning4j.llm.generation.constraint.GemmaToolCallCodec;

import java.util.*;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Template-aware parser for model-generated tool-call protocols.
 *
 * <p>The parser is deliberately schema-aware and fail-closed. It accepts complete
 * JSON envelopes and explicitly framed native envelopes, but does not turn arbitrary
 * JSON-looking prose or function declarations into executable calls.</p>
 */
public final class ToolCallParser {
    private static final ObjectMapper MAPPER = new ObjectMapper()
            .enable(DeserializationFeature.FAIL_ON_TRAILING_TOKENS);
    private static final Pattern PYTHON_CALL = Pattern.compile(
            "(?s)([A-Za-z_][A-Za-z0-9_.-]*)\\s*\\((.*)\\)");
    private static final Pattern ARGUMENT_NAME = Pattern.compile("[A-Za-z_][A-Za-z0-9_]*");
    private static final Pattern XML_FUNCTION = Pattern.compile(
            "(?s)<tool_call>\\s*<function=([A-Za-z_][A-Za-z0-9_.-]*)>\\s*"
                    + "(.*?)\\s*</function>\\s*</tool_call>");
    private static final Pattern XML_PARAMETER = Pattern.compile(
            "(?s)\\s*<parameter=([A-Za-z_][A-Za-z0-9_]*)>\\s*"
                    + "(.*?)\\s*</parameter>");
    private static final Pattern ATEM_BLOCK = Pattern.compile(
            "(?s)<atem:function_calls>\\s*(.*?)\\s*</atem:function_calls>");
    private static final Pattern ATEM_INVOKE = Pattern.compile(
            "(?s)<atem:invoke\\s+name=\"([^\"]+)\"\\s*>(.*?)</atem:invoke>");
    private static final Pattern ATEM_PARAMETER = Pattern.compile(
            "(?s)<atem:parameter\\s+name=\"([^\"]+)\">(.*?)</atem:parameter>");

    private ToolCallParser() {
    }

    public enum Protocol {
        CONTENT_ONLY,
        JSON,
        LFM_NATIVE,
        XML,
        GEMMA,
        ATEM
    }

    public static final class ParseResult {
        private final String rawText;
        private final String content;
        private final List<ChatTemplate.ToolCall> toolCalls;
        private final List<String> errors;

        public ParseResult(String rawText, String content,
                           List<ChatTemplate.ToolCall> toolCalls,
                           List<String> errors) {
            this.rawText = rawText == null ? "" : rawText;
            this.content = content == null ? "" : content;
            this.toolCalls = toolCalls == null ? List.of() : List.copyOf(toolCalls);
            this.errors = errors == null ? List.of() : List.copyOf(errors);
        }

        public String getRawText() { return rawText; }
        public String getContent() { return content; }
        public List<ChatTemplate.ToolCall> getToolCalls() { return toolCalls; }
        public List<ChatTemplate.ToolCall> getCalls() { return toolCalls; }
        public List<String> getErrors() { return errors; }
        public List<String> getParseErrors() { return errors; }
        public boolean hasToolCalls() { return !toolCalls.isEmpty(); }
        public boolean isClean() { return errors.isEmpty(); }
    }

    public static ParseResult parse(String rawText) {
        return parse(rawText, List.of(), Protocol.JSON);
    }

    public static ParseResult parse(String rawText, List<ChatTemplate.Tool> tools) {
        return parse(rawText, tools, Protocol.JSON);
    }

    public static ParseResult parse(String rawText, List<ChatTemplate.Tool> tools,
                                    ChatTemplate.ToolCallFormat format) {
        return parse(rawText, tools, format, ChatTemplate.ToolChoice.AUTO);
    }

    public static ParseResult parse(String rawText, List<ChatTemplate.Tool> tools,
                                    ChatTemplate.ToolCallFormat format,
                                    ChatTemplate.ToolChoice toolChoice) {
        if (format == null) {
            throw new IllegalArgumentException("Tool-call format must be explicit");
        }
        Protocol protocol;
        switch (format) {
            case GEMMA:
                protocol = Protocol.GEMMA;
                break;
            case NATIVE:
                protocol = Protocol.LFM_NATIVE;
                break;
            case XML:
                protocol = Protocol.XML;
                break;
            case ATEM:
                protocol = Protocol.ATEM;
                break;
            case JSON:
                protocol = Protocol.JSON;
                break;
            default:
                throw new IllegalArgumentException("Unsupported tool-call format: " + format);
        }
        return parse(rawText, tools, protocol, toolChoice);
    }

    public static ParseResult parse(String rawText, List<ChatTemplate.Tool> tools,
                                    Protocol protocol) {
        return parse(rawText, tools, protocol, ChatTemplate.ToolChoice.AUTO);
    }

    public static ParseResult parse(String rawText, List<ChatTemplate.Tool> tools,
                                    Protocol protocol, ChatTemplate.ToolChoice toolChoice) {
        String raw = rawText == null ? "" : rawText;
        List<ChatTemplate.Tool> declared = tools == null ? List.of() : tools;
        Map<String, ChatTemplate.Tool> byName = new LinkedHashMap<>();
        for (ChatTemplate.Tool tool : declared) {
            if (tool != null && tool.getName() != null && !tool.getName().isBlank()) {
                byName.put(tool.getName(), tool);
            }
        }
        if (raw.isBlank()) return new ParseResult(raw, "", List.of(),
                protocol == Protocol.GEMMA && toolChoice == ChatTemplate.ToolChoice.REQUIRED
                        ? List.of("required Gemma tool call was missing") : List.of());
        if (protocol == null) {
            throw new IllegalArgumentException("Tool-call protocol must be explicit");
        }
        boolean required = toolChoice == ChatTemplate.ToolChoice.REQUIRED;
        switch (protocol) {
            case CONTENT_ONLY:
                return new ParseResult(raw, raw.trim(), List.of(), List.of());
            case JSON:
                return parseJsonEnvelope(raw, byName, required);
            case GEMMA:
                return parseGemmaEnvelope(raw, byName, required);
            case LFM_NATIVE:
                if (containsNativeToolMarker(raw)) {
                    return parseNativeEnvelope(raw, byName);
                }
                if (required) {
                    return new ParseResult(raw, raw.trim(), List.of(),
                            List.of("required native tool call was missing or invalid"));
                }
                return new ParseResult(raw, raw.trim(), List.of(), List.of());
            case XML:
                if (raw.contains(ChatTemplate.XML_TOOL_CALL_START)
                        || raw.contains(ChatTemplate.XML_TOOL_CALL_END)) {
                    return parseXmlEnvelope(raw, byName);
                }
                if (required) {
                    return new ParseResult(raw, raw.trim(), List.of(),
                            List.of("required XML tool call was missing or invalid"));
                }
                return new ParseResult(raw, raw.trim(), List.of(), List.of());
            case ATEM:
                if (raw.contains(ChatTemplate.ATEM_TOOL_CALL_START)
                        || raw.contains(ChatTemplate.ATEM_TOOL_CALL_END)) {
                    return parseAtemEnvelope(raw, byName);
                }
                if (required) {
                    return new ParseResult(raw, raw.trim(), List.of(),
                            List.of("required ATEM tool call was missing or invalid"));
                }
                return new ParseResult(raw, raw.trim(), List.of(), List.of());
            default:
                throw new IllegalArgumentException("Unsupported tool-call protocol: " + protocol);
        }
    }

    private static ParseResult parseGemmaEnvelope(
            String raw, Map<String, ChatTemplate.Tool> declared, boolean required) {
        if (raw.length() > GemmaToolCallCodec.MAX_CHARS) {
            return new ParseResult(raw, raw.trim(), List.of(), List.of("Gemma output exceeds codec bounds"));
        }
        String payload = raw.trim();
        final String gemmaThoughtPrefix = "<|channel>thought";
        while (payload.startsWith(gemmaThoughtPrefix)) {
            int bodyStart = gemmaThoughtPrefix.length();
            if (payload.startsWith("\r\n", bodyStart)) {
                bodyStart += 2;
            } else if (payload.startsWith("\n", bodyStart)) {
                bodyStart += 1;
            }
            int end = payload.indexOf(ChatTemplate.GEMMA_CHANNEL_END, bodyStart);
            if (end < 0) {
                return new ParseResult(raw, "", List.of(), List.of("incomplete Gemma thought channel"));
            }
            payload = payload.substring(end + ChatTemplate.GEMMA_CHANNEL_END.length()).trim();
        }
        if (!payload.contains(ChatTemplate.GEMMA_TOOL_CALL_START)
                && !payload.contains(ChatTemplate.GEMMA_TOOL_CALL_END)) {
            return new ParseResult(raw, payload, List.of(), required
                    ? List.of("required Gemma tool call was missing or invalid") : List.of());
        }
        GemmaToolCallCodec.Result result = GemmaToolCallCodec.scan(payload, declared);
        // Do not execute a partial list when any adjacent call is malformed or invalid.
        return result.complete
                ? new ParseResult(raw, "", result.calls, List.of())
                : new ParseResult(raw, payload, List.of(), List.of(result.error));
    }

    private static ParseResult parseJsonEnvelope(
            String raw, Map<String, ChatTemplate.Tool> declared, boolean required) {
        List<String> errors = new ArrayList<>();
        List<ChatTemplate.ToolCall> calls = new ArrayList<>();
        JsonNode whole = readJson(raw.trim());
        if (whole == null) {
            String trimmed = raw.trim();
            if (required || trimmed.startsWith("{") || trimmed.startsWith("[")) {
                errors.add("expected one complete JSON tool-call envelope");
            }
            return new ParseResult(raw, raw.trim(), List.of(), errors);
        }
        extractJsonCalls(whole, declared, calls, errors);
        if (calls.isEmpty()) {
            if (errors.isEmpty() && required) {
                errors.add("required JSON tool call was missing or invalid");
            }
            return new ParseResult(raw, raw.trim(), List.of(), errors);
        }
        return new ParseResult(raw, "", unique(calls), errors);
    }

    private static boolean containsNativeToolMarker(String raw) {
        return raw.contains(ChatTemplate.NATIVE_TOOL_CALL_START)
                || raw.contains(ChatTemplate.NATIVE_TOOL_CALL_END);
    }

    private static ParseResult parseNativeEnvelope(
            String raw, Map<String, ChatTemplate.Tool> declared) {
        String trimmed = raw.trim();
        List<String> errors = new ArrayList<>();
        if (!trimmed.startsWith(ChatTemplate.NATIVE_TOOL_CALL_START)
                || !trimmed.endsWith(ChatTemplate.NATIVE_TOOL_CALL_END)) {
            errors.add("incomplete native tool-call envelope");
            return new ParseResult(raw, raw.trim(), List.of(), errors);
        }

        String payload = trimmed.substring(
                ChatTemplate.NATIVE_TOOL_CALL_START.length(),
                trimmed.length() - ChatTemplate.NATIVE_TOOL_CALL_END.length()).trim();
        if (payload.length() < 2 || payload.charAt(0) != '['
                || payload.charAt(payload.length() - 1) != ']') {
            errors.add("invalid native tool-call envelope");
            return new ParseResult(raw, raw.trim(), List.of(), errors);
        }

        String invocation = payload.substring(1, payload.length() - 1).trim();
        Matcher call = PYTHON_CALL.matcher(invocation);
        if (!call.matches()) {
            errors.add("native tool-call envelope did not contain exactly one complete call");
            return new ParseResult(raw, raw.trim(), List.of(), errors);
        }

        String name = call.group(1);
        if (!declared.containsKey(name)) {
            errors.add("undeclared tool " + name);
            return new ParseResult(raw, raw.trim(), List.of(), errors);
        }
        Map<String, Object> arguments = parsePythonArguments(call.group(2));
        if (arguments == null) {
            errors.add("invalid arguments for tool " + name);
            return new ParseResult(raw, raw.trim(), List.of(), errors);
        }

        List<String> schemaErrors =
                ToolSchemaValidator.validateArguments(declared.get(name), arguments);
        if (!schemaErrors.isEmpty()) {
            errors.add("arguments for tool " + name + " violate its schema: "
                    + String.join("; ", schemaErrors));
            return new ParseResult(raw, raw.trim(), List.of(), errors);
        }

        ChatTemplate.ToolCall parsed = new ChatTemplate.ToolCall(null, name, arguments);
        return new ParseResult(raw, "", List.of(parsed), List.of());
    }

    private static ParseResult parseXmlEnvelope(
            String raw, Map<String, ChatTemplate.Tool> declared) {
        String trimmed = raw.trim();
        int envelopeStart = trimmed.indexOf(ChatTemplate.XML_TOOL_CALL_START);
        if (envelopeStart < 0) {
            return new ParseResult(raw, trimmed, List.of(),
                    List.of("required XML tool call was missing or invalid"));
        }
        String content = trimmed.substring(0, envelopeStart).trim();
        List<ChatTemplate.ToolCall> calls = new ArrayList<>();
        int cursor = envelopeStart;
        while (cursor < trimmed.length()) {
            int end = trimmed.indexOf(ChatTemplate.XML_TOOL_CALL_END, cursor);
            if (end < 0) {
                return new ParseResult(raw, content, List.of(),
                        List.of("incomplete XML tool-call envelope"));
            }
            end += ChatTemplate.XML_TOOL_CALL_END.length();
            ParseResult parsed = parseXmlCall(raw, content, trimmed.substring(cursor, end), declared);
            if (!parsed.isClean()) {
                // Never execute a partial sequence when an adjacent call is invalid.
                return parsed;
            }
            calls.addAll(parsed.getToolCalls());
            cursor = end;
            while (cursor < trimmed.length() && " \t\r\n".indexOf(trimmed.charAt(cursor)) >= 0) {
                cursor++;
            }
        }
        return new ParseResult(raw, content, calls, List.of());
    }

    private static ParseResult parseXmlCall(String raw, String content, String envelope,
                                           Map<String, ChatTemplate.Tool> declared) {
        Matcher function = XML_FUNCTION.matcher(envelope);
        if (!function.matches()) {
            return new ParseResult(raw, content, List.of(),
                    List.of("incomplete XML tool-call envelope"));
        }

        String name = function.group(1);
        ChatTemplate.Tool tool = declared.get(name);
        if (tool == null) {
            return new ParseResult(raw, content, List.of(),
                    List.of("undeclared tool " + name));
        }

        String parameters = function.group(2);
        Matcher parameter = XML_PARAMETER.matcher(parameters);
        Map<String, Object> arguments = new LinkedHashMap<>();
        int cursor = 0;
        while (cursor < parameters.length()) {
            parameter.region(cursor, parameters.length());
            if (!parameter.lookingAt()) {
                if (parameters.substring(cursor).isBlank()) {
                    cursor = parameters.length();
                    break;
                }
                return new ParseResult(raw, content, List.of(),
                        List.of("invalid XML parameters for tool " + name));
            }
            String argumentName = parameter.group(1);
            if (arguments.containsKey(argumentName)) {
                return new ParseResult(raw, content, List.of(),
                        List.of("duplicate XML parameter " + argumentName
                                + " for tool " + name));
            }
            arguments.put(argumentName, parseScalar(parameter.group(2).trim()));
            cursor = parameter.end();
        }

        List<String> schemaErrors = ToolSchemaValidator.validateArguments(tool, arguments);
        if (!schemaErrors.isEmpty()) {
            return new ParseResult(raw, content, List.of(),
                    List.of("arguments for tool " + name + " violate its schema: "
                            + String.join("; ", schemaErrors)));
        }
        return new ParseResult(raw, content,
                List.of(new ChatTemplate.ToolCall(null, name, arguments)), List.of());
    }

    private static ParseResult parseAtemEnvelope(
            String raw, Map<String, ChatTemplate.Tool> declared) {
        String trimmed = raw.trim();
        int firstStart = trimmed.indexOf(ChatTemplate.ATEM_TOOL_CALL_START);
        if (firstStart < 0) {
            return new ParseResult(raw, trimmed, List.of(),
                    List.of("incomplete ATEM tool-call envelope"));
        }
        List<ChatTemplate.ToolCall> calls = new ArrayList<>();
        StringBuilder prose = new StringBuilder();
        int cursor = 0;
        while (cursor < trimmed.length()) {
            int start = trimmed.indexOf(ChatTemplate.ATEM_TOOL_CALL_START, cursor);
            if (start < 0) {
                String tail = trimmed.substring(cursor).trim();
                if (!tail.isEmpty()) {
                    if (tail.contains(ChatTemplate.ATEM_TOOL_CALL_END)) {
                        return new ParseResult(raw, prose.toString().trim(), List.of(),
                                List.of("incomplete ATEM tool-call envelope"));
                    }
                    if (prose.length() > 0) prose.append("\n\n");
                    prose.append(tail);
                }
                break;
            }
            String before = trimmed.substring(cursor, start).trim();
            if (!before.isEmpty()) {
                if (prose.length() > 0) prose.append("\n\n");
                prose.append(before);
            }
            int end = trimmed.indexOf(ChatTemplate.ATEM_TOOL_CALL_END,
                    start + ChatTemplate.ATEM_TOOL_CALL_START.length());
            if (end < 0) {
                return new ParseResult(raw, prose.toString().trim(), List.of(),
                        List.of("incomplete ATEM tool-call envelope"));
            }
            int blockEnd = end + ChatTemplate.ATEM_TOOL_CALL_END.length();
            String block = trimmed.substring(start, blockEnd);
            ParseResult parsed = parseAtemBlock(raw, prose.toString().trim(), block, declared);
            if (!parsed.isClean()) {
                return parsed;
            }
            calls.addAll(parsed.getToolCalls());
            cursor = blockEnd;
        }
        if (calls.isEmpty()) {
            return new ParseResult(raw, prose.toString().trim(), List.of(),
                    List.of("incomplete ATEM tool-call envelope"));
        }
        return new ParseResult(raw, prose.toString().trim(), calls, List.of());
    }

    private static ParseResult parseAtemBlock(
            String raw, String content, String block, Map<String, ChatTemplate.Tool> declared) {
        Matcher blockMatcher = ATEM_BLOCK.matcher(block);
        if (!blockMatcher.matches()) {
            return new ParseResult(raw, content, List.of(),
                    List.of("incomplete ATEM tool-call envelope"));
        }
        String inner = blockMatcher.group(1);
        Matcher invoke = ATEM_INVOKE.matcher(inner);
        List<ChatTemplate.ToolCall> calls = new ArrayList<>();
        int cursor = 0;
        while (invoke.find(cursor)) {
            if (!inner.substring(cursor, invoke.start()).isBlank()) {
                return new ParseResult(raw, content, List.of(),
                        List.of("unexpected content inside ATEM tool-call envelope"));
            }
            String name = unescapeXmlAttr(invoke.group(1).trim());
            ChatTemplate.Tool tool = declared.get(name);
            if (tool == null) {
                return new ParseResult(raw, content, List.of(),
                        List.of("undeclared tool " + name));
            }
            String paramsBody = invoke.group(2);
            Matcher param = ATEM_PARAMETER.matcher(paramsBody);
            Map<String, Object> arguments = new LinkedHashMap<>();
            int pCursor = 0;
            while (param.find(pCursor)) {
                if (!paramsBody.substring(pCursor, param.start()).isBlank()) {
                    return new ParseResult(raw, content, List.of(),
                            List.of("invalid ATEM parameters for tool " + name));
                }
                String key = unescapeXmlAttr(param.group(1).trim());
                String rawValue = param.group(2);
                arguments.put(key, parseAtemParameterValue(tool, key, rawValue));
                pCursor = param.end();
            }
            if (!paramsBody.substring(pCursor).isBlank()) {
                return new ParseResult(raw, content, List.of(),
                        List.of("invalid ATEM parameters for tool " + name));
            }
            List<String> schemaErrors = ToolSchemaValidator.validateArguments(tool, arguments);
            if (!schemaErrors.isEmpty()) {
                return new ParseResult(raw, content, List.of(),
                        List.of("arguments for tool " + name + " violate its schema: "
                                + String.join("; ", schemaErrors)));
            }
            calls.add(new ChatTemplate.ToolCall(null, name, arguments));
            cursor = invoke.end();
        }
        if (calls.isEmpty() || !inner.substring(cursor).isBlank()) {
            return new ParseResult(raw, content, List.of(),
                    List.of("incomplete ATEM tool-call envelope"));
        }
        return new ParseResult(raw, content, calls, List.of());
    }

    @SuppressWarnings("unchecked")
    private static Object parseAtemParameterValue(ChatTemplate.Tool tool, String key, String rawValue) {
        String declaredType = null;
        if (tool != null && tool.getParameters() != null) {
            Object propsObj = tool.getParameters().get("properties");
            if (propsObj instanceof Map) {
                Object propObj = ((Map<?, ?>) propsObj).get(key);
                if (propObj instanceof Map) {
                    Object typeObj = ((Map<?, ?>) propObj).get("type");
                    if (typeObj instanceof String) {
                        declaredType = ((String) typeObj).trim().toLowerCase(Locale.ROOT);
                    }
                }
            }
        }
        if ("string".equals(declaredType)) {
            // Muse Glimmer's ATEM contract: string parameter values are specified as-is without stripping spaces.
            return rawValue;
        }
        String trimmed = rawValue.trim();
        if ("boolean".equals(declaredType) || "integer".equals(declaredType)
                || "number".equals(declaredType) || "object".equals(declaredType)
                || "array".equals(declaredType) || "null".equals(declaredType)) {
            JsonNode json = readJson(trimmed);
            if (json != null) {
                return MAPPER.convertValue(json, Object.class);
            }
            return rawValue;
        }
        // Unspecified/union schema: parse JSON literals/containers cleanly, else preserve raw string verbatim.
        if ("true".equals(trimmed) || "false".equals(trimmed) || "null".equals(trimmed)
                || (trimmed.startsWith("{") && trimmed.endsWith("}"))
                || (trimmed.startsWith("[") && trimmed.endsWith("]"))) {
            JsonNode json = readJson(trimmed);
            if (json != null) {
                return MAPPER.convertValue(json, Object.class);
            }
        }
        return rawValue;
    }

    private static String unescapeXmlAttr(String value) {
        if (value == null || !value.contains("&")) {
            return value == null ? "" : value;
        }
        return value
                .replace("&quot;", "\"")
                .replace("&#39;", "'")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&amp;", "&");
    }

    private static void extractJsonCalls(JsonNode root, Map<String, ChatTemplate.Tool> declared,
                                         List<ChatTemplate.ToolCall> out, List<String> errors) {
        if (root == null || !root.isObject()) return;

        JsonNode toolCalls = root.get("tool_calls");
        if (toolCalls != null && toolCalls.isArray()) {
            for (JsonNode call : toolCalls) extractOpenAiCall(call, declared, out, errors);
            return;
        }
        JsonNode tool = root.has("tool") ? root.get("tool") : root.get("toolName");
        if (tool != null && tool.isTextual()) {
            JsonNode args = root.has("args") ? root.get("args") : root.get("arguments");
            if (args != null && args.isObject()) add(tool.asText(), root.get("id"), args, declared, out, errors);
            return;
        }
        JsonNode function = root.get("function");
        if (function != null && function.isObject()) {
            JsonNode name = function.get("name");
            JsonNode args = function.has("arguments") ? function.get("arguments") : function.get("args");
            if (name != null && name.isTextual() && args != null && !isSchemaDeclaration(function)) {
                add(name.asText(), root.get("id"), parseArgumentsNode(args), declared, out, errors);
            }
            return;
        }
        JsonNode name = root.get("name");
        JsonNode args = root.has("arguments") ? root.get("arguments") : root.get("args");
        if (name != null && name.isTextual() && args != null && args.isObject()) {
            add(name.asText(), root.get("id"), args, declared, out, errors);
        }
    }

    private static void extractOpenAiCall(JsonNode call, Map<String, ChatTemplate.Tool> declared,
                                          List<ChatTemplate.ToolCall> out, List<String> errors) {
        if (call == null || !call.isObject()) return;
        JsonNode fn = call.get("function");
        if (fn != null && fn.isObject()) {
            JsonNode name = fn.get("name");
            JsonNode args = fn.has("arguments") ? fn.get("arguments") : fn.get("args");
            if (name != null && name.isTextual() && args != null) {
                add(name.asText(), call.get("id"), parseArgumentsNode(args), declared, out, errors);
            }
        }
    }

    private static boolean isSchemaDeclaration(JsonNode function) {
        JsonNode parameters = function.get("parameters");
        return function.has("type") && function.get("type").asText().equals("function")
                || (parameters != null && parameters.isObject()
                && parameters.has("properties") && !function.has("arguments")
                && !function.has("args"));
    }

    private static JsonNode parseArgumentsNode(JsonNode node) {
        if (node == null) return null;
        if (node.isTextual()) return readJson(node.asText());
        return node;
    }

    private static void add(String name, JsonNode id, JsonNode args,
                            Map<String, ChatTemplate.Tool> declared,
                            List<ChatTemplate.ToolCall> out, List<String> errors) {
        if (name == null || name.isBlank() || args == null || !args.isObject()) {
            errors.add("invalid arguments for tool " + name);
            return;
        }
        if (!declared.containsKey(name)) {
            errors.add("undeclared tool " + name);
            return;
        }
        Map<String, Object> values = MAPPER.convertValue(args, Map.class);
        List<String> schemaErrors =
                ToolSchemaValidator.validateArguments(declared.get(name), values);
        if (!schemaErrors.isEmpty()) {
            errors.add("arguments for tool " + name + " violate its schema: "
                    + String.join("; ", schemaErrors));
            return;
        }
        out.add(new ChatTemplate.ToolCall(id == null ? null : id.asText(), name, values));
    }

    private static Map<String, Object> parsePythonArguments(String text) {
        if (text == null || text.isBlank()) return new LinkedHashMap<>();
        List<String> parts = splitArguments(text);
        if (parts == null) return null;
        Map<String, Object> result = new LinkedHashMap<>();
        for (String part : parts) {
            int eq = part.indexOf('=');
            if (eq <= 0) return null;
            String key = part.substring(0, eq).trim();
            String value = part.substring(eq + 1).trim();
            if (!ARGUMENT_NAME.matcher(key).matches() || value.isEmpty()) return null;
            if ((value.startsWith("\"") || value.endsWith("\""))
                    && !(value.startsWith("\"") && value.endsWith("\""))) {
                return null;
            }
            if ((value.startsWith("'") || value.endsWith("'"))
                    && !(value.startsWith("'") && value.endsWith("'"))) {
                return null;
            }
            result.put(key, parseScalar(value));
        }
        return result;
    }

    private static List<String> splitArguments(String text) {
        List<String> result = new ArrayList<>();
        int depth = 0; boolean quoted = false; char quote = 0; int start = 0;
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (quoted) {
                if (c == quote && (i == 0 || text.charAt(i - 1) != '\\')) quoted = false;
            } else if (c == '\'' || c == '"') {
                quoted = true; quote = c;
            } else if (c == '{' || c == '[' || c == '(') {
                depth++;
            } else if (c == '}' || c == ']' || c == ')') {
                depth--;
                if (depth < 0) return null;
            } else if (c == ',' && depth == 0) {
                result.add(text.substring(start, i)); start = i + 1;
            }
        }
        if (quoted || depth != 0) return null;
        result.add(text.substring(start));
        return result;
    }

    private static Object parseScalar(String value) {
        if (value.startsWith("\"") && value.endsWith("\"")) {
            JsonNode quoted = readJson(value);
            if (quoted != null && quoted.isTextual()) {
                return quoted.asText();
            }
            return value.substring(1, value.length() - 1);
        }
        if (value.startsWith("'") && value.endsWith("'")) {
            return unescapeSingleQuoted(value.substring(1, value.length() - 1));
        }
        JsonNode json = readJson(value);
        if (json != null) return MAPPER.convertValue(json, Object.class);
        return value;
    }

    private static String unescapeSingleQuoted(String value) {
        StringBuilder result = new StringBuilder(value.length());
        for (int i = 0; i < value.length(); i++) {
            char current = value.charAt(i);
            if (current != '\\' || i + 1 >= value.length()) {
                result.append(current);
                continue;
            }
            char escaped = value.charAt(++i);
            switch (escaped) {
                case 'n':
                    result.append('\n');
                    break;
                case 'r':
                    result.append('\r');
                    break;
                case 't':
                    result.append('\t');
                    break;
                case '\\':
                    result.append('\\');
                    break;
                case '\'':
                    result.append('\'');
                    break;
                case '\"':
                    result.append('\"');
                    break;
                default:
                    result.append(escaped);
                    break;
            }
        }
        return result.toString();
    }

    private static JsonNode readJson(String value) {
        try { return MAPPER.readTree(value); }
        catch (Exception ignored) { return null; }
    }

    private static List<ChatTemplate.ToolCall> unique(List<ChatTemplate.ToolCall> calls) {
        LinkedHashMap<String, ChatTemplate.ToolCall> result = new LinkedHashMap<>();
        for (ChatTemplate.ToolCall call : calls) {
            String key = String.valueOf(call.getId()) + "|" + call.getName() + "|" + call.getArguments();
            result.putIfAbsent(key, call);
        }
        return List.copyOf(result.values());
    }

    /** Event emitted incrementally by {@link AtemStreamParser} (Strata PR #12043). */
    public static final class AtemStreamEvent {
        public enum Kind {
            CONTENT,
            TOOL_START,
            TOOL_ARGS_DELTA,
            TOOL_END
        }

        private final Kind kind;
        private final int callIndex;
        private final String toolName;
        private final String paramName;
        private final String delta;

        public AtemStreamEvent(Kind kind, int callIndex, String toolName, String paramName, String delta) {
            this.kind = kind;
            this.callIndex = callIndex;
            this.toolName = toolName;
            this.paramName = paramName;
            this.delta = delta == null ? "" : delta;
        }

        public Kind getKind() { return kind; }
        public int getCallIndex() { return callIndex; }
        public String getToolName() { return toolName; }
        public String getParamName() { return paramName; }
        public String getDelta() { return delta; }
    }

    /**
     * Stateful incremental parser for Muse-Glimmer ATEM tool calls
     * ({@code <atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>}).
     *
     * <p>Emits {@link AtemStreamEvent.Kind#TOOL_START}, live {@link AtemStreamEvent.Kind#TOOL_ARGS_DELTA}
     * string chunks, and {@link AtemStreamEvent.Kind#TOOL_END} as tokens arrive so streaming SSE clients
     * never stall or hit idle timeouts during large tool-argument writes.</p>
     */
    public static final class AtemStreamParser {
        private static final String OPEN_BLOCK = "<atem:function_calls>";
        private static final String CLOSE_BLOCK = "</atem:function_calls>";
        private static final String OPEN_INVOKE_PREFIX = "<atem:invoke ";
        private static final String CLOSE_INVOKE = "</atem:invoke>";
        private static final String OPEN_PARAM_PREFIX = "<atem:parameter ";
        private static final String CLOSE_PARAM = "</atem:parameter>";
        private static final Pattern NAME_ATTR = Pattern.compile("name=\"([^\"]+)\"");

        private enum State { PROSE, IN_BLOCK, IN_INVOKE, IN_PARAM }

        private State state = State.PROSE;
        private final StringBuilder buf = new StringBuilder();
        private int callIndex = -1;
        private String currentTool = null;
        private String currentParam = null;

        /** Feed the next token/chunk and collect all newly ready incremental events. */
        public List<AtemStreamEvent> feed(String chunk) {
            if (chunk == null || chunk.isEmpty()) {
                return List.of();
            }
            buf.append(chunk);
            List<AtemStreamEvent> events = new ArrayList<>();
            boolean progress = true;
            while (progress) {
                progress = false;
                switch (state) {
                    case PROSE: {
                        int idx = buf.indexOf(OPEN_BLOCK);
                        if (idx >= 0) {
                            if (idx > 0) {
                                events.add(new AtemStreamEvent(AtemStreamEvent.Kind.CONTENT, -1, null, null,
                                        buf.substring(0, idx)));
                            }
                            buf.delete(0, idx + OPEN_BLOCK.length());
                            state = State.IN_BLOCK;
                            progress = true;
                        } else {
                            int safeLen = safePrefixLength(buf, OPEN_BLOCK);
                            if (safeLen > 0) {
                                events.add(new AtemStreamEvent(AtemStreamEvent.Kind.CONTENT, -1, null, null,
                                        buf.substring(0, safeLen)));
                                buf.delete(0, safeLen);
                            }
                        }
                        break;
                    }
                    case IN_BLOCK: {
                        int closeIdx = buf.indexOf(CLOSE_BLOCK);
                        int invokeIdx = buf.indexOf(OPEN_INVOKE_PREFIX);
                        if (invokeIdx >= 0 && (closeIdx < 0 || invokeIdx < closeIdx)) {
                            int tagEnd = buf.indexOf(">", invokeIdx);
                            if (tagEnd >= 0) {
                                String tag = buf.substring(invokeIdx, tagEnd + 1);
                                Matcher m = NAME_ATTR.matcher(tag);
                                currentTool = m.find() ? unescapeXmlAttr(m.group(1)) : "";
                                callIndex++;
                                buf.delete(0, tagEnd + 1);
                                state = State.IN_INVOKE;
                                events.add(new AtemStreamEvent(
                                        AtemStreamEvent.Kind.TOOL_START, callIndex, currentTool, null, ""));
                                progress = true;
                            }
                        } else if (closeIdx >= 0) {
                            buf.delete(0, closeIdx + CLOSE_BLOCK.length());
                            state = State.PROSE;
                            progress = true;
                        }
                        break;
                    }
                    case IN_INVOKE: {
                        int closeIdx = buf.indexOf(CLOSE_INVOKE);
                        int paramIdx = buf.indexOf(OPEN_PARAM_PREFIX);
                        if (paramIdx >= 0 && (closeIdx < 0 || paramIdx < closeIdx)) {
                            int tagEnd = buf.indexOf(">", paramIdx);
                            if (tagEnd >= 0) {
                                String tag = buf.substring(paramIdx, tagEnd + 1);
                                Matcher m = NAME_ATTR.matcher(tag);
                                currentParam = m.find() ? unescapeXmlAttr(m.group(1)) : "";
                                buf.delete(0, tagEnd + 1);
                                state = State.IN_PARAM;
                                progress = true;
                            }
                        } else if (closeIdx >= 0) {
                            buf.delete(0, closeIdx + CLOSE_INVOKE.length());
                            events.add(new AtemStreamEvent(
                                    AtemStreamEvent.Kind.TOOL_END, callIndex, currentTool, null, ""));
                            currentTool = null;
                            state = State.IN_BLOCK;
                            progress = true;
                        }
                        break;
                    }
                    case IN_PARAM: {
                        int closeIdx = buf.indexOf(CLOSE_PARAM);
                        if (closeIdx >= 0) {
                            if (closeIdx > 0) {
                                events.add(new AtemStreamEvent(AtemStreamEvent.Kind.TOOL_ARGS_DELTA,
                                        callIndex, currentTool, currentParam, buf.substring(0, closeIdx)));
                            }
                            buf.delete(0, closeIdx + CLOSE_PARAM.length());
                            currentParam = null;
                            state = State.IN_INVOKE;
                            progress = true;
                        } else {
                            int safeLen = safePrefixLength(buf, CLOSE_PARAM);
                            if (safeLen > 0) {
                                events.add(new AtemStreamEvent(AtemStreamEvent.Kind.TOOL_ARGS_DELTA,
                                        callIndex, currentTool, currentParam, buf.substring(0, safeLen)));
                                buf.delete(0, safeLen);
                            }
                        }
                        break;
                    }
                }
            }
            return events;
        }

        /** Flush any trailing prose when the stream ends. */
        public List<AtemStreamEvent> finish() {
            if (state == State.PROSE && buf.length() > 0) {
                String tail = buf.toString();
                buf.setLength(0);
                return List.of(new AtemStreamEvent(AtemStreamEvent.Kind.CONTENT, -1, null, null, tail));
            }
            return List.of();
        }

        private static int safePrefixLength(StringBuilder sb, String marker) {
            int maxKeep = Math.min(sb.length(), marker.length() - 1);
            for (int keep = maxKeep; keep > 0; keep--) {
                boolean match = true;
                int start = sb.length() - keep;
                for (int i = 0; i < keep; i++) {
                    if (sb.charAt(start + i) != marker.charAt(i)) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    return start;
                }
            }
            return sb.length();
        }
    }
}
