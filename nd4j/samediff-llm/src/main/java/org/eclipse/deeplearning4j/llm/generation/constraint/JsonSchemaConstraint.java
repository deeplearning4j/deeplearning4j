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

package org.eclipse.deeplearning4j.llm.generation.constraint;

import org.nd4j.shade.jackson.core.JsonFactory;
import org.nd4j.shade.jackson.core.JsonParser;
import org.nd4j.shade.jackson.core.JsonToken;
import org.nd4j.shade.jackson.core.async.ByteArrayFeeder;
import org.nd4j.shade.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.Collection;
import java.util.Collections;
import java.util.Deque;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Incremental JSON Schema {@link TextConstraint} for OpenAI-compatible {@code response_format: json_schema}
 * structured decoding.
 *
 * <p>Validates both JSON syntax and schema structure prefix-by-prefix on every candidate token:
 * <ul>
 *   <li>{@code type}: {@code object}, {@code array}, {@code string}, {@code integer}, {@code number},
 *       {@code boolean}, {@code null} (single string or union list)</li>
 *   <li>{@code properties} &amp; {@code additionalProperties: false}: rejects disallowed keys immediately
 *       (including partial string prefixes that cannot match any remaining allowed property)</li>
 *   <li>{@code required}: prevents closing an object ({@code &#125;}) until all required keys are present</li>
 *   <li>{@code enum} / {@code const}: enforces allowed values and prefix-checks partial string values</li>
 *   <li>Nested {@code properties} objects and {@code items} arrays</li>
 * </ul>
 * </p>
 */
public class JsonSchemaConstraint implements TextConstraint {

    public static final String TYPE = "json_schema";

    private static final JsonFactory JSON_FACTORY = new JsonFactory()
            .disable(JsonFactory.Feature.CANONICALIZE_FIELD_NAMES)
            .disable(JsonFactory.Feature.INTERN_FIELD_NAMES);

    private static final ObjectMapper MAPPER = new ObjectMapper();

    private final SchemaNode rootSchema;

    public JsonSchemaConstraint(Map<String, Object> rawSchema) {
        this.rootSchema = SchemaNode.parse(unwrapOpenAiSchema(rawSchema));
    }

    @SuppressWarnings("unchecked")
    public static JsonSchemaConstraint fromJson(String schemaJson) throws IOException {
        if (schemaJson == null || schemaJson.isBlank()) {
            return new JsonSchemaConstraint(Collections.emptyMap());
        }
        Map<String, Object> parsed = MAPPER.readValue(schemaJson, Map.class);
        return new JsonSchemaConstraint(parsed);
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> unwrapOpenAiSchema(Map<String, Object> raw) {
        if (raw == null || raw.isEmpty()) {
            return Collections.emptyMap();
        }
        // Unwrap OpenAI envelope: { "name": "...", "strict": true, "schema": { ... } }
        Object inner = raw.get("schema");
        if (inner instanceof Map && !raw.containsKey("properties") && !raw.containsKey("type")) {
            return (Map<String, Object>) inner;
        }
        return raw;
    }

    @Override
    public boolean canExtend(String currentText, String piece) {
        String combined = (currentText == null ? "" : currentText) + (piece == null ? "" : piece);
        if (combined.isEmpty()) {
            return true;
        }
        EvalResult res = evaluate(combined);
        return !res.invalid;
    }

    @Override
    public boolean isAccepting(String text) {
        if (text == null || text.isEmpty()) {
            return false;
        }
        EvalResult res = evaluate(text);
        return !res.invalid && res.complete;
    }

    @Override
    public String type() {
        return TYPE;
    }

    @Override
    public TextConstraint reset() {
        return this;
    }

    private EvalResult evaluate(String text) {
        EvalResult result = new EvalResult();
        String trimmedLead = JsonObjectConstraint.stripLeadingJsonWhitespace(text);
        if (trimmedLead.isEmpty()) {
            return result;
        }
        // Quick first-character check against allowed root types
        if (!isValidFirstChar(trimmedLead.charAt(0), rootSchema)) {
            result.invalid = true;
            return result;
        }

        // First validate basic JSON syntax via non-blocking parser
        if (!hasValidLiteralPrefixes(text)) {
            result.invalid = true;
            return result;
        }

        byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
        Deque<ContainerFrame> stack = new ArrayDeque<>();
        boolean rootSeen = false;
        boolean rootDone = false;
        int lastTokenEndOffset = 0;
        String pendingFieldName = null;

        try (JsonParser parser = JSON_FACTORY.createNonBlockingByteArrayParser()) {
            ((ByteArrayFeeder) parser.getNonBlockingInputFeeder()).feedInput(bytes, 0, bytes.length);
            JsonToken token;
            while ((token = parser.nextToken()) != JsonToken.NOT_AVAILABLE && token != null) {
                if (rootDone) {
                    result.invalid = true;
                    return result;
                }
                if (token == JsonToken.FIELD_NAME) {
                    if (stack.isEmpty() || !stack.peek().isObject) {
                        result.invalid = true;
                        return result;
                    }
                    ContainerFrame frame = stack.peek();
                    String field = parser.getCurrentName();
                    if (frame.seenKeys.contains(field)) {
                        result.invalid = true;
                        return result;
                    }
                    if (!frame.schema.allowsProperty(field)) {
                        result.invalid = true;
                        return result;
                    }
                    frame.seenKeys.add(field);
                    pendingFieldName = field;
                    lastTokenEndOffset = safeByteOffset(parser, bytes.length);
                    continue;
                }

                if (token == JsonToken.END_OBJECT) {
                    if (stack.isEmpty() || !stack.peek().isObject) {
                        result.invalid = true;
                        return result;
                    }
                    ContainerFrame closed = stack.pop();
                    if (!closed.seenKeys.containsAll(closed.schema.required)) {
                        result.invalid = true;
                        return result;
                    }
                    pendingFieldName = null;
                    lastTokenEndOffset = safeByteOffset(parser, bytes.length);
                    if (stack.isEmpty()) {
                        rootDone = true;
                    }
                    continue;
                }

                if (token == JsonToken.END_ARRAY) {
                    if (stack.isEmpty() || stack.peek().isObject) {
                        result.invalid = true;
                        return result;
                    }
                    stack.pop();
                    pendingFieldName = null;
                    lastTokenEndOffset = safeByteOffset(parser, bytes.length);
                    if (stack.isEmpty()) {
                        rootDone = true;
                    }
                    continue;
                }

                // Value token (root, object field value, or array element)
                SchemaNode valueSchema = resolveExpectedValueSchema(stack, pendingFieldName, rootSeen);
                rootSeen = true;
                pendingFieldName = null;

                if (!matchesTokenType(token, valueSchema)) {
                    result.invalid = true;
                    return result;
                }

                if (token == JsonToken.START_OBJECT) {
                    stack.push(new ContainerFrame(true, valueSchema));
                } else if (token == JsonToken.START_ARRAY) {
                    stack.push(new ContainerFrame(false, valueSchema));
                } else {
                    // Scalar token completed: check enum / const constraints
                    Object scalarVal = extractScalarValue(parser, token);
                    if (!valueSchema.matchesScalarValue(scalarVal)) {
                        result.invalid = true;
                        return result;
                    }
                    if (stack.isEmpty()) {
                        rootDone = true;
                    }
                }
                lastTokenEndOffset = safeByteOffset(parser, bytes.length);
            }
        } catch (IOException e) {
            result.invalid = true;
            return result;
        }

        if (rootDone) {
            for (int i = lastTokenEndOffset; i < bytes.length; i++) {
                if (!JsonObjectConstraint.isJsonWhitespace((char) bytes[i])) {
                    result.invalid = true;
                    return result;
                }
            }
            result.complete = true;
            return result;
        }

        // Check partial trailing token (unterminated key or string/number/literal prefix)
        if (!validateTrailingPartialToken(text, bytes, lastTokenEndOffset, stack, pendingFieldName, rootSeen)) {
            result.invalid = true;
            return result;
        }

        return result;
    }

    private SchemaNode resolveExpectedValueSchema(
            Deque<ContainerFrame> stack, String pendingFieldName, boolean rootSeen) {
        if (stack.isEmpty()) {
            return rootSeen ? SchemaNode.ANY : rootSchema;
        }
        ContainerFrame parent = stack.peek();
        if (parent.isObject) {
            return parent.schema.propertySchema(pendingFieldName);
        }
        return parent.schema.items != null ? parent.schema.items : SchemaNode.ANY;
    }

    private boolean validateTrailingPartialToken(
            String fullText,
            byte[] bytes,
            int offset,
            Deque<ContainerFrame> stack,
            String pendingFieldName,
            boolean rootSeen) {
        if (offset < 0 || offset >= bytes.length) {
            return true;
        }
        String tail = new String(bytes, offset, bytes.length - offset, StandardCharsets.UTF_8);
        String trimmed = stripLeadingSeparators(tail);
        if (trimmed.isEmpty()) {
            return true;
        }

        // Inside an object expecting a property key (not a value)
        if (!stack.isEmpty() && stack.peek().isObject && pendingFieldName == null) {
            ContainerFrame obj = stack.peek();
            if (trimmed.charAt(0) == '"') {
                // Partial or complete key before ':'
                int closingQuote = findClosingQuote(trimmed, 1);
                if (closingQuote < 0) {
                    String partialKey = unescapePartial(trimmed.substring(1));
                    return obj.schema.hasMatchingRemainingKeyPrefix(partialKey, obj.seenKeys);
                } else {
                    String completedKey = unescapePartial(trimmed.substring(1, closingQuote));
                    if (obj.seenKeys.contains(completedKey) || !obj.schema.allowsProperty(completedKey)) {
                        return false;
                    }
                }
            }
            return true;
        }

        // Expecting a value (for root, pendingFieldName, or array item)
        SchemaNode expected = resolveExpectedValueSchema(stack, pendingFieldName, rootSeen);
        char first = trimmed.charAt(0);
        if (!isValidFirstChar(first, expected)) {
            return false;
        }
        if (first == '"' && expected.hasStringEnumOrConst()) {
            int closing = findClosingQuote(trimmed, 1);
            if (closing < 0) {
                String partialVal = unescapePartial(trimmed.substring(1));
                return expected.matchesStringEnumPrefix(partialVal);
            } else {
                String completedVal = unescapePartial(trimmed.substring(1, closing));
                return expected.matchesScalarValue(completedVal);
            }
        }
        if ((first == '-' || (first >= '0' && first <= '9'))
                && expected.isOnlyInteger()
                && (trimmed.indexOf('.') >= 0 || trimmed.indexOf('e') >= 0 || trimmed.indexOf('E') >= 0)) {
            return false;
        }
        return true;
    }

    private static String stripLeadingSeparators(String s) {
        int i = 0;
        while (i < s.length()) {
            char c = s.charAt(i);
            if (JsonObjectConstraint.isJsonWhitespace(c) || c == ',' || c == ':' || c == '{' || c == '[') {
                i++;
            } else {
                break;
            }
        }
        return s.substring(i);
    }

    private static int findClosingQuote(String s, int fromIdx) {
        boolean escaped = false;
        for (int i = fromIdx; i < s.length(); i++) {
            char c = s.charAt(i);
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                return i;
            }
        }
        return -1;
    }

    private static String unescapePartial(String raw) {
        if (raw.indexOf('\\') < 0) {
            return raw;
        }
        StringBuilder sb = new StringBuilder(raw.length());
        for (int i = 0; i < raw.length(); i++) {
            char c = raw.charAt(i);
            if (c == '\\' && i + 1 < raw.length()) {
                char next = raw.charAt(++i);
                switch (next) {
                    case '"': sb.append('"'); break;
                    case '\\': sb.append('\\'); break;
                    case '/': sb.append('/'); break;
                    case 'n': sb.append('\n'); break;
                    case 'r': sb.append('\r'); break;
                    case 't': sb.append('\t'); break;
                    default: sb.append(next); break;
                }
            } else if (c != '\\') {
                sb.append(c);
            }
        }
        return sb.toString();
    }

    private static boolean isValidFirstChar(char c, SchemaNode schema) {
        if (schema == null || schema.types.isEmpty()) {
            return true;
        }
        if (c == '{') return schema.types.contains("object");
        if (c == '[') return schema.types.contains("array");
        if (c == '"') return schema.types.contains("string");
        if (c == 't' || c == 'f') return schema.types.contains("boolean");
        if (c == 'n') return schema.types.contains("null");
        if (c == '-' || (c >= '0' && c <= '9')) {
            return schema.types.contains("number") || schema.types.contains("integer");
        }
        return false;
    }

    private static boolean matchesTokenType(JsonToken token, SchemaNode schema) {
        if (schema == null || schema.types.isEmpty()) {
            return true;
        }
        switch (token) {
            case START_OBJECT:
                return schema.types.contains("object");
            case START_ARRAY:
                return schema.types.contains("array");
            case VALUE_STRING:
                return schema.types.contains("string");
            case VALUE_NUMBER_INT:
                return schema.types.contains("integer") || schema.types.contains("number");
            case VALUE_NUMBER_FLOAT:
                return schema.types.contains("number");
            case VALUE_TRUE:
            case VALUE_FALSE:
                return schema.types.contains("boolean");
            case VALUE_NULL:
                return schema.types.contains("null");
            default:
                return true;
        }
    }

    private static Object extractScalarValue(JsonParser parser, JsonToken token) throws IOException {
        switch (token) {
            case VALUE_STRING:
                return parser.getText();
            case VALUE_NUMBER_INT:
                return parser.getLongValue();
            case VALUE_NUMBER_FLOAT:
                return parser.getDoubleValue();
            case VALUE_TRUE:
                return Boolean.TRUE;
            case VALUE_FALSE:
                return Boolean.FALSE;
            case VALUE_NULL:
            default:
                return null;
        }
    }

    private static int safeByteOffset(JsonParser parser, int max) {
        long off = parser.getCurrentLocation().getByteOffset();
        if (off < 0) return 0;
        return (int) Math.min(off, max);
    }

    private static boolean hasValidLiteralPrefixes(String text) {
        boolean inString = false;
        boolean escaped = false;
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (inString) {
                if (escaped) escaped = false;
                else if (c == '\\') escaped = true;
                else if (c == '"') inString = false;
                continue;
            }
            if (c == '"') {
                inString = true;
                continue;
            }
            String literal = c == 't' ? "true" : c == 'f' ? "false" : c == 'n' ? "null" : null;
            if (literal == null) continue;
            for (int j = 0; j < literal.length(); j++) {
                if (i + j == text.length()) return true;
                if (text.charAt(i + j) != literal.charAt(j)) return false;
            }
            i += literal.length() - 1;
            if (i + 1 < text.length()) {
                char next = text.charAt(i + 1);
                if (!JsonObjectConstraint.isJsonWhitespace(next) && next != ',' && next != ']' && next != '}') {
                    return false;
                }
            }
        }
        return true;
    }

    private static final class EvalResult {
        boolean invalid;
        boolean complete;
    }

    private static final class ContainerFrame {
        final boolean isObject;
        final SchemaNode schema;
        final Set<String> seenKeys = new HashSet<>();

        ContainerFrame(boolean isObject, SchemaNode schema) {
            this.isObject = isObject;
            this.schema = schema != null ? schema : SchemaNode.ANY;
        }
    }

    private static final class SchemaNode {
        static final SchemaNode ANY = new SchemaNode(
                Collections.emptySet(), Collections.emptyMap(), Collections.emptySet(),
                true, null, null, false, null);

        final Set<String> types;
        final Map<String, SchemaNode> properties;
        final Set<String> required;
        final boolean additionalProperties;
        final SchemaNode items;
        final List<Object> enumValues;
        final boolean hasConst;
        final Object constValue;

        SchemaNode(Set<String> types,
                   Map<String, SchemaNode> properties,
                   Set<String> required,
                   boolean additionalProperties,
                   SchemaNode items,
                   List<Object> enumValues,
                   boolean hasConst,
                   Object constValue) {
            this.types = types;
            this.properties = properties;
            this.required = required;
            this.additionalProperties = additionalProperties;
            this.items = items;
            this.enumValues = enumValues;
            this.hasConst = hasConst;
            this.constValue = constValue;
        }

        @SuppressWarnings("unchecked")
        static SchemaNode parse(Map<String, Object> map) {
            if (map == null || map.isEmpty()) {
                return ANY;
            }
            Set<String> types = new LinkedHashSet<>();
            Object rawType = map.get("type");
            if (rawType instanceof String) {
                types.add(((String) rawType).trim().toLowerCase());
            } else if (rawType instanceof Collection) {
                for (Object item : (Collection<?>) rawType) {
                    if (item != null) {
                        types.add(String.valueOf(item).trim().toLowerCase());
                    }
                }
            }

            Map<String, SchemaNode> props = new LinkedHashMap<>();
            Object rawProps = map.get("properties");
            if (rawProps instanceof Map) {
                Map<?, ?> propMap = (Map<?, ?>) rawProps;
                for (Map.Entry<?, ?> e : propMap.entrySet()) {
                    if (e.getKey() != null && e.getValue() instanceof Map) {
                        props.put(String.valueOf(e.getKey()), parse((Map<String, Object>) e.getValue()));
                    }
                }
                if (types.isEmpty()) {
                    types.add("object");
                }
            }

            Set<String> required = new LinkedHashSet<>();
            Object rawReq = map.get("required");
            if (rawReq instanceof Collection) {
                for (Object r : (Collection<?>) rawReq) {
                    if (r != null) {
                        required.add(String.valueOf(r));
                    }
                }
            }

            boolean additionalProperties = true;
            Object rawAdd = map.get("additionalProperties");
            if (rawAdd instanceof Boolean) {
                additionalProperties = (Boolean) rawAdd;
            }

            SchemaNode items = null;
            Object rawItems = map.get("items");
            if (rawItems instanceof Map) {
                items = parse((Map<String, Object>) rawItems);
            }

            List<Object> enumVals = null;
            Object rawEnum = map.get("enum");
            if (rawEnum instanceof List) {
                enumVals = (List<Object>) rawEnum;
            }

            boolean hasConst = map.containsKey("const");
            Object constVal = hasConst ? map.get("const") : null;

            return new SchemaNode(
                    Collections.unmodifiableSet(types),
                    Collections.unmodifiableMap(props),
                    Collections.unmodifiableSet(required),
                    additionalProperties,
                    items,
                    enumVals,
                    hasConst,
                    constVal);
        }

        boolean isOnlyInteger() {
            return types.size() == 1 && types.contains("integer");
        }

        boolean allowsProperty(String key) {
            if (properties.containsKey(key)) {
                return true;
            }
            return additionalProperties;
        }

        SchemaNode propertySchema(String key) {
            SchemaNode s = key == null ? null : properties.get(key);
            return s != null ? s : ANY;
        }

        boolean hasMatchingRemainingKeyPrefix(String partialKey, Set<String> seenKeys) {
            if (additionalProperties) {
                return true;
            }
            for (String candidate : properties.keySet()) {
                if (!seenKeys.contains(candidate) && candidate.startsWith(partialKey)) {
                    return true;
                }
            }
            return false;
        }

        boolean hasStringEnumOrConst() {
            if (hasConst && constValue instanceof String) {
                return true;
            }
            if (enumValues != null) {
                for (Object v : enumValues) {
                    if (v instanceof String) {
                        return true;
                    }
                }
            }
            return false;
        }

        boolean matchesStringEnumPrefix(String partial) {
            if (hasConst) {
                return constValue instanceof String && ((String) constValue).startsWith(partial);
            }
            if (enumValues != null) {
                for (Object v : enumValues) {
                    if (v instanceof String && ((String) v).startsWith(partial)) {
                        return true;
                    }
                }
                return false;
            }
            return true;
        }

        boolean matchesScalarValue(Object value) {
            if (hasConst && !valuesEqual(constValue, value)) {
                return false;
            }
            if (enumValues != null) {
                for (Object allowed : enumValues) {
                    if (valuesEqual(allowed, value)) {
                        return true;
                    }
                }
                return false;
            }
            return true;
        }

        private static boolean valuesEqual(Object a, Object b) {
            if (a == b) return true;
            if (a == null || b == null) return false;
            if (a instanceof Number && b instanceof Number) {
                return Double.compare(((Number) a).doubleValue(), ((Number) b).doubleValue()) == 0;
            }
            return a.equals(b);
        }
    }
}
