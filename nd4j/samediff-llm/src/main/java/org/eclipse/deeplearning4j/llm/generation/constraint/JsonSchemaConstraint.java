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

import org.nd4j.shade.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;
import java.util.regex.Pattern;
import java.util.regex.PatternSyntaxException;

/**
 * Incremental JSON Schema {@link TextConstraint} for OpenAI-compatible {@code response_format: json_schema}
 * structured decoding.
 *
 * <p>Uses a cloneable character-level RFC 8259 JSON + Schema state machine with prefix-snapshot
 * caching so evaluating {@code K} candidate tokens against an emitted prefix of length {@code N}
 * runs in {@code O(K * len(piece))} instead of {@code O(K * N)} (zero per-candidate byte copies or
 * full-prefix re-parses):
 * <ul>
 *   <li>{@code type}: {@code object}, {@code array}, {@code string}, {@code integer}, {@code number},
 *       {@code boolean}, {@code null} (single string or union list)</li>
 *   <li>{@code properties} &amp; {@code additionalProperties: false}: rejects disallowed keys immediately
 *       (including partial string prefixes that cannot match any remaining allowed property)</li>
 *   <li>{@code required}: prevents closing an object ({@code &#125;}) until all required keys are present</li>
 *   <li>{@code enum} / {@code const}: enforces allowed values and prefix-checks partial string values</li>
 *   <li>Nested {@code properties} objects and {@code items} arrays</li>
 * </ul>
 */
public class JsonSchemaConstraint implements TextConstraint {

    public static final String TYPE = "json_schema";

    private static final ObjectMapper MAPPER = new ObjectMapper();

    private final SchemaNode rootSchema;
    private volatile CachedPrefix lastPrefix;
    private final AtomicLong prefixCacheHits = new AtomicLong(0L);

    private static final class CachedPrefix {
        final String text;
        final IncrementalState state;

        CachedPrefix(String text, IncrementalState state) {
            this.text = text;
            this.state = state;
        }
    }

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
        Object inner = raw.get("schema");
        if (inner instanceof Map && !raw.containsKey("properties") && !raw.containsKey("type")) {
            return (Map<String, Object>) inner;
        }
        return raw;
    }

    public long getPrefixCacheHits() {
        return prefixCacheHits.get();
    }

    @Override
    public boolean canExtend(String currentText, String piece) {
        String prefix = currentText == null ? "" : currentText;
        String ext = piece == null ? "" : piece;
        if (prefix.isEmpty() && ext.isEmpty()) {
            return true;
        }
        IncrementalState base = stateForPrefix(prefix);
        if (base.invalid) {
            return false;
        }
        if (ext.isEmpty()) {
            return true;
        }
        IncrementalState next = base.copy();
        next.advance(ext, 0, ext.length());
        return !next.invalid;
    }

    @Override
    public boolean canPrunePrefix(String currentText, String prefix) {
        return prefix != null && !prefix.isEmpty() && !canExtend(currentText, prefix);
    }

    @Override
    public boolean isAccepting(String text) {
        if (text == null || text.isEmpty()) {
            return false;
        }
        IncrementalState state = stateForPrefix(text);
        return state.isAccepting();
    }

    @Override
    public String type() {
        return TYPE;
    }

    @Override
    public TextConstraint reset() {
        lastPrefix = null;
        return this;
    }

    private IncrementalState stateForPrefix(String prefix) {
        if (prefix.isEmpty()) {
            return new IncrementalState(rootSchema);
        }
        CachedPrefix cached = lastPrefix;
        if (cached != null) {
            if (cached.text.equals(prefix)) {
                prefixCacheHits.incrementAndGet();
                return cached.state;
            }
            if (!cached.state.invalid && prefix.startsWith(cached.text)) {
                prefixCacheHits.incrementAndGet();
                IncrementalState extended = cached.state.copy();
                extended.advance(prefix, cached.text.length(), prefix.length());
                lastPrefix = new CachedPrefix(prefix, extended);
                return extended;
            }
        }
        IncrementalState fresh = new IncrementalState(rootSchema);
        fresh.advance(prefix, 0, prefix.length());
        lastPrefix = new CachedPrefix(prefix, fresh);
        return fresh;
    }

    // ------------------------------------------------------------------------
    // Cloneable character-level incremental JSON + Schema state machine
    // ------------------------------------------------------------------------

    private enum Mode {
        EXPECT_VALUE,
        OBJ_EXPECT_KEY_OR_END,
        OBJ_EXPECT_KEY,
        OBJ_EXPECT_COLON,
        OBJ_AFTER_VALUE,
        ARR_EXPECT_VALUE_OR_END,
        ARR_AFTER_VALUE,
        IN_STRING,
        IN_NUMBER,
        IN_LITERAL,
        DONE
    }

    private enum NumStage {
        MINUS,
        ZERO,
        INT,
        DOT,
        FRAC,
        EXP,
        EXP_SIGN,
        EXP_DIGITS
    }

    private static final class ContainerFrame {
        final boolean isObject;
        final SchemaNode schema;
        final Set<String> seenKeys;

        ContainerFrame(boolean isObject, SchemaNode schema) {
            this.isObject = isObject;
            this.schema = schema;
            this.seenKeys = isObject ? new HashSet<>() : Collections.emptySet();
        }

        private ContainerFrame(boolean isObject, SchemaNode schema, Set<String> seenKeys) {
            this.isObject = isObject;
            this.schema = schema;
            this.seenKeys = isObject ? new HashSet<>(seenKeys) : Collections.emptySet();
        }

        ContainerFrame copy() {
            return new ContainerFrame(isObject, schema, seenKeys);
        }
    }

    private static final class IncrementalState {
        final SchemaNode rootSchema;
        final List<ContainerFrame> stack;
        Mode mode;
        boolean invalid;
        String pendingFieldName;

        // Active string state
        boolean stringIsKey;
        boolean stringEscape;
        int unicodeRemaining;
        int unicodeAccum;
        SchemaNode activeScalarSchema;
        final StringBuilder tokenBuf;

        // Active number state
        NumStage numStage;

        // Active literal state ("true", "false", "null")
        String targetLiteral;
        Object targetLiteralValue;
        int literalPos;

        IncrementalState(SchemaNode rootSchema) {
            this.rootSchema = rootSchema;
            this.stack = new ArrayList<>(4);
            this.mode = Mode.EXPECT_VALUE;
            this.tokenBuf = new StringBuilder(16);
        }

        private IncrementalState(IncrementalState src) {
            this.rootSchema = src.rootSchema;
            this.stack = new ArrayList<>(src.stack.size() + 1);
            for (int i = 0; i < src.stack.size(); i++) {
                this.stack.add(src.stack.get(i).copy());
            }
            this.mode = src.mode;
            this.invalid = src.invalid;
            this.pendingFieldName = src.pendingFieldName;
            this.stringIsKey = src.stringIsKey;
            this.stringEscape = src.stringEscape;
            this.unicodeRemaining = src.unicodeRemaining;
            this.unicodeAccum = src.unicodeAccum;
            this.activeScalarSchema = src.activeScalarSchema;
            this.tokenBuf = new StringBuilder(src.tokenBuf);
            this.numStage = src.numStage;
            this.targetLiteral = src.targetLiteral;
            this.targetLiteralValue = src.targetLiteralValue;
            this.literalPos = src.literalPos;
        }

        IncrementalState copy() {
            return new IncrementalState(this);
        }

        void advance(String s, int start, int end) {
            for (int i = start; i < end && !invalid; i++) {
                step(s.charAt(i));
            }
        }

        boolean isAccepting() {
            if (invalid) {
                return false;
            }
            if (mode == Mode.DONE) {
                return true;
            }
            if (mode == Mode.IN_NUMBER && stack.isEmpty()) {
                return finishNumberValue();
            }
            return false;
        }

        private void step(char c) {
            switch (mode) {
                case DONE:
                    if (!isWs(c)) {
                        invalid = true;
                    }
                    return;

                case EXPECT_VALUE:
                    if (isWs(c)) {
                        return;
                    }
                    beginValue(c);
                    return;

                case OBJ_EXPECT_KEY_OR_END:
                    if (isWs(c)) {
                        return;
                    }
                    if (c == '}') {
                        closeObject();
                        return;
                    }
                    if (c == '"') {
                        beginKeyString();
                        return;
                    }
                    invalid = true;
                    return;

                case OBJ_EXPECT_KEY:
                    if (isWs(c)) {
                        return;
                    }
                    if (c == '"') {
                        beginKeyString();
                        return;
                    }
                    invalid = true;
                    return;

                case OBJ_EXPECT_COLON:
                    if (isWs(c)) {
                        return;
                    }
                    if (c == ':') {
                        mode = Mode.EXPECT_VALUE;
                        return;
                    }
                    invalid = true;
                    return;

                case OBJ_AFTER_VALUE:
                    if (isWs(c)) {
                        return;
                    }
                    if (c == ',') {
                        mode = Mode.OBJ_EXPECT_KEY;
                        return;
                    }
                    if (c == '}') {
                        closeObject();
                        return;
                    }
                    invalid = true;
                    return;

                case ARR_EXPECT_VALUE_OR_END:
                    if (isWs(c)) {
                        return;
                    }
                    if (c == ']') {
                        closeArray();
                        return;
                    }
                    beginValue(c);
                    return;

                case ARR_AFTER_VALUE:
                    if (isWs(c)) {
                        return;
                    }
                    if (c == ',') {
                        mode = Mode.EXPECT_VALUE;
                        return;
                    }
                    if (c == ']') {
                        closeArray();
                        return;
                    }
                    invalid = true;
                    return;

                case IN_STRING:
                    stepString(c);
                    return;

                case IN_NUMBER:
                    stepNumber(c);
                    return;

                case IN_LITERAL:
                    stepLiteral(c);
                    return;

                default:
                    invalid = true;
            }
        }

        private SchemaNode resolveExpectedValueSchema() {
            if (stack.isEmpty()) {
                return rootSchema;
            }
            ContainerFrame top = stack.get(stack.size() - 1);
            if (top.isObject) {
                return top.schema.propertySchema(pendingFieldName);
            }
            return top.schema.items != null ? top.schema.items : SchemaNode.ANY;
        }

        private void beginKeyString() {
            ContainerFrame top = stack.get(stack.size() - 1);
            if (!top.isObject) {
                invalid = true;
                return;
            }
            if (!top.schema.hasMatchingRemainingKeyPrefix("", top.seenKeys)) {
                invalid = true;
                return;
            }
            stringIsKey = true;
            stringEscape = false;
            unicodeRemaining = 0;
            unicodeAccum = 0;
            activeScalarSchema = top.schema;
            tokenBuf.setLength(0);
            mode = Mode.IN_STRING;
        }

        private void beginValue(char c) {
            SchemaNode schema = resolveExpectedValueSchema();
            pendingFieldName = null;
            if (c == '{') {
                if (!schema.allowsType("object")) {
                    invalid = true;
                    return;
                }
                stack.add(new ContainerFrame(true, schema));
                mode = Mode.OBJ_EXPECT_KEY_OR_END;
                return;
            }
            if (c == '[') {
                if (!schema.allowsType("array")) {
                    invalid = true;
                    return;
                }
                stack.add(new ContainerFrame(false, schema));
                mode = Mode.ARR_EXPECT_VALUE_OR_END;
                return;
            }
            if (c == '"') {
                if (!schema.allowsType("string")) {
                    invalid = true;
                    return;
                }
                stringIsKey = false;
                stringEscape = false;
                unicodeRemaining = 0;
                unicodeAccum = 0;
                activeScalarSchema = schema;
                tokenBuf.setLength(0);
                mode = Mode.IN_STRING;
                return;
            }
            if (c == 't') {
                if (!schema.allowsType("boolean")) {
                    invalid = true;
                    return;
                }
                activeScalarSchema = schema;
                targetLiteral = "true";
                targetLiteralValue = Boolean.TRUE;
                literalPos = 1;
                mode = Mode.IN_LITERAL;
                return;
            }
            if (c == 'f') {
                if (!schema.allowsType("boolean")) {
                    invalid = true;
                    return;
                }
                activeScalarSchema = schema;
                targetLiteral = "false";
                targetLiteralValue = Boolean.FALSE;
                literalPos = 1;
                mode = Mode.IN_LITERAL;
                return;
            }
            if (c == 'n') {
                if (!schema.allowsType("null")) {
                    invalid = true;
                    return;
                }
                activeScalarSchema = schema;
                targetLiteral = "null";
                targetLiteralValue = null;
                literalPos = 1;
                mode = Mode.IN_LITERAL;
                return;
            }
            if (c == '-' || (c >= '0' && c <= '9')) {
                if (!schema.allowsType("number") && !schema.allowsType("integer")) {
                    invalid = true;
                    return;
                }
                activeScalarSchema = schema;
                tokenBuf.setLength(0);
                tokenBuf.append(c);
                numStage = (c == '-') ? NumStage.MINUS : (c == '0' ? NumStage.ZERO : NumStage.INT);
                mode = Mode.IN_NUMBER;
                return;
            }
            invalid = true;
        }

        private void stepString(char c) {
            if (unicodeRemaining > 0) {
                int hex = Character.digit(c, 16);
                if (hex < 0) {
                    invalid = true;
                    return;
                }
                unicodeAccum = (unicodeAccum << 4) | hex;
                unicodeRemaining--;
                if (unicodeRemaining == 0) {
                    tokenBuf.append((char) unicodeAccum);
                    checkPartialStringConstraint();
                }
                return;
            }
            if (stringEscape) {
                stringEscape = false;
                switch (c) {
                    case '"': tokenBuf.append('"'); break;
                    case '\\': tokenBuf.append('\\'); break;
                    case '/': tokenBuf.append('/'); break;
                    case 'b': tokenBuf.append('\b'); break;
                    case 'f': tokenBuf.append('\f'); break;
                    case 'n': tokenBuf.append('\n'); break;
                    case 'r': tokenBuf.append('\r'); break;
                    case 't': tokenBuf.append('\t'); break;
                    case 'u':
                        unicodeRemaining = 4;
                        unicodeAccum = 0;
                        return;
                    default:
                        invalid = true;
                        return;
                }
                checkPartialStringConstraint();
                return;
            }
            if (c == '\\') {
                if (!stringIsKey && activeScalarSchema != null
                        && activeScalarSchema.maxLength != null
                        && tokenBuf.codePointCount(0, tokenBuf.length()) >= activeScalarSchema.maxLength) {
                    invalid = true;
                    return;
                }
                stringEscape = true;
                return;
            }
            if (c == '"') {
                String completed = tokenBuf.toString();
                if (stringIsKey) {
                    ContainerFrame top = stack.get(stack.size() - 1);
                    if (top.seenKeys.contains(completed) || !top.schema.allowsProperty(completed)) {
                        invalid = true;
                        return;
                    }
                    top.seenKeys.add(completed);
                    pendingFieldName = completed;
                    mode = Mode.OBJ_EXPECT_COLON;
                } else {
                    if (!activeScalarSchema.matchesScalarValue(completed)) {
                        invalid = true;
                        return;
                    }
                    transitionAfterValue();
                }
                return;
            }
            if (c < 0x20) {
                // RFC 8259 forbids unescaped control chars U+0000..U+001F inside strings.
                invalid = true;
                return;
            }
            tokenBuf.append(c);
            checkPartialStringConstraint();
        }

        private void checkPartialStringConstraint() {
            if (stringIsKey) {
                ContainerFrame top = stack.get(stack.size() - 1);
                if (!top.schema.additionalProperties
                        && !top.schema.hasMatchingRemainingKeyPrefix(tokenBuf.toString(), top.seenKeys)) {
                    invalid = true;
                }
            } else if (activeScalarSchema != null) {
                String partial = tokenBuf.toString();
                if (activeScalarSchema.maxLength != null
                        && partial.codePointCount(0, partial.length()) > activeScalarSchema.maxLength) {
                    invalid = true;
                    return;
                }
                if (activeScalarSchema.hasStringPattern()
                        && !activeScalarSchema.matchesStringPatternPrefix(partial)) {
                    invalid = true;
                    return;
                }
                if (activeScalarSchema.hasStringEnumOrConst()
                        && !activeScalarSchema.matchesStringEnumPrefix(partial)) {
                    invalid = true;
                }
            }
        }

        private void stepNumber(char c) {
            boolean onlyInt = activeScalarSchema != null && activeScalarSchema.isOnlyInteger();
            switch (numStage) {
                case MINUS:
                    if (c == '0') {
                        tokenBuf.append(c);
                        numStage = NumStage.ZERO;
                    } else if (c >= '1' && c <= '9') {
                        tokenBuf.append(c);
                        numStage = NumStage.INT;
                    } else {
                        invalid = true;
                    }
                    return;

                case ZERO:
                    if (c == '.') {
                        if (onlyInt) {
                            invalid = true;
                            return;
                        }
                        tokenBuf.append(c);
                        numStage = NumStage.DOT;
                        return;
                    }
                    if (c == 'e' || c == 'E') {
                        if (onlyInt) {
                            invalid = true;
                            return;
                        }
                        tokenBuf.append(c);
                        numStage = NumStage.EXP;
                        return;
                    }
                    if (isNumberTerminator(c)) {
                        if (!finishNumberValue()) {
                            invalid = true;
                            return;
                        }
                        transitionAfterValue();
                        step(c);
                        return;
                    }
                    invalid = true;
                    return;

                case INT:
                    if (c >= '0' && c <= '9') {
                        tokenBuf.append(c);
                        return;
                    }
                    if (c == '.') {
                        if (onlyInt) {
                            invalid = true;
                            return;
                        }
                        tokenBuf.append(c);
                        numStage = NumStage.DOT;
                        return;
                    }
                    if (c == 'e' || c == 'E') {
                        if (onlyInt) {
                            invalid = true;
                            return;
                        }
                        tokenBuf.append(c);
                        numStage = NumStage.EXP;
                        return;
                    }
                    if (isNumberTerminator(c)) {
                        if (!finishNumberValue()) {
                            invalid = true;
                            return;
                        }
                        transitionAfterValue();
                        step(c);
                        return;
                    }
                    invalid = true;
                    return;

                case DOT:
                    if (c >= '0' && c <= '9') {
                        tokenBuf.append(c);
                        numStage = NumStage.FRAC;
                    } else {
                        invalid = true;
                    }
                    return;

                case FRAC:
                    if (c >= '0' && c <= '9') {
                        tokenBuf.append(c);
                        return;
                    }
                    if (c == 'e' || c == 'E') {
                        tokenBuf.append(c);
                        numStage = NumStage.EXP;
                        return;
                    }
                    if (isNumberTerminator(c)) {
                        if (!finishNumberValue()) {
                            invalid = true;
                            return;
                        }
                        transitionAfterValue();
                        step(c);
                        return;
                    }
                    invalid = true;
                    return;

                case EXP:
                    if (c == '+' || c == '-') {
                        tokenBuf.append(c);
                        numStage = NumStage.EXP_SIGN;
                    } else if (c >= '0' && c <= '9') {
                        tokenBuf.append(c);
                        numStage = NumStage.EXP_DIGITS;
                    } else {
                        invalid = true;
                    }
                    return;

                case EXP_SIGN:
                    if (c >= '0' && c <= '9') {
                        tokenBuf.append(c);
                        numStage = NumStage.EXP_DIGITS;
                    } else {
                        invalid = true;
                    }
                    return;

                case EXP_DIGITS:
                    if (c >= '0' && c <= '9') {
                        tokenBuf.append(c);
                        return;
                    }
                    if (isNumberTerminator(c)) {
                        if (!finishNumberValue()) {
                            invalid = true;
                            return;
                        }
                        transitionAfterValue();
                        step(c);
                        return;
                    }
                    invalid = true;
                    return;
            }
        }

        private boolean finishNumberValue() {
            if (numStage != NumStage.ZERO && numStage != NumStage.INT
                    && numStage != NumStage.FRAC && numStage != NumStage.EXP_DIGITS) {
                return false;
            }
            if (activeScalarSchema == null || (!activeScalarSchema.hasConst && activeScalarSchema.enumValues == null)) {
                return true;
            }
            try {
                Number parsed = (numStage == NumStage.ZERO || numStage == NumStage.INT)
                        ? Long.valueOf(tokenBuf.toString())
                        : Double.valueOf(tokenBuf.toString());
                return activeScalarSchema.matchesScalarValue(parsed);
            } catch (NumberFormatException e) {
                return false;
            }
        }

        private void stepLiteral(char c) {
            if (literalPos >= targetLiteral.length() || targetLiteral.charAt(literalPos) != c) {
                invalid = true;
                return;
            }
            literalPos++;
            if (literalPos == targetLiteral.length()) {
                if (activeScalarSchema != null && !activeScalarSchema.matchesScalarValue(targetLiteralValue)) {
                    invalid = true;
                    return;
                }
                transitionAfterValue();
            }
        }

        private void closeObject() {
            if (stack.isEmpty()) {
                invalid = true;
                return;
            }
            ContainerFrame top = stack.remove(stack.size() - 1);
            if (!top.isObject || !top.seenKeys.containsAll(top.schema.required)) {
                invalid = true;
                return;
            }
            pendingFieldName = null;
            transitionAfterValue();
        }

        private void closeArray() {
            if (stack.isEmpty()) {
                invalid = true;
                return;
            }
            ContainerFrame top = stack.remove(stack.size() - 1);
            if (top.isObject) {
                invalid = true;
                return;
            }
            pendingFieldName = null;
            transitionAfterValue();
        }

        private void transitionAfterValue() {
            if (stack.isEmpty()) {
                mode = Mode.DONE;
                return;
            }
            ContainerFrame parent = stack.get(stack.size() - 1);
            mode = parent.isObject ? Mode.OBJ_AFTER_VALUE : Mode.ARR_AFTER_VALUE;
        }

        private static boolean isWs(char c) {
            return c == ' ' || c == '\t' || c == '\r' || c == '\n';
        }

        private static boolean isNumberTerminator(char c) {
            return isWs(c) || c == ',' || c == '}' || c == ']';
        }
    }

    // ------------------------------------------------------------------------
    // Parsed JSON Schema tree
    // ------------------------------------------------------------------------

    private static final class SchemaNode {
        static final SchemaNode ANY = new SchemaNode(
                Collections.emptySet(), Collections.emptyMap(), Collections.emptySet(),
                true, null, null, false, null, null, null, false, null, null);

        final Set<String> types;
        final Map<String, SchemaNode> properties;
        final Set<String> required;
        final boolean additionalProperties;
        final SchemaNode items;
        final List<Object> enumValues;
        final boolean hasConst;
        final Object constValue;
        final String patternSource;
        final Pattern compiledPattern;
        final boolean invalidPattern;
        final Integer minLength;
        final Integer maxLength;

        SchemaNode(Set<String> types,
                   Map<String, SchemaNode> properties,
                   Set<String> required,
                   boolean additionalProperties,
                   SchemaNode items,
                   List<Object> enumValues,
                   boolean hasConst,
                   Object constValue,
                   String patternSource,
                   Pattern compiledPattern,
                   boolean invalidPattern,
                   Integer minLength,
                   Integer maxLength) {
            this.types = types;
            this.properties = properties;
            this.required = required;
            this.additionalProperties = additionalProperties;
            this.items = items;
            this.enumValues = enumValues;
            this.hasConst = hasConst;
            this.constValue = constValue;
            this.patternSource = patternSource;
            this.compiledPattern = compiledPattern;
            this.invalidPattern = invalidPattern;
            this.minLength = minLength;
            this.maxLength = maxLength;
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

            String patternSource = null;
            Pattern compiledPattern = null;
            boolean invalidPattern = false;
            Object rawPattern = map.get("pattern");
            if (rawPattern instanceof String && !((String) rawPattern).isEmpty()) {
                patternSource = (String) rawPattern;
                try {
                    compiledPattern = Ecma262RegexCompiler.compile(patternSource);
                } catch (PatternSyntaxException invalid) {
                    invalidPattern = true;
                }
            }

            Integer minLength = (map.get("minLength") instanceof Number)
                    ? ((Number) map.get("minLength")).intValue() : null;
            Integer maxLength = (map.get("maxLength") instanceof Number)
                    ? ((Number) map.get("maxLength")).intValue() : null;

            return new SchemaNode(
                    Collections.unmodifiableSet(types),
                    Collections.unmodifiableMap(props),
                    Collections.unmodifiableSet(required),
                    additionalProperties,
                    items,
                    enumVals,
                    hasConst,
                    constVal,
                    patternSource,
                    compiledPattern,
                    invalidPattern,
                    minLength,
                    maxLength);
        }

        boolean allowsType(String jsonType) {
            return types.isEmpty() || types.contains(jsonType);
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

        boolean hasStringPattern() {
            return compiledPattern != null || invalidPattern;
        }

        boolean matchesStringPatternPrefix(String partial) {
            if (invalidPattern) {
                return false;
            }
            return Ecma262RegexCompiler.matchesPrefix(patternSource, partial);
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
            if (value instanceof String) {
                String text = (String) value;
                int cpLen = text.codePointCount(0, text.length());
                if (minLength != null && cpLen < minLength) {
                    return false;
                }
                if (maxLength != null && cpLen > maxLength) {
                    return false;
                }
                if (invalidPattern) {
                    return false;
                }
                if (compiledPattern != null && !Ecma262RegexCompiler.matchesComplete(compiledPattern, text)) {
                    return false;
                }
            }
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
