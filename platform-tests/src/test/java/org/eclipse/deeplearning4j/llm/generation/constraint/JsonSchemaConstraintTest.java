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

import org.eclipse.deeplearning4j.llm.generation.ToolSchemaValidator;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests for Basalt PR #5643: unanchored/partial JSON Schema {@code pattern}, per-branch {@code ^}/{@code $},
 * negated character-class shorthands ({@code [\D]}/{@code [\W]}/{@code [\S]}), and ECMA-262 escapes
 * ({@code \/}, {@code \f}, {@code \v}, {@code \0}, {@code [\b]}) across {@link Ecma262RegexCompiler},
 * {@link JsonSchemaConstraint}, {@link NativeToolCallConstraint}, and {@link ToolSchemaValidator}.
 */
public class JsonSchemaConstraintTest {

    @Test
    @DisplayName("Unanchored, partial-anchor, and per-branch-anchor patterns in JsonSchemaConstraint (Basalt #5643)")
    void testUnanchoredPartialAndPerBranchPatterns() throws IOException {
        // 1. Unanchored [0-9]+ : prefix "abc" can still gain a digit, but closing "abc" MUST fail; "abc7" passes.
        String unanchoredSchema = "{\"type\":\"object\",\"properties\":{\"id\":{\"type\":\"string\",\"pattern\":\"[0-9]+\"}},\"required\":[\"id\"],\"additionalProperties\":false}";
        JsonSchemaConstraint c1 = JsonSchemaConstraint.fromJson(unanchoredSchema);
        assertTrue(c1.canExtend("", "{\"id\":\"abc"), "Unanchored [0-9]+ must allow non-digit prefix while string open");
        assertFalse(c1.canExtend("", "{\"id\":\"abc\""), "Unanchored [0-9]+ must reject closing string without a digit");
        assertTrue(c1.canExtend("", "{\"id\":\"abc7\"}"));
        assertTrue(c1.isAccepting("{\"id\":\"abc7\"}"));

        // 2. Partial start anchor ^ses : "s", "se", "ses_42" allowed; "x" rejected immediately.
        String startAnchorSchema = "{\"type\":\"object\",\"properties\":{\"tok\":{\"type\":\"string\",\"pattern\":\"^ses\"}},\"required\":[\"tok\"],\"additionalProperties\":false}";
        JsonSchemaConstraint c2 = JsonSchemaConstraint.fromJson(startAnchorSchema);
        assertTrue(c2.canExtend("", "{\"tok\":\"s"));
        assertTrue(c2.canExtend("", "{\"tok\":\"se"));
        assertFalse(c2.canExtend("", "{\"tok\":\"se\""), "^ses must reject closing before 'ses'");
        assertFalse(c2.canExtend("", "{\"tok\":\"x"), "^ses must prune mismatched first character immediately");
        assertTrue(c2.isAccepting("{\"tok\":\"ses_42\"}"));

        // 3. Partial end anchor bar$ : "xxba" open allowed, "xxbar" closed valid, "xxbarz" closed invalid.
        String endAnchorSchema = "{\"type\":\"object\",\"properties\":{\"suf\":{\"type\":\"string\",\"pattern\":\"bar$\"}},\"required\":[\"suf\"],\"additionalProperties\":false}";
        JsonSchemaConstraint c3 = JsonSchemaConstraint.fromJson(endAnchorSchema);
        assertTrue(c3.canExtend("", "{\"suf\":\"xxba"));
        assertFalse(c3.canExtend("", "{\"suf\":\"xxba\""));
        assertTrue(c3.isAccepting("{\"suf\":\"xxbar\"}"));
        assertTrue(c3.canExtend("", "{\"suf\":\"xxbarz"), "bar$ could still end with bar later");
        assertFalse(c3.canExtend("", "{\"suf\":\"xxbarz\""), "bar$ must reject closing on xxbarz");

        // 4. Per-branch anchors ^foo|bar$ vs ^foo|^bar
        String mixedBranchSchema = "{\"type\":\"object\",\"properties\":{\"v\":{\"type\":\"string\",\"pattern\":\"^foo|bar$\"}},\"required\":[\"v\"],\"additionalProperties\":false}";
        JsonSchemaConstraint c4 = JsonSchemaConstraint.fromJson(mixedBranchSchema);
        assertTrue(c4.canExtend("", "{\"v\":\"x"), "bar$ branch keeps arbitrary open prefixes alive");
        assertFalse(c4.canExtend("", "{\"v\":\"x\""));
        assertTrue(c4.isAccepting("{\"v\":\"foo_extra\"}"));
        assertTrue(c4.isAccepting("{\"v\":\"prefix_bar\"}"));

        String bothStartSchema = "{\"type\":\"object\",\"properties\":{\"v\":{\"type\":\"string\",\"pattern\":\"^foo|^bar\"}},\"required\":[\"v\"],\"additionalProperties\":false}";
        JsonSchemaConstraint c5 = JsonSchemaConstraint.fromJson(bothStartSchema);
        assertFalse(c5.canExtend("", "{\"v\":\"x"), "^foo|^bar must prune 'x' immediately");
        assertTrue(c5.isAccepting("{\"v\":\"bar99\"}"));

        // 5. True ECMA-262 end-of-string ($ -> \z) must reject trailing newline!
        String exactSchema = "{\"type\":\"object\",\"properties\":{\"v\":{\"type\":\"string\",\"pattern\":\"^foo$\"}},\"required\":[\"v\"],\"additionalProperties\":false}";
        JsonSchemaConstraint c6 = JsonSchemaConstraint.fromJson(exactSchema);
        assertTrue(c6.isAccepting("{\"v\":\"foo\"}"));
        assertFalse(c6.canExtend("", "{\"v\":\"foo\\n\"}"), "ECMA-262 $ must not match before trailing newline");
    }

    @Test
    @DisplayName("ECMA-262 escapes (\\/, \\f, \\v, \\0, [\\b]) and negated class shorthands ([\\D]/[\\W]/[\\S])")
    void testEcma262EscapesAndNegatedShorthands() {
        // \/ forward slash escape
        assertTrue(Ecma262RegexCompiler.matchesComplete("^a\\/b$", "a/b"));
        assertFalse(Ecma262RegexCompiler.matchesComplete("^a\\/b$", "a\\b"));

        // \f form feed U+000C
        assertTrue(Ecma262RegexCompiler.matchesComplete("^\\f$", "\f"));
        assertFalse(Ecma262RegexCompiler.matchesComplete("^\\f$", "f"));

        // \v vertical tab U+000B ONLY (NOT Java \v vertical whitespace matching \r or \n!)
        assertTrue(Ecma262RegexCompiler.matchesComplete("^\\v$", "\u000B"));
        assertFalse(Ecma262RegexCompiler.matchesComplete("^\\v$", "\n"));
        assertFalse(Ecma262RegexCompiler.matchesComplete("^\\v$", "\r"));

        // \0 NUL U+0000 (Java Pattern.compile throws on bare \0!)
        assertTrue(Ecma262RegexCompiler.matchesComplete("^\\0$", "\u0000"));
        assertFalse(Ecma262RegexCompiler.matchesComplete("^\\0$", "0"));

        // [\b] backspace U+0008 inside character class
        assertTrue(Ecma262RegexCompiler.matchesComplete("^[\\b]$", "\b"));
        assertFalse(Ecma262RegexCompiler.matchesComplete("^[\\b]$", "b"));

        // Negated shorthands inside character classes: [\D], [\W], [\S], [^\D]
        assertTrue(Ecma262RegexCompiler.matchesComplete("^[\\D]+$", "abc!"));
        assertFalse(Ecma262RegexCompiler.matchesComplete("^[\\D]+$", "ab3c"));
        assertTrue(Ecma262RegexCompiler.matchesComplete("^[\\W]+$", "!@# "));
        assertFalse(Ecma262RegexCompiler.matchesComplete("^[\\W]+$", "!a@"));
        assertTrue(Ecma262RegexCompiler.matchesComplete("^[\\S]+$", "abc123!"));
        assertFalse(Ecma262RegexCompiler.matchesComplete("^[\\S]+$", "abc 123"));
        assertTrue(Ecma262RegexCompiler.matchesComplete("^[^\\D]+$", "12345"));
        assertFalse(Ecma262RegexCompiler.matchesComplete("^[^\\D]+$", "12a45"));

        // Literal '[' inside character class and empty classes [] / [^]
        assertTrue(Ecma262RegexCompiler.matchesComplete("^[a[b]$", "["));
        assertFalse(Ecma262RegexCompiler.matchesComplete("^[]$", "a"));
        assertTrue(Ecma262RegexCompiler.matchesComplete("^[^]$", "\n"));

        // Verify ToolSchemaValidator + NativeToolCallConstraint share exact ECMA-262 semantics
        Map<String, Object> strSchema = new LinkedHashMap<>();
        strSchema.put("type", "string");
        strSchema.put("pattern", "^a\\/b\\v\\0[\\b][\\D]+$");

        String validVal = "a/b\u000B\u0000\bxyz";
        String badVal = "a/b\n\u0000\bxyz";
        assertTrue(ToolSchemaValidator.isValidValue(validVal, strSchema));
        assertFalse(ToolSchemaValidator.isValidValue(badVal, strSchema));

        assertTrue(NativeToolCallConstraint.validValuePrefix("\"a/b\\u000b\\u0000\\bxy", strSchema));
        assertTrue(NativeToolCallConstraint.validCompleteValue("\"a/b\\u000b\\u0000\\bxyz\"", strSchema));
        assertFalse(NativeToolCallConstraint.validCompleteValue("\"a/b\\n\\u0000\\bxyz\"", strSchema));
        assertFalse(NativeToolCallConstraint.validValuePrefix("\"a/b\\u000b\\u0000\\bx9", strSchema));
    }

    @Test
    @DisplayName("JsonSchemaConstraint minLength/maxLength enforcement including escape guard")
    void testMinMaxLengthAndEscapesInJsonSchemaConstraint() throws IOException {
        String schema = "{\"type\":\"object\",\"properties\":{\"code\":{\"type\":\"string\",\"minLength\":2,\"maxLength\":4,\"pattern\":\"^[A-Z0-9]+$\"}},\"required\":[\"code\"],\"additionalProperties\":false}";
        JsonSchemaConstraint c = JsonSchemaConstraint.fromJson(schema);
        assertFalse(c.canExtend("", "{\"code\":\"A\""), "Length 1 < minLength 2 must fail on close");
        assertTrue(c.isAccepting("{\"code\":\"AB\"}"));
        assertTrue(c.isAccepting("{\"code\":\"AB12\"}"));
        assertFalse(c.canExtend("", "{\"code\":\"AB123"), "Length 5 > maxLength 4 must prune immediately");
        assertFalse(c.canExtend("", "{\"code\":\"AB12\\"), "Trailing backslash at maxLength 4 must be pruned");
        assertFalse(c.canExtend("", "{\"code\":\"ab"), "Lowercase violates ^[A-Z0-9]+$ immediately");
    }
}
