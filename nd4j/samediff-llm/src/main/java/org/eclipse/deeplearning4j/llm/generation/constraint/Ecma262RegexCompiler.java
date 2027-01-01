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

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.regex.PatternSyntaxException;

/**
 * ECMA-262 regular expression translator and incremental prefix matcher for JSON Schema {@code pattern}
 * constraints (Basalt PR #5643).
 *
 * <p>JSON Schema specifies ECMA-262 unanchored regex semantics (without {@code /m}):
 * <ul>
 *   <li>Unanchored patterns ({@code [0-9]+}) match any substring; partial anchors ({@code ^ses}, {@code bar$})
 *       and per-branch anchors ({@code ^foo|bar$}) anchor only the branches that declare them.</li>
 *   <li>{@code ^} and {@code $} outside character classes map to true string boundaries {@code \A} and {@code \z}
 *       (preventing Java's {@code $} from erroneously matching before a trailing {@code \n}).</li>
 *   <li>ECMA-262 escapes {@code \/}, {@code \f}, {@code \v} ({@code U+000B}), {@code \0} ({@code U+0000}),
 *       and {@code [\b]} ({@code U+0008} inside character classes) are translated cleanly.</li>
 *   <li>Negated shorthands inside character classes ({@code [\D]}, {@code [\W]}, {@code [\S]}), literal
 *       {@code [} inside character classes, empty classes {@code []}/{@code [^]}, and Unicode code-point
 *       braced escapes are handled without failing or falling back to unconstrained strings.</li>
 * </ul>
 */
public final class Ecma262RegexCompiler {

    private static final int MAX_CACHE_ENTRIES = 512;

    private static final Map<String, CompiledEcmaPattern> PATTERN_CACHE = Collections.synchronizedMap(
            new LinkedHashMap<String, CompiledEcmaPattern>(128, 0.75f, true) {
                @Override
                protected boolean removeEldestEntry(Map.Entry<String, CompiledEcmaPattern> eldest) {
                    return size() > MAX_CACHE_ENTRIES;
                }
            });

    /** Compiled ECMA-262 regex paired with top-level branches for exact per-branch start-anchor pruning. */
    private static final class CompiledEcmaPattern {
        final Pattern fullPattern;
        final List<BranchMatcher> branches;

        CompiledEcmaPattern(Pattern fullPattern, List<BranchMatcher> branches) {
            this.fullPattern = fullPattern;
            this.branches = branches;
        }
    }

    private static final class BranchMatcher {
        final Pattern pattern;
        final boolean startAnchored;

        BranchMatcher(Pattern pattern, boolean startAnchored) {
            this.pattern = pattern;
            this.startAnchored = startAnchored;
        }

        boolean matchesPrefix(String prefix) {
            Matcher matcher = pattern.matcher(prefix);
            if (startAnchored) {
                // Anchored strictly at index 0: never scan forward to pos 1..len (which would falsely set hitEnd()).
                return matcher.lookingAt() || matcher.hitEnd();
            }
            return matcher.find() || matcher.hitEnd();
        }
    }

    private Ecma262RegexCompiler() {
    }

    /**
     * Translate an ECMA-262 regular expression (JSON Schema {@code pattern}) into an equivalent
     * Java {@link Pattern} source string.
     */
    public static String translateToJavaRegex(String ecmaPattern) {
        if (ecmaPattern == null) {
            return "";
        }
        StringBuilder out = new StringBuilder(ecmaPattern.length() + 16);
        boolean inCharClass = false;
        int charClassContentStart = -1;
        int len = ecmaPattern.length();

        for (int i = 0; i < len; i++) {
            char c = ecmaPattern.charAt(i);
            if (c == '\\') {
                if (i + 1 >= len) {
                    out.append('\\');
                    break;
                }
                char next = ecmaPattern.charAt(++i);
                switch (next) {
                    case '/':
                        out.append('/');
                        break;
                    case 'v':
                        out.append("\\u000B");
                        break;
                    case 'f':
                        out.append("\\f");
                        break;
                    case 'b':
                        if (inCharClass) {
                            // ECMA-262 [\b] is literal backspace U+0008, not word boundary.
                            out.append("\\u0008");
                        } else {
                            out.append("\\b");
                        }
                        break;
                    case '0':
                        if (i + 1 >= len || !isAsciiDigit(ecmaPattern.charAt(i + 1))) {
                            // ECMA-262 \0 (not followed by decimal digit) is NUL U+0000.
                            out.append("\\u0000");
                        } else {
                            out.append("\\0");
                        }
                        break;
                    case 'd':
                        out.append(inCharClass ? "0-9" : "[0-9]");
                        break;
                    case 'w':
                        out.append(inCharClass ? "A-Za-z0-9_" : "[A-Za-z0-9_]");
                        break;
                    case 's':
                        out.append(inCharClass
                                ? " \\t\\n\\u000B\\f\\r\\u00A0\\uFEFF"
                                : "[ \\t\\n\\u000B\\f\\r\\u00A0\\uFEFF]");
                        break;
                    case 'D':
                        out.append(inCharClass ? "\\D" : "[^0-9]");
                        break;
                    case 'W':
                        out.append(inCharClass ? "\\W" : "[^A-Za-z0-9_]");
                        break;
                    case 'S':
                        out.append(inCharClass ? "\\S" : "[^ \\t\\n\\u000B\\f\\r\\u00A0\\uFEFF]");
                        break;
                    case 'u':
                        if (i + 1 < len && ecmaPattern.charAt(i + 1) == '{') {
                            int close = ecmaPattern.indexOf('}', i + 2);
                            if (close > i + 2) {
                                out.append("\\x{").append(ecmaPattern, i + 2, close).append('}');
                                i = close;
                                break;
                            }
                        }
                        out.append("\\u");
                        break;
                    default:
                        out.append('\\').append(next);
                        break;
                }
                continue;
            }

            if (inCharClass) {
                if (c == ']') {
                    if (out.length() == charClassContentStart) {
                        // ECMA-262 empty class [] matches nothing; [^] matches any char including newline.
                        if (out.length() >= 2 && out.charAt(out.length() - 1) == '^'
                                && out.charAt(out.length() - 2) == '[') {
                            out.setLength(out.length() - 2);
                            out.append("[\\s\\S]");
                        } else if (out.length() >= 1 && out.charAt(out.length() - 1) == '[') {
                            out.setLength(out.length() - 1);
                            out.append("[^\\s\\S]");
                        } else {
                            out.append(']');
                        }
                    } else {
                        out.append(']');
                    }
                    inCharClass = false;
                    charClassContentStart = -1;
                } else if (c == '[') {
                    // ECMA-262 treats unescaped '[' inside [...] as literal '[' (not Java nested class).
                    out.append("\\[");
                } else if (c == '&' && i + 1 < len && ecmaPattern.charAt(i + 1) == '&') {
                    // ECMA-262 treats '&&' inside [...] as two literal '&' (not Java class intersection).
                    out.append("\\&\\&");
                    i++;
                } else {
                    out.append(c);
                }
            } else {
                if (c == '[') {
                    inCharClass = true;
                    out.append('[');
                    if (i + 1 < len && ecmaPattern.charAt(i + 1) == '^') {
                        out.append('^');
                        i++;
                    }
                    charClassContentStart = out.length();
                } else if (c == '^') {
                    out.append("\\A");
                } else if (c == '$') {
                    out.append("\\z");
                } else {
                    out.append(c);
                }
            }
        }
        return out.toString();
    }

    private static CompiledEcmaPattern compileInternal(String ecmaPattern) {
        CompiledEcmaPattern cached = PATTERN_CACHE.get(ecmaPattern);
        if (cached != null) {
            return cached;
        }
        String translatedFull = translateToJavaRegex(ecmaPattern);
        Pattern full = Pattern.compile(translatedFull);
        List<String> rawBranches = splitTopLevelBranches(ecmaPattern);
        List<BranchMatcher> branchMatchers = new ArrayList<>(rawBranches.size());
        for (String rawBranch : rawBranches) {
            String translatedBranch = translateToJavaRegex(rawBranch);
            boolean startAnchored = translatedBranch.startsWith("\\A");
            branchMatchers.add(new BranchMatcher(Pattern.compile(translatedBranch), startAnchored));
        }
        CompiledEcmaPattern compiled = new CompiledEcmaPattern(full, Collections.unmodifiableList(branchMatchers));
        PATTERN_CACHE.put(ecmaPattern, compiled);
        return compiled;
    }

    /**
     * Split an ECMA-262 regex into top-level {@code |} alternation branches (respecting escapes,
     * character classes {@code [...]}, and parenthesized groups {@code (...)}).
     */
    private static List<String> splitTopLevelBranches(String ecmaPattern) {
        List<String> branches = new ArrayList<>(2);
        boolean inCharClass = false;
        int parenDepth = 0;
        int branchStart = 0;
        int len = ecmaPattern.length();
        for (int i = 0; i < len; i++) {
            char c = ecmaPattern.charAt(i);
            if (c == '\\') {
                i++; // skip escaped character
                continue;
            }
            if (inCharClass) {
                if (c == ']') {
                    inCharClass = false;
                }
            } else {
                if (c == '[') {
                    inCharClass = true;
                } else if (c == '(') {
                    parenDepth++;
                } else if (c == ')' && parenDepth > 0) {
                    parenDepth--;
                } else if (c == '|' && parenDepth == 0) {
                    branches.add(ecmaPattern.substring(branchStart, i));
                    branchStart = i + 1;
                }
            }
        }
        branches.add(ecmaPattern.substring(branchStart));
        return branches;
    }

    /**
     * Compile and cache an ECMA-262 JSON Schema {@code pattern}.
     *
     * @throws PatternSyntaxException if the pattern is syntactically invalid
     */
    public static Pattern compile(String ecmaPattern) {
        if (ecmaPattern == null) {
            return null;
        }
        return compileInternal(ecmaPattern).fullPattern;
    }

    /**
     * Returns {@code true} if the complete string {@code text} satisfies the JSON Schema {@code pattern}
     * (unanchored by default; explicit {@code ^}/{@code $} anchors enforced per branch).
     */
    public static boolean matchesComplete(Pattern compiled, String text) {
        if (compiled == null) {
            return true;
        }
        return compiled.matcher(text).find();
    }

    /**
     * Convenience overload that compiles/caches {@code ecmaPattern} and checks complete-string matching.
     * Returns {@code false} if {@code ecmaPattern} is syntactically invalid (fail-closed).
     */
    public static boolean matchesComplete(String ecmaPattern, String text) {
        if (ecmaPattern == null || ecmaPattern.isEmpty()) {
            return true;
        }
        try {
            return matchesComplete(compileInternal(ecmaPattern).fullPattern, text);
        } catch (PatternSyntaxException invalid) {
            return false;
        }
    }

    /**
     * Returns {@code true} if {@code prefix} already matches {@code compiled} OR could still match
     * after appending zero or more characters (via {@link Matcher#hitEnd()}).
     */
    public static boolean matchesPrefix(Pattern compiled, String prefix) {
        if (compiled == null) {
            return true;
        }
        Matcher matcher = compiled.matcher(prefix);
        if (compiled.pattern().startsWith("\\A") && !compiled.pattern().contains("|")) {
            return matcher.lookingAt() || matcher.hitEnd();
        }
        return matcher.find() || matcher.hitEnd();
    }

    /**
     * Convenience overload that compiles/caches {@code ecmaPattern} and checks per-branch incremental
     * prefix matching (using anchored {@link Matcher#lookingAt()} for {@code ^}-anchored branches so
     * {@code ^foo|^bar} prunes mismatched characters at index 0 immediately).
     * Returns {@code false} if {@code ecmaPattern} is syntactically invalid (fail-closed).
     */
    public static boolean matchesPrefix(String ecmaPattern, String prefix) {
        if (ecmaPattern == null || ecmaPattern.isEmpty()) {
            return true;
        }
        try {
            CompiledEcmaPattern compiled = compileInternal(ecmaPattern);
            for (BranchMatcher branch : compiled.branches) {
                if (branch.matchesPrefix(prefix)) {
                    return true;
                }
            }
            return false;
        } catch (PatternSyntaxException invalid) {
            return false;
        }
    }

    private static boolean isAsciiDigit(char c) {
        return c >= '0' && c <= '9';
    }
}
