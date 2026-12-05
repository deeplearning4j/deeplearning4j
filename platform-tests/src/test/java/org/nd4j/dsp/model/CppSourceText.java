/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.dsp.model;

/** Helpers for the C++/CUDA source pins: the tree has many comments and string literals that name the calls a pin looks for. */
final class CppSourceText {
    private CppSourceText() {
    }

    /** Blanks comments, string literals and char literals (newlines are kept, so line numbers stay valid). Raw string literals are not handled. */
    static String stripCommentsAndLiterals(String source) {
        StringBuilder out = new StringBuilder(source.length());
        int i = 0;
        int n = source.length();
        while (i < n) {
            char c = source.charAt(i);
            char next = i + 1 < n ? source.charAt(i + 1) : '\0';
            if (c == '/' && next == '/') {
                while (i < n && source.charAt(i) != '\n') i++;
            } else if (c == '/' && next == '*') {
                i += 2;
                while (i < n && !(source.charAt(i) == '*' && i + 1 < n && source.charAt(i + 1) == '/')) {
                    if (source.charAt(i) == '\n') out.append('\n');
                    i++;
                }
                i += 2;
            } else if (c == '"' || c == '\'') {
                char quote = c;
                out.append(quote);
                i++;
                while (i < n && source.charAt(i) != quote) {
                    if (source.charAt(i) == '\\') i++;
                    if (i < n && source.charAt(i) == '\n') out.append('\n');
                    i++;
                }
                out.append(quote);
                i++;
            } else {
                out.append(c);
                i++;
            }
        }
        return out.toString();
    }

    /** The text of the first function body that follows {@code signature} in already-stripped code, braces included. */
    static String functionBody(String strippedCode, String signature) {
        int start = strippedCode.indexOf(signature);
        if (start < 0) throw new IllegalStateException(signature + " not found");
        int open = strippedCode.indexOf('{', start);
        int depth = 0;
        for (int i = open; i < strippedCode.length(); i++) {
            char c = strippedCode.charAt(i);
            if (c == '{') depth++;
            if (c == '}' && --depth == 0) return strippedCode.substring(open, i + 1);
        }
        throw new IllegalStateException("unbalanced braces after " + signature);
    }
}
