/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * SPDX-License-Identifier: Apache-2.0
 *  ******************************************************************************
 */

package org.eclipse.deeplearning4j.audio.synthesis;

import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.TimeUnit;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Shared grapheme-to-phoneme (G2P) frontend contract for TTS models such as
 * Kokoro-82M and Piper VITS.
 *
 * <p>Callers may supply pre-phonemized IPA via {@link #passthrough()}, invoke a local
 * {@code espeak-ng} installation via {@link #espeakNg()}, wrap any backend with inline
 * pronunciation overrides via {@link #withIpaOverrides(Phonemizer)}, or plug in a custom G2P.</p>
 */
@FunctionalInterface
public interface Phonemizer {

    String phonemize(String text, String language) throws IOException;

    /**
     * Treat the input string as already-phonemized text.
     */
    static Phonemizer passthrough() {
        return (text, language) -> text == null ? "" : text;
    }

    /**
     * Wrap a base phonemizer to preserve inline IPA overrides verbatim while phonemizing
     * surrounding prose through {@code base}. Supports both {@code [[IPA]]} and
     * {@code [word](/IPA/)} override spans (e.g. for CJK/Korean glossary proper nouns).
     */
    static Phonemizer withIpaOverrides(Phonemizer base) {
        Objects.requireNonNull(base, "base");
        Pattern overridePattern = Pattern.compile("\\[\\[([^\\]]+)\\]\\]|\\[[^\\]]*\\]\\(/([^/]+)/\\)");
        return (text, language) -> {
            if (text == null || text.isBlank()) {
                return "";
            }
            Matcher m = overridePattern.matcher(text);
            if (!m.find()) {
                return base.phonemize(text, language);
            }
            StringBuilder out = new StringBuilder();
            int cursor = 0;
            do {
                if (m.start() > cursor) {
                    String plain = text.substring(cursor, m.start()).trim();
                    if (!plain.isEmpty()) {
                        String ph = base.phonemize(plain, language).trim();
                        appendSegment(out, ph);
                    }
                }
                String ipa = m.group(1) != null ? m.group(1) : m.group(2);
                int nextCursor = m.end();
                if (ipa != null && !ipa.isBlank()) {
                    String trimmedIpa = ipa.trim();
                    if (isEnglishLanguage(language) && hasPossessiveSuffix(text, nextCursor)) {
                        trimmedIpa = trimmedIpa + englishPossessiveIpaSuffix(trimmedIpa);
                        nextCursor += 2;
                    }
                    appendSegment(out, trimmedIpa);
                }
                cursor = nextCursor;
            } while (m.find());
            if (cursor < text.length()) {
                String tail = text.substring(cursor).trim();
                if (!tail.isEmpty()) {
                    String ph = base.phonemize(tail, language).trim();
                    appendSegment(out, ph);
                }
            }
            return out.toString();
        };
    }

    /**
     * Wrap a base phonemizer with both dictionary-based {@link PronunciationReplacer} rules
     * and inline {@code [[IPA]]} / {@code [word](/IPA/)} override handling.
     */
    static Phonemizer withPronunciationReplacements(Phonemizer base, PronunciationReplacer replacer) {
        Objects.requireNonNull(base, "base");
        if (replacer == null || replacer.isEmpty()) {
            return withIpaOverrides(base);
        }
        Phonemizer ipaAware = withIpaOverrides(base);
        return (text, language) -> ipaAware.phonemize(replacer.apply(text), language);
    }

    private static void appendSegment(StringBuilder out, String segment) {
        if (segment == null || segment.isEmpty()) {
            return;
        }
        if (out.length() > 0 && !startsWithClosingPunctuation(segment)) {
            out.append(' ');
        }
        out.append(segment);
    }

    private static boolean startsWithClosingPunctuation(String segment) {
        char first = segment.charAt(0);
        return first == ',' || first == '.' || first == '!' || first == '?'
                || first == ';' || first == ':' || first == ')' || first == ']'
                || first == '…' || first == '—';
    }

    /**
     * Wrap a clause-level phonemizer (such as {@code espeak-ng --ipa}) that strips punctuation
     * from its output so that clause and sentence punctuation ({@code , . ; : ! ?}, with
     * em-dash {@code —} and spaced en-dash {@code –} normalized to {@code ,} and ellipsis
     * {@code …} normalized to {@code ...}) is preserved in the returned IPA string.
     *
     * <p>Matches upstream {@code piper-phonemize} clause splitting so Piper VITS and Kokoro
     * retain natural pauses, sentence-final cadence, question rises, exclamation emphasis,
     * and sentence/clause chunking boundaries while leaving numeric punctuation ({@code 3.14},
     * {@code 1,000}, {@code 3:30}) and abbreviations ({@code U.S.A.}) intact.</p>
     */
    static Phonemizer preservingPunctuation(Phonemizer clausePhonemizer) {
        Objects.requireNonNull(clausePhonemizer, "clausePhonemizer");
        return (text, language) -> {
            if (text == null || text.isBlank()) {
                return "";
            }
            StringBuilder out = new StringBuilder(text.length() + 16);
            int clauseStart = 0;
            int len = text.length();
            for (int i = 0; i < len; i++) {
                String punct = normalizedPunctuationAt(text, i);
                if (punct != null) {
                    appendPhonemizedClause(out, text.substring(clauseStart, i), language, clausePhonemizer);
                    appendPreservedPunctuation(out, punct);
                    clauseStart = i + 1;
                }
            }
            if (clauseStart < len) {
                appendPhonemizedClause(out, text.substring(clauseStart), language, clausePhonemizer);
            }
            return out.toString().trim();
        };
    }

    /**
     * Phonemize text via the system {@code espeak-ng} executable on {@code PATH},
     * preserving sentence and clause punctuation for TTS prosody.
     */
    static Phonemizer espeakNg() {
        return espeakNg("espeak-ng");
    }

    /**
     * Phonemize text via an explicit {@code espeak-ng} executable path,
     * preserving sentence and clause punctuation for TTS prosody.
     */
    static Phonemizer espeakNg(String executable) {
        String bin = Objects.requireNonNull(executable, "executable");
        return preservingPunctuation((clause, language) -> invokeEspeakNg(bin, clause, language));
    }

    private static String invokeEspeakNg(String bin, String text, String language) throws IOException {
        if (text == null || text.isBlank()) {
            return "";
        }
        String voiceLang = mapEspeakVoice(language);
        ProcessBuilder pb = new ProcessBuilder(bin, "--ipa", "-q", "-v", voiceLang, "--stdin");
        pb.redirectErrorStream(false);
        Process proc = pb.start();
        try (OutputStream stdin = proc.getOutputStream()) {
            stdin.write(text.getBytes(StandardCharsets.UTF_8));
            stdin.write('\n');
            stdin.flush();
        }
        byte[] stdoutBytes = proc.getInputStream().readAllBytes();
        byte[] stderrBytes = proc.getErrorStream().readAllBytes();
        try {
            if (!proc.waitFor(30, TimeUnit.SECONDS)) {
                proc.destroyForcibly();
                throw new IOException("espeak-ng timed out while phonemizing input");
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            proc.destroyForcibly();
            throw new IOException("Interrupted while waiting for espeak-ng", e);
        }
        if (proc.exitValue() != 0) {
            String err = new String(stderrBytes, StandardCharsets.UTF_8).trim();
            throw new IOException("espeak-ng exited with code " + proc.exitValue() + ": " + err);
        }
        String raw = new String(stdoutBytes, StandardCharsets.UTF_8);
        // Strip zero-width joiners/tie-bars and collapse multi-line output into single spaces
        return raw.replace("\u200d", "")
                .replace("\u0361", "")
                .replaceAll("\\s+", " ")
                .trim();
    }

    private static void appendPhonemizedClause(StringBuilder out,
                                               String rawClause,
                                               String language,
                                               Phonemizer clausePhonemizer) throws IOException {
        String trimmed = rawClause.trim();
        if (trimmed.isEmpty() || isSilentWrapperOnly(trimmed)) {
            return;
        }
        String ph = clausePhonemizer.phonemize(trimmed, language);
        if (ph == null) {
            return;
        }
        String cleaned = ph.replaceAll("\\s+", " ").trim();
        if (cleaned.isEmpty()) {
            return;
        }
        if (out.length() > 0 && !startsWithClosingPunctuation(cleaned)) {
            out.append(' ');
        }
        out.append(cleaned);
    }

    private static void appendPreservedPunctuation(StringBuilder out, String punct) {
        if (punct == null || punct.isEmpty()) {
            return;
        }
        if (",".equals(punct) && out.length() > 0 && out.charAt(out.length() - 1) == ',') {
            return;
        }
        out.append(punct);
    }

    private static String normalizedPunctuationAt(String text, int index) {
        char ch = text.charAt(index);
        switch (ch) {
            case ',':
                return isBetweenDigits(text, index) ? null : ",";
            case '.':
                return (isBetweenAlphanumerics(text, index) || isAbbreviationDotBeforePunctuation(text, index))
                        ? null : ".";
            case ':':
                return isBetweenDigits(text, index) ? null : ":";
            case ';':
                return ";";
            case '!':
                return "!";
            case '?':
                return "?";
            case '\u2014': // em-dash —
                return ",";
            case '\u2013': // en-dash – (only when spaced as clause separator, not numeric ranges like 10–20)
                return isAdjacentToWhitespace(text, index) ? "," : null;
            case '\u2026': // ellipsis …
                return "...";
            default:
                return null;
        }
    }

    private static boolean isBetweenDigits(String text, int index) {
        return index > 0 && index + 1 < text.length()
                && Character.isDigit(text.charAt(index - 1))
                && Character.isDigit(text.charAt(index + 1));
    }

    private static boolean isBetweenAlphanumerics(String text, int index) {
        return index > 0 && index + 1 < text.length()
                && Character.isLetterOrDigit(text.charAt(index - 1))
                && Character.isLetterOrDigit(text.charAt(index + 1));
    }

    private static boolean isAbbreviationDotBeforePunctuation(String text, int index) {
        if (index <= 0 || index + 1 >= text.length()) {
            return false;
        }
        if (!Character.isLetterOrDigit(text.charAt(index - 1))) {
            return false;
        }
        char next = text.charAt(index + 1);
        return next == ',' || next == ';' || next == ':' || next == '!' || next == '?';
    }

    private static boolean isAdjacentToWhitespace(String text, int index) {
        boolean prevWs = index == 0 || Character.isWhitespace(text.charAt(index - 1));
        boolean nextWs = index + 1 >= text.length() || Character.isWhitespace(text.charAt(index + 1));
        return prevWs || nextWs;
    }

    private static boolean isSilentWrapperOnly(String trimmed) {
        for (int i = 0; i < trimmed.length(); i++) {
            char c = trimmed.charAt(i);
            if (Character.isWhitespace(c)) {
                continue;
            }
            if (c != '"' && c != '\'' && c != '\u201c' && c != '\u201d'
                    && c != '\u2018' && c != '\u2019'
                    && c != '(' && c != ')' && c != '[' && c != ']'
                    && c != '{' && c != '}') {
                return false;
            }
        }
        return true;
    }

    private static boolean isEnglishLanguage(String language) {
        return mapEspeakVoice(language).startsWith("en");
    }

    private static boolean hasPossessiveSuffix(String text, int index) {
        if (index + 2 > text.length()) {
            return false;
        }
        char apo = text.charAt(index);
        if (apo != '\'' && apo != '\u2019') {
            return false;
        }
        char s = text.charAt(index + 1);
        if (s != 's' && s != 'S') {
            return false;
        }
        if (index + 2 == text.length()) {
            return true;
        }
        return !Character.isLetterOrDigit(text.codePointAt(index + 2));
    }

    private static String englishPossessiveIpaSuffix(String ipa) {
        int lastBase = lastSubstantivePhoneme(ipa);
        if (lastBase < 0) {
            return "z";
        }
        switch (lastBase) {
            // Sibilants -> /ɪz/
            case 's':
            case 'z':
            case '\u0283': // ʃ
            case '\u0292': // ʒ
            case '\u0255': // ɕ
            case '\u0291': // ʑ
            case '\u0282': // ʂ
            case '\u0290': // ʐ
            case '\u02a6': // ʦ
            case '\u02a3': // ʣ
            case '\u02a7': // ʧ
            case '\u02a4': // ʤ
            case '\u02a8': // ʨ
            case '\u02a5': // ʥ
                return "\u026az";
            // Voiceless non-sibilant obstruents -> /s/
            case 'p':
            case 't':
            case 'k':
            case 'f':
            case '\u03b8': // θ
            case 'c':
            case 'q':
            case 'x':
            case '\u00e7': // ç
            case '\u0278': // ɸ
            case '\u0288': // ʈ
            case '\u03c7': // χ
            case '\u0127': // ħ
                return "s";
            // Vowels, voiced obstruents, nasals, liquids -> /z/
            default:
                return "z";
        }
    }

    private static int lastSubstantivePhoneme(String ipa) {
        int i = ipa.length();
        while (i > 0) {
            int cp = ipa.codePointBefore(i);
            i -= Character.charCount(cp);
            if (Character.isWhitespace(cp)
                    || Character.getType(cp) == Character.NON_SPACING_MARK
                    || cp == '\u02d0' // ː
                    || cp == '\u02d1' // ˑ
                    || cp == '.'
                    || cp == '\u02c8' // ˈ
                    || cp == '\u02cc' // ˌ
                    || cp == '\u02b0' // ʰ
                    || cp == '\u02b7' // ʷ
                    || cp == '\u02b2' // ʲ
                    || cp == '\u02e0' // ˠ
                    || cp == '\u02e4' // ˤ
                    || cp == '\u02bc' // ʼ
                    || cp == '\u200d' // ZWJ
                    || cp == '\u0361' // tie bar
                    || cp == '\u035c') {
                continue;
            }
            return cp;
        }
        return -1;
    }

    private static String mapEspeakVoice(String language) {
        if (language == null || language.isBlank()) {
            return "en-us";
        }
        String key = language.trim().toLowerCase(Locale.ROOT).replace('_', '-');
        Map<String, String> aliases = Map.ofEntries(
                Map.entry("en", "en-us"),
                Map.entry("a", "en-us"),
                Map.entry("en-us", "en-us"),
                Map.entry("b", "en-gb"),
                Map.entry("en-gb", "en-gb"),
                Map.entry("e", "es"),
                Map.entry("es", "es"),
                Map.entry("f", "fr-fr"),
                Map.entry("fr", "fr-fr"),
                Map.entry("h", "hi"),
                Map.entry("hi", "hi"),
                Map.entry("i", "it"),
                Map.entry("it", "it"),
                Map.entry("j", "ja"),
                Map.entry("ja", "ja"),
                Map.entry("p", "pt-br"),
                Map.entry("pt", "pt-br"),
                Map.entry("z", "cmn"),
                Map.entry("zh", "cmn")
        );
        return aliases.getOrDefault(key, key);
    }
}
