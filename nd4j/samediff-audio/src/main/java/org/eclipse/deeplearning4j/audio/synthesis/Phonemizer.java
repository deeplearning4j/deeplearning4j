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
                if (ipa != null && !ipa.isBlank()) {
                    appendSegment(out, ipa.trim());
                }
                cursor = m.end();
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
     * Phonemize text via the system {@code espeak-ng} executable on {@code PATH}.
     */
    static Phonemizer espeakNg() {
        return espeakNg("espeak-ng");
    }

    /**
     * Phonemize text via an explicit {@code espeak-ng} executable path.
     */
    static Phonemizer espeakNg(String executable) {
        String bin = Objects.requireNonNull(executable, "executable");
        return (text, language) -> {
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
        };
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
