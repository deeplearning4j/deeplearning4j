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

package org.eclipse.deeplearning4j.audio.kokoro;

import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.TimeUnit;

/**
 * Grapheme-to-phoneme (G2P) frontend for Kokoro TTS.
 *
 * <p>Kokoro's ONNX models consume IPA phoneme token IDs rather than raw orthography.
 * Callers can supply pre-phonemized IPA via {@link #passthrough()}, invoke a local
 * {@code espeak-ng} installation via {@link #espeakNg()}, or plug in a custom G2P backend.</p>
 */
@FunctionalInterface
public interface KokoroPhonemizer {

    String phonemize(String text, String language) throws IOException;

    /**
     * Treat the input string as already-phonemized IPA text.
     */
    static KokoroPhonemizer passthrough() {
        return (text, language) -> text == null ? "" : text;
    }

    /**
     * Phonemize text via the system {@code espeak-ng} executable on {@code PATH}.
     */
    static KokoroPhonemizer espeakNg() {
        return espeakNg("espeak-ng");
    }

    /**
     * Phonemize text via an explicit {@code espeak-ng} executable path.
     */
    static KokoroPhonemizer espeakNg(String executable) {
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
