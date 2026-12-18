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

import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Deterministic, thread-safe pronunciation replacement engine for TTS pipelines (Piper VITS &amp; Kokoro-82M).
 *
 * <p>Supports both:</p>
 * <ul>
 *   <li><strong>Spoken-form text replacements</strong> (e.g., {@code "SQL" -> "sequel"},
 *       {@code "DL4J" -> "deep learning for java"}) phonemized normally by the G2P backend.</li>
 *   <li><strong>Explicit Piper IPA phoneme overrides</strong> (e.g., {@code "Kompile" -> "[[kəmˈpaɪl]]"}
 *       or {@code "Kompile" -> "/kəmˈpaɪl/"}), normalized to Piper's {@code [[IPA]]} syntax so
 *       {@link Phonemizer#withIpaOverrides(Phonemizer)} passes the exact IPA verbatim to
 *       {@code phoneme_id_map} while phonemizing surrounding prose normally.</li>
 * </ul>
 *
 * <p>Matching is longest-term-first, word-boundary-aware for alphanumeric terms (so replacing
 * {@code "API"} does not corrupt {@code "rapid"}), and skips inside existing {@code [[...]]}
 * or {@code [word](/.../)} IPA override spans.</p>
 */
public final class PronunciationReplacer {

    /**
     * Controls how replacement values are interpreted.
     */
    public enum ReplacementMode {
        /**
         * Values enclosed in {@code [[...]]} or {@code /.../} are emitted as Piper {@code [[IPA]]}
         * phoneme overrides; all other values are emitted as spoken-form text.
         */
        AUTO,
        /**
         * All replacement values are treated as raw IPA phonemes and wrapped in {@code [[...]]}.
         */
        IPA,
        /**
         * All replacement values are treated as spoken-form text replacements.
         */
        TEXT
    }

    private static final ObjectMapper MAPPER = new ObjectMapper();
    private static final Pattern EXISTING_IPA_SPAN =
            Pattern.compile("\\[\\[[^\\]]+\\]\\]|\\[[^\\]]*\\]\\(/[^/]+/\\)");
    private static final PronunciationReplacer EMPTY =
            new PronunciationReplacer(Collections.emptyMap(), false, ReplacementMode.AUTO);

    private final Map<String, String> rawReplacements;
    private final boolean caseSensitive;
    private final ReplacementMode mode;
    private final Pattern compiledPattern;
    private final Map<String, String> normalizedLookup;
    private final boolean hasIpa;

    private PronunciationReplacer(Map<String, String> replacements,
                                  boolean caseSensitive,
                                  ReplacementMode mode) {
        this.caseSensitive = caseSensitive;
        this.mode = mode != null ? mode : ReplacementMode.AUTO;

        Map<String, String> cleaned = new LinkedHashMap<>();
        if (replacements != null) {
            for (Map.Entry<String, String> entry : replacements.entrySet()) {
                if (entry.getKey() == null || entry.getValue() == null) {
                    continue;
                }
                String term = entry.getKey().trim();
                String replacement = entry.getValue().trim();
                if (!term.isEmpty() && !replacement.isEmpty()) {
                    cleaned.put(term, replacement);
                }
            }
        }
        this.rawReplacements = Collections.unmodifiableMap(cleaned);

        if (cleaned.isEmpty()) {
            this.compiledPattern = null;
            this.normalizedLookup = Collections.emptyMap();
            this.hasIpa = false;
            return;
        }

        List<String> terms = new ArrayList<>(cleaned.keySet());
        terms.sort(Comparator.comparingInt(String::length).reversed().thenComparing(Comparator.naturalOrder()));

        Map<String, String> lookup = new LinkedHashMap<>();
        StringBuilder regex = new StringBuilder();
        boolean anyIpa = false;
        for (String term : terms) {
            String rendered = renderReplacement(cleaned.get(term), this.mode);
            if (rendered.startsWith("[[") && rendered.endsWith("]]")) {
                anyIpa = true;
            }
            String lookupKey = caseSensitive ? term : term.toLowerCase(Locale.ROOT);
            lookup.put(lookupKey, rendered);

            if (regex.length() > 0) {
                regex.append('|');
            }
            boolean startsWord = isWordChar(term.codePointAt(0));
            boolean endsWord = isWordChar(term.codePointBefore(term.length()));
            if (startsWord) {
                regex.append("(?<![\\p{L}\\p{N}_])");
            }
            regex.append(Pattern.quote(term));
            if (endsWord) {
                regex.append("(?![\\p{L}\\p{N}_])");
            }
        }
        int flags = caseSensitive ? 0 : (Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CASE);
        this.compiledPattern = Pattern.compile(regex.toString(), flags);
        this.normalizedLookup = Collections.unmodifiableMap(lookup);
        this.hasIpa = anyIpa;
    }

    public static PronunciationReplacer empty() {
        return EMPTY;
    }

    public static PronunciationReplacer of(Map<String, String> replacements) {
        return of(replacements, false, ReplacementMode.AUTO);
    }

    public static PronunciationReplacer of(Map<String, String> replacements, boolean caseSensitive) {
        return of(replacements, caseSensitive, ReplacementMode.AUTO);
    }

    public static PronunciationReplacer of(Map<String, String> replacements,
                                           boolean caseSensitive,
                                           ReplacementMode mode) {
        if (replacements == null || replacements.isEmpty()) {
            return EMPTY;
        }
        return new PronunciationReplacer(replacements, caseSensitive, mode);
    }

    /**
     * Load a pronunciation dictionary from a JSON object file ({@code {"term": "replacement"}})
     * or a tab-separated / {@code =}-separated text file (ignoring blank lines and {@code #} comments).
     */
    public static PronunciationReplacer fromFile(Path path,
                                                 boolean caseSensitive,
                                                 ReplacementMode mode) throws IOException {
        Objects.requireNonNull(path, "path");
        String content = Files.readString(path, StandardCharsets.UTF_8);
        String trimmed = content.trim();
        if (trimmed.isEmpty()) {
            return EMPTY;
        }
        Map<String, String> map = new LinkedHashMap<>();
        if (trimmed.startsWith("{")) {
            JsonNode root = MAPPER.readTree(trimmed);
            if (!root.isObject()) {
                throw new IOException("Pronunciation dictionary JSON must be an object: " + path);
            }
            Iterator<Map.Entry<String, JsonNode>> fields = root.fields();
            while (fields.hasNext()) {
                Map.Entry<String, JsonNode> field = fields.next();
                if (field.getValue() != null && !field.getValue().isNull()) {
                    map.put(field.getKey(), field.getValue().asText());
                }
            }
        } else {
            String[] lines = content.split("\\r?\\n");
            for (String rawLine : lines) {
                String line = rawLine.trim();
                if (line.isEmpty() || line.startsWith("#")) {
                    continue;
                }
                int sep = line.indexOf('\t');
                if (sep < 0) {
                    sep = line.indexOf('=');
                }
                if (sep > 0 && sep + 1 < line.length()) {
                    String term = line.substring(0, sep).trim();
                    String repl = line.substring(sep + 1).trim();
                    if (!term.isEmpty() && !repl.isEmpty()) {
                        map.put(term, repl);
                    }
                }
            }
        }
        return of(map, caseSensitive, mode);
    }

    /**
     * Merge per-request or child-step overrides on top of this replacer without mutating it.
     */
    public PronunciationReplacer withOverrides(Map<String, String> overrides,
                                               boolean overrideCaseSensitive) {
        return withOverrides(overrides, overrideCaseSensitive, this.mode);
    }

    public PronunciationReplacer withOverrides(Map<String, String> overrides,
                                               boolean overrideCaseSensitive,
                                               ReplacementMode overrideMode) {
        if (overrides == null || overrides.isEmpty()) {
            return this;
        }
        if (isEmpty()) {
            return of(overrides, overrideCaseSensitive, overrideMode);
        }
        Map<String, String> merged = new LinkedHashMap<>(rawReplacements);
        merged.putAll(overrides);
        return new PronunciationReplacer(merged, overrideCaseSensitive, overrideMode);
    }

    public boolean isEmpty() {
        return rawReplacements.isEmpty();
    }

    public int size() {
        return rawReplacements.size();
    }

    public boolean isCaseSensitive() {
        return caseSensitive;
    }

    public ReplacementMode getMode() {
        return mode;
    }

    public boolean containsIpaReplacements() {
        return hasIpa;
    }

    public Map<String, String> getReplacements() {
        return rawReplacements;
    }

    /**
     * Apply all pronunciation replacements to {@code text}, preserving any pre-existing
     * {@code [[...]]} or {@code [word](/.../)} IPA override spans verbatim.
     */
    public String apply(String text) {
        if (text == null || text.isEmpty() || compiledPattern == null) {
            return text;
        }
        Matcher spanMatcher = EXISTING_IPA_SPAN.matcher(text);
        if (!spanMatcher.find()) {
            return replaceSegment(text);
        }
        StringBuilder result = new StringBuilder(text.length() + 32);
        int cursor = 0;
        do {
            if (spanMatcher.start() > cursor) {
                result.append(replaceSegment(text.substring(cursor, spanMatcher.start())));
            }
            result.append(text, spanMatcher.start(), spanMatcher.end());
            cursor = spanMatcher.end();
        } while (spanMatcher.find());
        if (cursor < text.length()) {
            result.append(replaceSegment(text.substring(cursor)));
        }
        return result.toString();
    }

    private String replaceSegment(String segment) {
        Matcher matcher = compiledPattern.matcher(segment);
        if (!matcher.find()) {
            return segment;
        }
        StringBuilder sb = new StringBuilder(segment.length() + 16);
        int lastEnd = 0;
        do {
            sb.append(segment, lastEnd, matcher.start());
            String matched = matcher.group();
            String key = caseSensitive ? matched : matched.toLowerCase(Locale.ROOT);
            String replacement = normalizedLookup.getOrDefault(key, matched);
            sb.append(replacement);
            lastEnd = matcher.end();
        } while (matcher.find());
        sb.append(segment, lastEnd, segment.length());
        return sb.toString();
    }

    private static String renderReplacement(String value, ReplacementMode mode) {
        if (mode == ReplacementMode.TEXT) {
            return value;
        }
        if (value.startsWith("[[") && value.endsWith("]]") && value.length() > 4) {
            return value;
        }
        if (value.startsWith("/") && value.endsWith("/") && value.length() > 2) {
            String ipa = value.substring(1, value.length() - 1).trim();
            return ipa.isEmpty() ? value : "[[" + ipa + "]]";
        }
        if (mode == ReplacementMode.IPA) {
            return "[[" + value + "]]";
        }
        return value;
    }

    private static boolean isWordChar(int codePoint) {
        return Character.isLetterOrDigit(codePoint) || codePoint == '_';
    }

    /**
     * Parse a mode name ({@code auto}, {@code ipa}, {@code text}) safely.
     */
    public static ReplacementMode parseMode(String mode) {
        if (mode == null || mode.isBlank()) {
            return ReplacementMode.AUTO;
        }
        String normalized = mode.trim().toLowerCase(Locale.ROOT);
        if ("auto".equals(normalized)) {
            return ReplacementMode.AUTO;
        } else if ("ipa".equals(normalized) || "phonemes".equals(normalized)) {
            return ReplacementMode.IPA;
        } else if ("text".equals(normalized) || "spoken".equals(normalized)) {
            return ReplacementMode.TEXT;
        }
        throw new IllegalArgumentException(
                "Unsupported pronunciation replacement mode '" + mode + "'; expected auto, ipa, or text");
    }

    /**
     * Extract a {@code Map<String, String>} of replacements from an untyped configuration map entry.
     */
    public static Map<String, String> extractMap(Object raw) {
        if (!(raw instanceof Map<?, ?>)) {
            return Collections.emptyMap();
        }
        Map<?, ?> map = (Map<?, ?>) raw;
        if (map.isEmpty()) {
            return Collections.emptyMap();
        }
        Map<String, String> out = new LinkedHashMap<>();
        for (Map.Entry<?, ?> entry : map.entrySet()) {
            if (entry.getKey() != null && entry.getValue() != null) {
                String k = String.valueOf(entry.getKey()).trim();
                String v = String.valueOf(entry.getValue()).trim();
                if (!k.isEmpty() && !v.isEmpty()) {
                    out.put(k, v);
                }
            }
        }
        return out;
    }
}
