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

import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Phoneme tokenizer and chunker for Kokoro TTS v1.0 models.
 *
 * <p>Maps IPA phoneme characters to Kokoro's 178-entry vocabulary IDs, wraps sequences with
 * leading and trailing pad tokens ({@code 0}), and splits long phoneme streams into chunks
 * within Kokoro's 512-token context limit ({@value #MAX_PHONEME_TOKENS} phonemes + 2 pad tokens).</p>
 */
public final class KokoroTokenizer {

    public static final int PAD_TOKEN_ID = 0;
    public static final int MAX_CONTEXT_LENGTH = 512;
    public static final int MAX_PHONEME_TOKENS = MAX_CONTEXT_LENGTH - 2;

    private static final ObjectMapper MAPPER = new ObjectMapper();
    private static final String SENTENCE_STOPS = ".!?";
    private static final String CLAUSE_STOPS = ",;:—…";

    private final Map<String, Integer> vocab;

    public KokoroTokenizer(Map<String, Integer> vocab) {
        Objects.requireNonNull(vocab, "vocab");
        if (vocab.isEmpty()) {
            throw new IllegalArgumentException("vocab must not be empty");
        }
        this.vocab = Collections.unmodifiableMap(new LinkedHashMap<>(vocab));
    }

    /**
     * Create a tokenizer using the built-in Kokoro-82M v1.0 phoneme vocabulary.
     */
    public static KokoroTokenizer defaultV1() {
        return new KokoroTokenizer(buildDefaultV1Vocab());
    }

    /**
     * Load vocabulary from either a HuggingFace {@code tokenizer.json} (reads {@code model.vocab})
     * or a Kokoro {@code config.json} (reads {@code vocab}).
     */
    public static KokoroTokenizer fromJsonFile(Path jsonFile) throws IOException {
        Objects.requireNonNull(jsonFile, "jsonFile");
        JsonNode root = MAPPER.readTree(jsonFile.toFile());
        JsonNode vocabNode = root.has("vocab")
                ? root.get("vocab")
                : root.path("model").path("vocab");
        if (vocabNode == null || !vocabNode.isObject() || vocabNode.isEmpty()) {
            throw new IOException("No 'vocab' or 'model.vocab' object found in " + jsonFile);
        }
        Map<String, Integer> map = new LinkedHashMap<>();
        Iterator<Map.Entry<String, JsonNode>> fields = vocabNode.fields();
        while (fields.hasNext()) {
            Map.Entry<String, JsonNode> entry = fields.next();
            map.put(entry.getKey(), entry.getValue().asInt());
        }
        return new KokoroTokenizer(map);
    }

    public Map<String, Integer> getVocab() {
        return vocab;
    }

    /**
     * Encode an IPA phoneme string into raw phoneme token IDs (without leading/trailing pad 0).
     * Characters outside the model vocabulary are skipped, matching Kokoro's reference tokenizer.
     */
    public int[] encodePhonemes(String phonemes) {
        if (phonemes == null || phonemes.isEmpty()) {
            return new int[0];
        }
        List<Integer> ids = new ArrayList<>(phonemes.length());
        for (int i = 0; i < phonemes.length(); ) {
            int cp = phonemes.codePointAt(i);
            String sym = new String(Character.toChars(cp));
            Integer id = vocab.get(sym);
            if (id != null && id != PAD_TOKEN_ID) {
                ids.add(id);
            }
            i += Character.charCount(cp);
        }
        int[] result = new int[ids.size()];
        for (int i = 0; i < ids.size(); i++) {
            result[i] = ids.get(i);
        }
        return result;
    }

    /**
     * Wrap raw phoneme token IDs with leading and trailing pad token {@code 0}:
     * {@code [0, t_0, t_1, ..., t_{n-1}, 0]}.
     */
    public long[] wrapWithPadTokens(int[] phonemeIds) {
        Objects.requireNonNull(phonemeIds, "phonemeIds");
        if (phonemeIds.length > MAX_PHONEME_TOKENS) {
            throw new IllegalArgumentException("Phoneme sequence length " + phonemeIds.length
                    + " exceeds Kokoro maximum of " + MAX_PHONEME_TOKENS + " tokens");
        }
        long[] wrapped = new long[phonemeIds.length + 2];
        wrapped[0] = PAD_TOKEN_ID;
        for (int i = 0; i < phonemeIds.length; i++) {
            wrapped[i + 1] = phonemeIds[i];
        }
        wrapped[wrapped.length - 1] = PAD_TOKEN_ID;
        return wrapped;
    }

    /**
     * Split a phoneme string into chunks whose encoded token count is at most
     * {@code maxPhonemesPerChunk}, preferring sentence, clause, and word boundaries.
     */
    public List<String> chunkPhonemes(String phonemes, int maxPhonemesPerChunk) {
        if (maxPhonemesPerChunk <= 0 || maxPhonemesPerChunk > MAX_PHONEME_TOKENS) {
            throw new IllegalArgumentException(
                    "maxPhonemesPerChunk must be in [1, " + MAX_PHONEME_TOKENS + "], got " + maxPhonemesPerChunk);
        }
        if (phonemes == null || phonemes.isBlank()) {
            return Collections.emptyList();
        }
        String normalized = phonemes.trim().replaceAll("\\s+", " ");
        List<String> chunks = new ArrayList<>();
        int start = 0;
        int len = normalized.length();
        while (start < len) {
            while (start < len && normalized.charAt(start) == ' ') {
                start++;
            }
            if (start >= len) {
                break;
            }
            // Advance while encoded token count stays within limit
            int limitEnd = start;
            int tokenCount = 0;
            int lastSentenceBreak = -1;
            int lastClauseBreak = -1;
            int lastSpaceBreak = -1;
            int pos = start;
            while (pos < len) {
                int cp = normalized.codePointAt(pos);
                int charCount = Character.charCount(cp);
                String sym = new String(Character.toChars(cp));
                Integer id = vocab.get(sym);
                int nextCount = (id != null && id != PAD_TOKEN_ID) ? tokenCount + 1 : tokenCount;
                if (nextCount > maxPhonemesPerChunk) {
                    break;
                }
                tokenCount = nextCount;
                pos += charCount;
                limitEnd = pos;
                if (charCount == 1) {
                    char ch = sym.charAt(0);
                    if (SENTENCE_STOPS.indexOf(ch) >= 0) {
                        lastSentenceBreak = pos;
                    } else if (CLAUSE_STOPS.indexOf(ch) >= 0) {
                        lastClauseBreak = pos;
                    } else if (ch == ' ') {
                        lastSpaceBreak = pos;
                    }
                }
            }
            int splitAt;
            if (limitEnd >= len) {
                splitAt = len;
            } else if (lastSentenceBreak > start) {
                splitAt = lastSentenceBreak;
            } else if (lastClauseBreak > start) {
                splitAt = lastClauseBreak;
            } else if (lastSpaceBreak > start) {
                splitAt = lastSpaceBreak;
            } else {
                splitAt = Math.max(limitEnd, start + 1);
            }
            String piece = normalized.substring(start, splitAt).trim();
            if (!piece.isEmpty() && encodePhonemes(piece).length > 0) {
                chunks.add(piece);
            }
            start = splitAt;
        }
        return chunks;
    }

    public List<String> chunkPhonemes(String phonemes) {
        return chunkPhonemes(phonemes, MAX_PHONEME_TOKENS);
    }

    private static Map<String, Integer> buildDefaultV1Vocab() {
        Map<String, Integer> m = new LinkedHashMap<>();
        m.put("$", 0);
        m.put(";", 1);
        m.put(":", 2);
        m.put(",", 3);
        m.put(".", 4);
        m.put("!", 5);
        m.put("?", 6);
        m.put("\u2014", 9);
        m.put("\u2026", 10);
        m.put("\"", 11);
        m.put("(", 12);
        m.put(")", 13);
        m.put("\u201c", 14);
        m.put("\u201d", 15);
        m.put(" ", 16);
        m.put("\u0303", 17);
        m.put("\u02a3", 18);
        m.put("\u02a5", 19);
        m.put("\u02a6", 20);
        m.put("\u02a8", 21);
        m.put("\u1d5d", 22);
        m.put("\uab67", 23);
        m.put("A", 24);
        m.put("I", 25);
        m.put("O", 31);
        m.put("Q", 33);
        m.put("S", 35);
        m.put("T", 36);
        m.put("W", 39);
        m.put("Y", 41);
        m.put("\u1d4a", 42);
        m.put("a", 43);
        m.put("b", 44);
        m.put("c", 45);
        m.put("d", 46);
        m.put("e", 47);
        m.put("f", 48);
        m.put("h", 50);
        m.put("i", 51);
        m.put("j", 52);
        m.put("k", 53);
        m.put("l", 54);
        m.put("m", 55);
        m.put("n", 56);
        m.put("o", 57);
        m.put("p", 58);
        m.put("q", 59);
        m.put("r", 60);
        m.put("s", 61);
        m.put("t", 62);
        m.put("u", 63);
        m.put("v", 64);
        m.put("w", 65);
        m.put("x", 66);
        m.put("y", 67);
        m.put("z", 68);
        m.put("\u0251", 69);
        m.put("\u0250", 70);
        m.put("\u0252", 71);
        m.put("\u00e6", 72);
        m.put("\u03b2", 75);
        m.put("\u0254", 76);
        m.put("\u0255", 77);
        m.put("\u00e7", 78);
        m.put("\u0256", 80);
        m.put("\u00f0", 81);
        m.put("\u02a4", 82);
        m.put("\u0259", 83);
        m.put("\u025a", 85);
        m.put("\u025b", 86);
        m.put("\u025c", 87);
        m.put("\u025f", 90);
        m.put("\u0261", 92);
        m.put("\u0265", 99);
        m.put("\u0268", 101);
        m.put("\u026a", 102);
        m.put("\u029d", 103);
        m.put("\u026f", 110);
        m.put("\u0270", 111);
        m.put("\u014b", 112);
        m.put("\u0273", 113);
        m.put("\u0272", 114);
        m.put("\u0274", 115);
        m.put("\u00f8", 116);
        m.put("\u0278", 118);
        m.put("\u03b8", 119);
        m.put("\u0153", 120);
        m.put("\u0279", 123);
        m.put("\u027e", 125);
        m.put("\u027b", 126);
        m.put("\u0281", 128);
        m.put("\u027d", 129);
        m.put("\u0282", 130);
        m.put("\u0283", 131);
        m.put("\u0288", 132);
        m.put("\u02a7", 133);
        m.put("\u028a", 135);
        m.put("\u028b", 136);
        m.put("\u028c", 138);
        m.put("\u0263", 139);
        m.put("\u0264", 140);
        m.put("\u03c7", 142);
        m.put("\u028e", 143);
        m.put("\u0292", 147);
        m.put("\u0294", 148);
        m.put("\u02c8", 156);
        m.put("\u02cc", 157);
        m.put("\u02d0", 158);
        m.put("\u02b0", 162);
        m.put("\u02b2", 164);
        m.put("\u2193", 169);
        m.put("\u2192", 171);
        m.put("\u2197", 172);
        m.put("\u2198", 173);
        m.put("\u1d7b", 177);
        return m;
    }
}
