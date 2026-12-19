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

package org.eclipse.deeplearning4j.audio.piper;

import java.text.Normalizer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Phoneme-to-ID encoder and chunker matching upstream Piper VITS {@code phonemes_to_ids}.
 *
 * <p>Applies optional {@code phoneme_map} substitutions, wraps the phoneme stream with
 * BOS ({@code "^"}) and EOS ({@code "$"}), and interleaves pad ({@code "_"}) IDs after BOS
 * and after every mapped phoneme symbol.</p>
 */
public final class PiperTokenizer {

    public static final String PAD_SYMBOL = "_";
    public static final String BOS_SYMBOL = "^";
    public static final String EOS_SYMBOL = "$";
    public static final int DEFAULT_MAX_PHONEMES_PER_CHUNK = 250;

    private static final String SENTENCE_STOPS = ".!?";
    private static final String CLAUSE_STOPS = ",;:—…";

    private final Map<String, List<String>> phonemeMap;
    private final Map<String, int[]> phonemeIdMap;
    private final int maxKeyLength;
    private final int[] padIds;
    private final int[] bosIds;
    private final int[] eosIds;

    public PiperTokenizer(PiperVoiceConfig config) {
        Objects.requireNonNull(config, "config");
        Map<String, List<String>> pm = new LinkedHashMap<>(config.getPhonemeMap());
        for (Map.Entry<String, List<String>> entry : config.getPhonemeMap().entrySet()) {
            String key = entry.getKey();
            if (key != null && !key.isEmpty()) {
                pm.putIfAbsent(Normalizer.normalize(key, Normalizer.Form.NFD), entry.getValue());
            }
        }
        this.phonemeMap = Collections.unmodifiableMap(pm);

        Map<String, int[]> pid = new LinkedHashMap<>(config.getPhonemeIdMap());
        for (Map.Entry<String, int[]> entry : config.getPhonemeIdMap().entrySet()) {
            String key = entry.getKey();
            if (key != null && !key.isEmpty()) {
                pid.putIfAbsent(Normalizer.normalize(key, Normalizer.Form.NFD), entry.getValue());
            }
        }
        this.phonemeIdMap = Collections.unmodifiableMap(pid);

        int maxLen = 1;
        for (String key : this.phonemeMap.keySet()) {
            if (key != null && key.length() > maxLen) {
                maxLen = key.length();
            }
        }
        for (String key : this.phonemeIdMap.keySet()) {
            if (key != null && key.length() > maxLen) {
                maxLen = key.length();
            }
        }
        this.maxKeyLength = maxLen;

        this.padIds = phonemeIdMap.getOrDefault(PAD_SYMBOL, new int[]{0});
        this.bosIds = phonemeIdMap.getOrDefault(BOS_SYMBOL, new int[]{1});
        this.eosIds = phonemeIdMap.getOrDefault(EOS_SYMBOL, new int[]{2});
    }

    /**
     * Primary pad token ID used for interleaving and optional fixed-bucket input padding.
     */
    public long getPadTokenId() {
        return padIds.length > 0 ? padIds[0] : 0L;
    }

    /**
     * Encode an IPA phoneme string into Piper VITS {@code int64} token IDs:
     * {@code [BOS, PAD, p_0, PAD, p_1, PAD, ..., p_{k-1}, PAD, EOS]}.
     *
     * <p>Uses greedy longest-match over {@code phoneme_map} and {@code phoneme_id_map} so multi-character
     * IPA symbols (such as diphthongs {@code aɪ}, {@code aʊ}, {@code ɔɪ}, {@code eɪ}, {@code oʊ} and
     * affricates {@code tʃ}, {@code dʒ}) map to their dedicated token IDs rather than splitting into
     * individual codepoints.</p>
     */
    public long[] encodePhonemes(String phonemes) {
        if (phonemes == null || phonemes.isEmpty()) {
            return new long[0];
        }
        String nfd = Normalizer.normalize(phonemes, Normalizer.Form.NFD);
        List<Long> ids = new ArrayList<>(nfd.length() * 2 + 4);
        appendIds(ids, bosIds);
        appendIds(ids, padIds);

        int phonemeCount = 0;
        int nfdLen = nfd.length();
        for (int i = 0; i < nfdLen; ) {
            int maxEnd = Math.min(nfdLen, i + maxKeyLength);
            boolean matched = false;
            for (int end = maxEnd; end > i; end--) {
                if (end < nfdLen && Character.isLowSurrogate(nfd.charAt(end))) {
                    continue;
                }
                String sym = nfd.substring(i, end);
                List<String> mapped = phonemeMap.get(sym);
                if (mapped != null) {
                    for (String sub : mapped) {
                        int[] subIds = phonemeIdMap.get(sub);
                        if (subIds == null && sub != null) {
                            subIds = phonemeIdMap.get(Normalizer.normalize(sub, Normalizer.Form.NFD));
                        }
                        if (subIds != null) {
                            appendIds(ids, subIds);
                            appendIds(ids, padIds);
                            phonemeCount++;
                        }
                    }
                    i = end;
                    matched = true;
                    break;
                }
                int[] symIds = phonemeIdMap.get(sym);
                if (symIds != null) {
                    appendIds(ids, symIds);
                    appendIds(ids, padIds);
                    phonemeCount++;
                    i = end;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                i += Character.charCount(nfd.codePointAt(i));
            }
        }

        if (phonemeCount == 0) {
            return new long[0];
        }
        appendIds(ids, eosIds);

        long[] result = new long[ids.size()];
        for (int i = 0; i < ids.size(); i++) {
            result[i] = ids.get(i);
        }
        return result;
    }

    /**
     * Split a long IPA phoneme string into bounded chunks on sentence, clause, or word boundaries.
     */
    public List<String> chunkPhonemes(String phonemes, int maxPhonemesPerChunk) {
        if (maxPhonemesPerChunk <= 0) {
            throw new IllegalArgumentException("maxPhonemesPerChunk must be positive, got: " + maxPhonemesPerChunk);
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
            int limitEnd = start;
            int count = 0;
            int lastSentence = -1;
            int lastClause = -1;
            int lastSpace = -1;
            int pos = start;
            while (pos < len) {
                int matchLen = matchLongestKeyLength(normalized, pos);
                int step;
                int nextCount;
                if (matchLen > 0) {
                    step = matchLen;
                    nextCount = count + 1;
                } else {
                    step = Character.charCount(normalized.codePointAt(pos));
                    nextCount = count;
                }
                if (nextCount > maxPhonemesPerChunk) {
                    break;
                }
                count = nextCount;
                if (step == 1) {
                    char ch = normalized.charAt(pos);
                    if (SENTENCE_STOPS.indexOf(ch) >= 0) {
                        lastSentence = pos + 1;
                    } else if (CLAUSE_STOPS.indexOf(ch) >= 0) {
                        lastClause = pos + 1;
                    } else if (ch == ' ') {
                        lastSpace = pos + 1;
                    }
                }
                pos += step;
                limitEnd = pos;
            }
            int splitAt;
            if (limitEnd >= len) {
                splitAt = len;
            } else if (lastSentence > start) {
                splitAt = lastSentence;
            } else if (lastClause > start) {
                splitAt = lastClause;
            } else if (lastSpace > start) {
                splitAt = lastSpace;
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

    private int matchLongestKeyLength(String text, int start) {
        int textLen = text.length();
        int maxEnd = Math.min(textLen, start + maxKeyLength);
        for (int end = maxEnd; end > start; end--) {
            if (end < textLen && Character.isLowSurrogate(text.charAt(end))) {
                continue;
            }
            String candidate = text.substring(start, end);
            if (phonemeMap.containsKey(candidate) || phonemeIdMap.containsKey(candidate)) {
                return end - start;
            }
            String nfdCandidate = Normalizer.normalize(candidate, Normalizer.Form.NFD);
            if (!nfdCandidate.equals(candidate)
                    && (phonemeMap.containsKey(nfdCandidate) || phonemeIdMap.containsKey(nfdCandidate))) {
                return end - start;
            }
        }
        return 0;
    }

    private static void appendIds(List<Long> dst, int[] src) {
        for (int id : src) {
            dst.add((long) id);
        }
    }
}
