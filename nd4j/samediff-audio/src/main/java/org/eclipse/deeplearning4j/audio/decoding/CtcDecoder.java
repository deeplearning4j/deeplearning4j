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

package org.eclipse.deeplearning4j.audio.decoding;

import org.eclipse.deeplearning4j.audio.transcription.TranscriptionResult;
import org.eclipse.deeplearning4j.audio.transcription.TranscriptionSegment;
import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.Iterator;
import java.util.List;
import java.util.Map;

/**
 * Generic Connectionist Temporal Classification (CTC) decoder supporting both
 * greedy decoding and log-space prefix beam search with frame-accurate timestamps.
 *
 * <p>Works across Parakeet CTC, Wav2Vec2, HuBERT, Conformer-CTC, and SenseVoice.</p>
 */
public class CtcDecoder {

    private static final float NEG_INF = -1e30f;

    private final String[] vocabulary;
    private final int blankId;

    public CtcDecoder(String[] vocabulary, int blankId) {
        if (vocabulary == null || vocabulary.length == 0) {
            throw new IllegalArgumentException("Vocabulary must not be empty");
        }
        this.vocabulary = Arrays.copyOf(vocabulary, vocabulary.length);
        this.blankId = blankId;
    }

    public int getBlankId() {
        return blankId;
    }

    public int getVocabSize() {
        return vocabulary.length;
    }

    public String getToken(int id) {
        return (id >= 0 && id < vocabulary.length) ? vocabulary[id] : "";
    }

    /**
     * Load vocabulary from {@code vocab.txt}, {@code tokens.txt}, or HuggingFace {@code tokenizer.json}.
     * Supports both one-token-per-line and sherpa-onnx/Kaldi {@code <token> <id>} text files.
     */
    public static String[] loadVocabulary(Path vocabFile) throws IOException {
        String name = vocabFile.getFileName().toString().toLowerCase();
        if (name.endsWith(".json")) {
            return loadFromJson(vocabFile);
        }
        List<String> lines = Files.readAllLines(vocabFile, StandardCharsets.UTF_8);
        // Detect "<token> <id>" format (sherpa-onnx / NeMo tokens.txt)
        boolean hasExplicitIds = false;
        int maxId = -1;
        List<String> rawTokens = new ArrayList<>();
        Map<Integer, String> idMap = new HashMap<>();
        for (String line : lines) {
            if (line.isEmpty()) continue;
            int lastSpace = line.lastIndexOf(' ');
            if (lastSpace > 0) {
                String tail = line.substring(lastSpace + 1).trim();
                if (isNonNegativeInt(tail)) {
                    int id = Integer.parseInt(tail);
                    idMap.put(id, line.substring(0, lastSpace));
                    maxId = Math.max(maxId, id);
                    hasExplicitIds = true;
                    continue;
                }
            }
            rawTokens.add(line);
        }
        if (hasExplicitIds && rawTokens.isEmpty() && maxId >= 0) {
            String[] vocab = new String[maxId + 1];
            Arrays.fill(vocab, "");
            for (Map.Entry<Integer, String> e : idMap.entrySet()) {
                vocab[e.getKey()] = e.getValue();
            }
            return vocab;
        }
        return lines.toArray(new String[0]);
    }

    private static String[] loadFromJson(Path jsonFile) throws IOException {
        ObjectMapper mapper = new ObjectMapper();
        JsonNode root = mapper.readTree(jsonFile.toFile());
        Map<Integer, String> idMap = new HashMap<>();
        int maxId = -1;

        JsonNode vocabNode = root.has("model") && root.get("model").has("vocab")
                ? root.get("model").get("vocab")
                : root;
        if (vocabNode.isObject()) {
            Iterator<Map.Entry<String, JsonNode>> fields = vocabNode.fields();
            while (fields.hasNext()) {
                Map.Entry<String, JsonNode> entry = fields.next();
                if (entry.getValue().isInt()) {
                    int id = entry.getValue().asInt();
                    idMap.put(id, entry.getKey());
                    maxId = Math.max(maxId, id);
                }
            }
        } else if (vocabNode.isArray()) {
            for (int i = 0; i < vocabNode.size(); i++) {
                JsonNode item = vocabNode.get(i);
                String tok = item.isArray() && item.size() > 0 ? item.get(0).asText() : item.asText();
                idMap.put(i, tok);
                maxId = Math.max(maxId, i);
            }
        }
        if (root.has("added_tokens") && root.get("added_tokens").isArray()) {
            for (JsonNode added : root.get("added_tokens")) {
                if (added.has("id") && added.has("content")) {
                    int id = added.get("id").asInt();
                    idMap.put(id, added.get("content").asText());
                    maxId = Math.max(maxId, id);
                }
            }
        }
        String[] vocab = new String[Math.max(0, maxId + 1)];
        Arrays.fill(vocab, "");
        for (Map.Entry<Integer, String> e : idMap.entrySet()) {
            vocab[e.getKey()] = e.getValue();
        }
        return vocab;
    }

    /**
     * Detect the CTC blank token ID from vocabulary conventions ({@code <blk>}, {@code <blank>},
     * {@code <pad>}, {@code [PAD]}, {@code <eps>}, or last index as NeMo default).
     */
    public static int detectBlankId(String[] vocab) {
        for (int i = 0; i < vocab.length; i++) {
            String t = vocab[i];
            if ("<blk>".equals(t) || "<blank>".equals(t) || "<eps>".equals(t)) {
                return i;
            }
        }
        for (int i = 0; i < vocab.length; i++) {
            String t = vocab[i];
            if ("<pad>".equals(t) || "[PAD]".equals(t)) {
                return i;
            }
        }
        return vocab.length - 1;
    }

    /**
     * Greedy CTC decoding over frame logits {@code [T][V]} with frame-level timestamps.
     */
    public TranscriptionResult decodeGreedy(float[][] logits, double frameDurationSeconds, double timeOffsetSeconds) {
        if (logits == null || logits.length == 0) {
            return TranscriptionResult.builder().text("").build();
        }
        List<Integer> emittedIds = new ArrayList<>();
        List<Integer> startFrames = new ArrayList<>();
        List<Integer> endFrames = new ArrayList<>();

        int prevId = -1;
        for (int t = 0; t < logits.length; t++) {
            float[] row = logits[t];
            int bestId = argMax(row);
            if (bestId != blankId && bestId != prevId) {
                emittedIds.add(bestId);
                startFrames.add(t);
                endFrames.add(t + 1);
            } else if (bestId != blankId && bestId == prevId && !endFrames.isEmpty()) {
                endFrames.set(endFrames.size() - 1, t + 1);
            }
            prevId = bestId;
        }

        return buildResult(emittedIds, startFrames, endFrames, frameDurationSeconds, timeOffsetSeconds, logits.length);
    }

    /**
     * Log-space CTC prefix beam search over frame logits {@code [T][V]}.
     */
    public TranscriptionResult decodeBeam(float[][] logits, int beamWidth, double frameDurationSeconds, double timeOffsetSeconds) {
        if (logits == null || logits.length == 0) {
            return TranscriptionResult.builder().text("").build();
        }
        if (beamWidth <= 1) {
            return decodeGreedy(logits, frameDurationSeconds, timeOffsetSeconds);
        }

        // Prefix -> [pBlank, pNonBlank] in log space
        Map<List<Integer>, float[]> beam = new HashMap<>();
        beam.put(Collections.emptyList(), new float[]{0.0f, NEG_INF});

        int topK = Math.min(logits[0].length, Math.max(beamWidth * 4, 16));

        for (int t = 0; t < logits.length; t++) {
            float[] logProbs = logSoftmax(logits[t]);
            int[] candidates = topKIndices(logProbs, topK, blankId);

            Map<List<Integer>, float[]> nextBeam = new HashMap<>();

            for (Map.Entry<List<Integer>, float[]> entry : beam.entrySet()) {
                List<Integer> prefix = entry.getKey();
                float pBlank = entry.getValue()[0];
                float pNonBlank = entry.getValue()[1];
                float pTotal = logAddExp(pBlank, pNonBlank);

                for (int c : candidates) {
                    float lp = logProbs[c];
                    if (c == blankId) {
                        float[] np = nextBeam.computeIfAbsent(prefix, k -> new float[]{NEG_INF, NEG_INF});
                        np[0] = logAddExp(np[0], pTotal + lp);
                    } else {
                        int last = prefix.isEmpty() ? -1 : prefix.get(prefix.size() - 1);
                        if (c == last) {
                            // Stay on same prefix via non-blank continuation
                            float[] same = nextBeam.computeIfAbsent(prefix, k -> new float[]{NEG_INF, NEG_INF});
                            same[1] = logAddExp(same[1], pNonBlank + lp);

                            // Extend with repeated token only after a blank
                            List<Integer> extended = new ArrayList<>(prefix.size() + 1);
                            extended.addAll(prefix);
                            extended.add(c);
                            float[] ext = nextBeam.computeIfAbsent(extended, k -> new float[]{NEG_INF, NEG_INF});
                            ext[1] = logAddExp(ext[1], pBlank + lp);
                        } else {
                            List<Integer> extended = new ArrayList<>(prefix.size() + 1);
                            extended.addAll(prefix);
                            extended.add(c);
                            float[] ext = nextBeam.computeIfAbsent(extended, k -> new float[]{NEG_INF, NEG_INF});
                            ext[1] = logAddExp(ext[1], pTotal + lp);
                        }
                    }
                }
            }

            // Prune to top beamWidth prefixes
            List<Map.Entry<List<Integer>, float[]>> sorted = new ArrayList<>(nextBeam.entrySet());
            sorted.sort(Comparator.comparingDouble(
                    (Map.Entry<List<Integer>, float[]> e) -> -logAddExp(e.getValue()[0], e.getValue()[1])));
            beam.clear();
            int keep = Math.min(beamWidth, sorted.size());
            for (int i = 0; i < keep; i++) {
                beam.put(sorted.get(i).getKey(), sorted.get(i).getValue());
            }
        }

        List<Integer> bestPrefix = Collections.emptyList();
        float bestScore = NEG_INF;
        for (Map.Entry<List<Integer>, float[]> e : beam.entrySet()) {
            float score = logAddExp(e.getValue()[0], e.getValue()[1]);
            if (score > bestScore) {
                bestScore = score;
                bestPrefix = e.getKey();
            }
        }

        int[] tokenArr = bestPrefix.stream().mapToInt(Integer::intValue).toArray();
        String text = detokenize(bestPrefix, vocabulary);
        double duration = logits.length * frameDurationSeconds;
        TranscriptionResult.TranscriptionResultBuilder rb = TranscriptionResult.builder()
                .text(text)
                .durationSeconds(duration);
        if (!text.isEmpty()) {
            rb.segment(TranscriptionSegment.builder()
                    .startSeconds(timeOffsetSeconds)
                    .endSeconds(timeOffsetSeconds + duration)
                    .text(text)
                    .tokens(tokenArr)
                    .build());
        }
        return rb.build();
    }

    private TranscriptionResult buildResult(List<Integer> ids,
                                            List<Integer> startFrames,
                                            List<Integer> endFrames,
                                            double frameDurationSeconds,
                                            double timeOffsetSeconds,
                                            int totalFrames) {
        String fullText = detokenize(ids, vocabulary);
        double totalDuration = totalFrames * frameDurationSeconds;
        TranscriptionResult.TranscriptionResultBuilder rb = TranscriptionResult.builder()
                .text(fullText)
                .durationSeconds(totalDuration);

        if (!ids.isEmpty() && !fullText.isEmpty()) {
            double segStart = timeOffsetSeconds + startFrames.get(0) * frameDurationSeconds;
            double segEnd = timeOffsetSeconds + endFrames.get(endFrames.size() - 1) * frameDurationSeconds;
            rb.segment(TranscriptionSegment.builder()
                    .startSeconds(segStart)
                    .endSeconds(segEnd)
                    .text(fullText)
                    .tokens(ids.stream().mapToInt(Integer::intValue).toArray())
                    .build());
        }
        return rb.build();
    }

    /**
     * Convert emitted SentencePiece / BPE / character token IDs into clean readable text.
     */
    public static String detokenize(List<Integer> tokenIds, String[] vocab) {
        if (tokenIds == null || tokenIds.isEmpty()) {
            return "";
        }
        StringBuilder sb = new StringBuilder();
        for (int id : tokenIds) {
            if (id < 0 || id >= vocab.length) continue;
            String tok = vocab[id];
            if (tok == null || tok.isEmpty()) continue;
            if (isSpecialToken(tok)) continue;
            // Wav2Vec2 word boundary marker '|'
            if ("|".equals(tok)) {
                sb.append(' ');
            } else {
                // SentencePiece U+2581 '▁' and GPT-2 BPE U+0120 'Ġ'
                sb.append(tok.replace('\u2581', ' ').replace('\u0120', ' '));
            }
        }
        return sb.toString().replaceAll("\\s+", " ").trim();
    }

    private static boolean isSpecialToken(String tok) {
        return tok.equals("<blk>") || tok.equals("<blank>") || tok.equals("<pad>")
                || tok.equals("[PAD]") || tok.equals("<unk>") || tok.equals("[UNK]")
                || tok.equals("<s>") || tok.equals("</s>") || tok.equals("<eps>");
    }

    private static int argMax(float[] arr) {
        int best = 0;
        float max = arr[0];
        for (int i = 1; i < arr.length; i++) {
            if (arr[i] > max) {
                max = arr[i];
                best = i;
            }
        }
        return best;
    }

    private static float[] logSoftmax(float[] logits) {
        float max = logits[0];
        for (int i = 1; i < logits.length; i++) {
            if (logits[i] > max) max = logits[i];
        }
        double sum = 0.0;
        for (float v : logits) {
            sum += Math.exp(v - max);
        }
        float logSum = (float) (max + Math.log(sum));
        float[] out = new float[logits.length];
        for (int i = 0; i < logits.length; i++) {
            out[i] = logits[i] - logSum;
        }
        return out;
    }

    private static int[] topKIndices(float[] values, int k, int alwaysInclude) {
        Integer[] idx = new Integer[values.length];
        for (int i = 0; i < values.length; i++) idx[i] = i;
        Arrays.sort(idx, (a, b) -> Float.compare(values[b], values[a]));
        int take = Math.min(k, values.length);
        boolean hasAlways = false;
        for (int i = 0; i < take; i++) {
            if (idx[i] == alwaysInclude) {
                hasAlways = true;
                break;
            }
        }
        int[] res = new int[hasAlways ? take : Math.min(values.length, take + 1)];
        for (int i = 0; i < take; i++) res[i] = idx[i];
        if (!hasAlways && res.length > take) res[take] = alwaysInclude;
        return res;
    }

    private static float logAddExp(float a, float b) {
        if (a <= NEG_INF * 0.5f) return b;
        if (b <= NEG_INF * 0.5f) return a;
        float m = Math.max(a, b);
        return (float) (m + Math.log1p(Math.exp(-Math.abs(a - b))));
    }

    private static boolean isNonNegativeInt(String s) {
        if (s == null || s.isEmpty()) return false;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c < '0' || c > '9') return false;
        }
        return true;
    }
}
