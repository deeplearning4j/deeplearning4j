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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Stateless RNN-Transducer (RNN-T) decoder for Zipformer-Transducer ASR models
 * ({@code TelegramMessenger/TinyASR}, {@code amx-community/TinyASR-GGUF},
 * {@code BananaPeelLabs/peel-listen-1}, and standard {@code k2} / {@code icefall} /
 * {@code sherpa-onnx} stateless transducers).
 *
 * <p>Supports both:</p>
 * <ul>
 *   <li><b>Greedy search</b> ({@link #decodeGreedy}): maintains a sliding non-blank context window
 *       of length {@code contextSize} (typically {@code 2}, initialized to all {@code blankId}) and
 *       caches the predictor embedding {@code D}, recomputing it only when a non-blank token is emitted.</li>
 *   <li><b>Modified beam search</b> ({@link #decodeModifiedBeamSearch}): k2 / {@code sherpa-onnx}
 *       single-symbol-per-frame beam search ({@code maxActivePaths}, default {@code 4}) with
 *       log-softmax scoring, log-sum-exp recombination of identical token prefixes, and per-context
 *       predictor caching across active hypotheses.</li>
 * </ul>
 */
public class RnntDecoder {

    public static final int DEFAULT_CONTEXT_SIZE = 2;
    public static final int DEFAULT_MAX_SYMBOLS_PER_STEP = 10;
    public static final int DEFAULT_MAX_ACTIVE_PATHS = 4;

    /**
     * Stateless predictor callback: given the current trailing {@code contextSize} emitted tokens
     * (initialized to {@code blankId}), returns the decoder embedding {@code D}.
     */
    @FunctionalInterface
    public interface DecoderPredictor<D> {
        D computeDecoder(int[] context) throws Exception;
    }

    /**
     * Joiner callback: given encoder frame index {@code frameIndex} and cached decoder embedding
     * {@code decoderOut}, returns unnormalized vocabulary logits of length {@code vocabSize}.
     */
    @FunctionalInterface
    public interface JoinerScorer<D> {
        float[] computeLogits(int frameIndex, D decoderOut) throws Exception;
    }

    private final String[] vocabulary;
    private final int blankId;
    private final int contextSize;
    private final int maxSymbolsPerStep;

    public RnntDecoder(String[] vocabulary, int blankId) {
        this(vocabulary, blankId, DEFAULT_CONTEXT_SIZE, DEFAULT_MAX_SYMBOLS_PER_STEP);
    }

    public RnntDecoder(String[] vocabulary, int blankId, int contextSize, int maxSymbolsPerStep) {
        if (vocabulary == null || vocabulary.length == 0) {
            throw new IllegalArgumentException("Vocabulary must not be empty");
        }
        this.vocabulary = Arrays.copyOf(vocabulary, vocabulary.length);
        this.blankId = blankId;
        this.contextSize = Math.max(1, contextSize);
        this.maxSymbolsPerStep = Math.max(1, maxSymbolsPerStep);
    }

    public int getBlankId() {
        return blankId;
    }

    public int getContextSize() {
        return contextSize;
    }

    public int getMaxSymbolsPerStep() {
        return maxSymbolsPerStep;
    }

    /**
     * Greedy stateless RNN-T decoding over {@code numEncoderFrames} encoder frames.
     */
    public <D> TranscriptionResult decodeGreedy(int numEncoderFrames,
                                                DecoderPredictor<D> predictor,
                                                JoinerScorer<D> joiner,
                                                double frameDurationSeconds,
                                                double timeOffsetSeconds) throws Exception {
        if (numEncoderFrames <= 0) {
            return TranscriptionResult.builder().text("").durationSeconds(0.0).build();
        }

        int[] context = initialContext();
        D decoderOut = predictor.computeDecoder(context);

        List<Integer> emittedIds = new ArrayList<>();
        List<Integer> tokenFrames = new ArrayList<>();

        for (int t = 0; t < numEncoderFrames; t++) {
            int symbolsAtStep = 0;
            while (symbolsAtStep < maxSymbolsPerStep) {
                float[] logits = joiner.computeLogits(t, decoderOut);
                int token = argMax(logits);
                if (token == blankId) {
                    break;
                }
                emittedIds.add(token);
                tokenFrames.add(t);
                context = shiftContext(context, token);
                decoderOut = predictor.computeDecoder(context);
                symbolsAtStep++;
            }
        }

        return buildResult(emittedIds, tokenFrames, numEncoderFrames, frameDurationSeconds, timeOffsetSeconds);
    }

    /**
     * Modified beam search (k2 / {@code sherpa-onnx} standard for Zipformer-Transducer) over
     * {@code numEncoderFrames} encoder frames with {@code maxActivePaths} active beams.
     */
    public <D> TranscriptionResult decodeModifiedBeamSearch(int numEncoderFrames,
                                                            DecoderPredictor<D> predictor,
                                                            JoinerScorer<D> joiner,
                                                            int maxActivePaths,
                                                            double frameDurationSeconds,
                                                            double timeOffsetSeconds) throws Exception {
        if (numEncoderFrames <= 0) {
            return TranscriptionResult.builder().text("").durationSeconds(0.0).build();
        }
        int beamWidth = Math.max(1, maxActivePaths);
        if (beamWidth == 1) {
            return decodeGreedy(numEncoderFrames, predictor, joiner, frameDurationSeconds, timeOffsetSeconds);
        }

        int[] initCtx = initialContext();
        Map<ContextKey, D> decoderCache = new HashMap<>();
        D initDec = predictor.computeDecoder(initCtx);
        decoderCache.put(new ContextKey(initCtx), initDec);

        List<Hypothesis<D>> active = new ArrayList<>();
        active.add(new Hypothesis<>(new int[0], new int[0], initCtx, 0.0, initDec));

        for (int t = 0; t < numEncoderFrames; t++) {
            Map<SeqKey, Hypothesis<D>> nextBeams = new LinkedHashMap<>();

            for (Hypothesis<D> hyp : active) {
                float[] logits = joiner.computeLogits(t, hyp.decoderOut);
                float[] logProbs = logSoftmax(logits);
                int[] topK = topKIndices(logProbs, Math.min(beamWidth, logProbs.length));

                for (int token : topK) {
                    double candLogProb = hyp.logProb + logProbs[token];
                    if (token == blankId) {
                        mergeHypothesis(nextBeams, hyp.tokens, hyp.frames, hyp.context, candLogProb, hyp.decoderOut);
                    } else {
                        int[] newTokens = append(hyp.tokens, token);
                        int[] newFrames = append(hyp.frames, t);
                        int[] newCtx = shiftContext(hyp.context, token);
                        mergeHypothesis(nextBeams, newTokens, newFrames, newCtx, candLogProb, null);
                    }
                }
            }

            List<Hypothesis<D>> pruned = new ArrayList<>(nextBeams.values());
            pruned.sort(Comparator.comparingDouble((Hypothesis<D> h) -> h.logProb).reversed());
            if (pruned.size() > beamWidth) {
                pruned = new ArrayList<>(pruned.subList(0, beamWidth));
            }

            for (Hypothesis<D> h : pruned) {
                if (h.decoderOut == null) {
                    ContextKey ck = new ContextKey(h.context);
                    D cached = decoderCache.get(ck);
                    if (cached == null) {
                        cached = predictor.computeDecoder(h.context);
                        decoderCache.put(ck, cached);
                    }
                    h.decoderOut = cached;
                }
            }
            active = pruned;
        }

        Hypothesis<D> best = active.get(0);
        List<Integer> emittedIds = new ArrayList<>(best.tokens.length);
        List<Integer> tokenFrames = new ArrayList<>(best.frames.length);
        for (int i = 0; i < best.tokens.length; i++) {
            emittedIds.add(best.tokens[i]);
            tokenFrames.add(best.frames[i]);
        }
        return buildResult(emittedIds, tokenFrames, numEncoderFrames, frameDurationSeconds, timeOffsetSeconds);
    }

    private TranscriptionResult buildResult(List<Integer> emittedIds,
                                            List<Integer> tokenFrames,
                                            int numEncoderFrames,
                                            double frameDurationSeconds,
                                            double timeOffsetSeconds) {
        String text = CtcDecoder.detokenize(emittedIds, vocabulary);
        double totalDuration = numEncoderFrames * frameDurationSeconds;
        TranscriptionResult.TranscriptionResultBuilder rb = TranscriptionResult.builder()
                .text(text)
                .durationSeconds(totalDuration);

        if (!emittedIds.isEmpty() && !text.isEmpty()) {
            double segStart = timeOffsetSeconds + tokenFrames.get(0) * frameDurationSeconds;
            double segEnd = timeOffsetSeconds
                    + Math.min(numEncoderFrames, tokenFrames.get(tokenFrames.size() - 1) + 1) * frameDurationSeconds;
            rb.segment(TranscriptionSegment.builder()
                    .startSeconds(segStart)
                    .endSeconds(segEnd)
                    .text(text)
                    .tokens(emittedIds.stream().mapToInt(Integer::intValue).toArray())
                    .build());
        }
        return rb.build();
    }

    private int[] initialContext() {
        int[] ctx = new int[contextSize];
        Arrays.fill(ctx, blankId);
        return ctx;
    }

    private static int[] shiftContext(int[] prev, int newToken) {
        int[] next = new int[prev.length];
        if (prev.length > 1) {
            System.arraycopy(prev, 1, next, 0, prev.length - 1);
        }
        next[prev.length - 1] = newToken;
        return next;
    }

    private static int[] append(int[] arr, int value) {
        int[] out = Arrays.copyOf(arr, arr.length + 1);
        out[arr.length] = value;
        return out;
    }

    private static <D> void mergeHypothesis(Map<SeqKey, Hypothesis<D>> map,
                                            int[] tokens,
                                            int[] frames,
                                            int[] context,
                                            double logProb,
                                            D decoderOut) {
        SeqKey key = new SeqKey(tokens);
        Hypothesis<D> existing = map.get(key);
        if (existing == null) {
            map.put(key, new Hypothesis<>(tokens, frames, context, logProb, decoderOut));
        } else {
            double merged = logAddExp(existing.logProb, logProb);
            if (logProb > existing.logProb) {
                existing.frames = frames;
                if (decoderOut != null) {
                    existing.decoderOut = decoderOut;
                }
            }
            existing.logProb = merged;
        }
    }

    private static double logAddExp(double a, double b) {
        if (a == Double.NEGATIVE_INFINITY) return b;
        if (b == Double.NEGATIVE_INFINITY) return a;
        double m = Math.max(a, b);
        return m + Math.log1p(Math.exp(-Math.abs(a - b)));
    }

    private static float[] logSoftmax(float[] logits) {
        float max = Float.NEGATIVE_INFINITY;
        for (float v : logits) {
            if (v > max) max = v;
        }
        double sumExp = 0.0;
        for (float v : logits) {
            sumExp += Math.exp(v - max);
        }
        float logZ = max + (float) Math.log(sumExp);
        float[] out = new float[logits.length];
        for (int i = 0; i < logits.length; i++) {
            out[i] = logits[i] - logZ;
        }
        return out;
    }

    private static int[] topKIndices(float[] values, int k) {
        int[] bestIdx = new int[k];
        float[] bestVal = new float[k];
        Arrays.fill(bestIdx, -1);
        Arrays.fill(bestVal, Float.NEGATIVE_INFINITY);
        for (int i = 0; i < values.length; i++) {
            float v = values[i];
            if (v <= bestVal[k - 1]) {
                continue;
            }
            int pos = k - 1;
            while (pos > 0 && v > bestVal[pos - 1]) {
                bestVal[pos] = bestVal[pos - 1];
                bestIdx[pos] = bestIdx[pos - 1];
                pos--;
            }
            bestVal[pos] = v;
            bestIdx[pos] = i;
        }
        return bestIdx;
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

    private static final class Hypothesis<D> {
        final int[] tokens;
        int[] frames;
        final int[] context;
        double logProb;
        D decoderOut;

        Hypothesis(int[] tokens, int[] frames, int[] context, double logProb, D decoderOut) {
            this.tokens = tokens;
            this.frames = frames;
            this.context = context;
            this.logProb = logProb;
            this.decoderOut = decoderOut;
        }
    }

    private static final class SeqKey {
        final int[] tokens;
        final int hash;

        SeqKey(int[] tokens) {
            this.tokens = tokens;
            this.hash = Arrays.hashCode(tokens);
        }

        @Override
        public int hashCode() {
            return hash;
        }

        @Override
        public boolean equals(Object o) {
            return o instanceof SeqKey && Arrays.equals(this.tokens, ((SeqKey) o).tokens);
        }
    }

    private static final class ContextKey {
        final int[] context;
        final int hash;

        ContextKey(int[] context) {
            this.context = context;
            this.hash = Arrays.hashCode(context);
        }

        @Override
        public int hashCode() {
            return hash;
        }

        @Override
        public boolean equals(Object o) {
            return o instanceof ContextKey && Arrays.equals(this.context, ((ContextKey) o).context);
        }
    }
}
