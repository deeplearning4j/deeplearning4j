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
import java.util.List;

/**
 * Greedy decoder for Token-and-Duration Transducers (NVIDIA Parakeet TDT v2/v3)
 * and standard RNN-Transducers (RNN-T).
 *
 * <p>For TDT models, the joint network outputs {@code vocabSize + blank} token logits
 * followed by {@code durations.length} duration-skip logits (typically {@code [0, 1, 2, 3, 4]}).
 * When {@code durations} is empty, standard RNN-T frame advancement is used (advance 1 frame on
 * blank, 0 frames on non-blank up to {@code maxSymbolsPerStep}).</p>
 */
public class TdtDecoder {

    public static final int[] DEFAULT_PARAKEET_TDT_DURATIONS = new int[]{0, 1, 2, 3, 4};

    /**
     * Single transducer step callback: given the encoder frame index {@code frameIndex},
     * previous non-blank token {@code lastToken}, and recurrent decoder state {@code state},
     * returns token logits, optional duration logits (null for plain RNN-T), and the updated
     * decoder state if the predicted token is accepted.
     */
    @FunctionalInterface
    public interface StepPredictor<S> {
        StepOutput<S> step(int frameIndex, int lastToken, S state) throws Exception;
    }

    public static final class StepOutput<S> {
        private final float[] tokenLogits;
        private final float[] durationLogits;
        private final S nextState;

        public StepOutput(float[] tokenLogits, float[] durationLogits, S nextState) {
            this.tokenLogits = tokenLogits;
            this.durationLogits = durationLogits;
            this.nextState = nextState;
        }

        public float[] getTokenLogits() {
            return tokenLogits;
        }

        public float[] getDurationLogits() {
            return durationLogits;
        }

        public S getNextState() {
            return nextState;
        }
    }

    private final String[] vocabulary;
    private final int blankId;
    private final int[] durations;
    private final int maxSymbolsPerStep;

    public TdtDecoder(String[] vocabulary, int blankId, int[] durations, int maxSymbolsPerStep) {
        if (vocabulary == null || vocabulary.length == 0) {
            throw new IllegalArgumentException("Vocabulary must not be empty");
        }
        this.vocabulary = Arrays.copyOf(vocabulary, vocabulary.length);
        this.blankId = blankId;
        this.durations = durations != null ? Arrays.copyOf(durations, durations.length) : new int[0];
        this.maxSymbolsPerStep = Math.max(1, maxSymbolsPerStep);
    }

    public TdtDecoder(String[] vocabulary, int blankId, int[] durations) {
        this(vocabulary, blankId, durations, 10);
    }

    public int getBlankId() {
        return blankId;
    }

    public int[] getDurations() {
        return Arrays.copyOf(durations, durations.length);
    }

    /**
     * Execute greedy TDT/RNN-T decoding over {@code numEncoderFrames} encoder frames.
     */
    public <S> TranscriptionResult decode(int numEncoderFrames,
                                          S initialState,
                                          StepPredictor<S> predictor,
                                          double frameDurationSeconds,
                                          double timeOffsetSeconds) throws Exception {
        if (numEncoderFrames <= 0) {
            return TranscriptionResult.builder().text("").build();
        }

        List<Integer> emittedIds = new ArrayList<>();
        List<Integer> tokenStartFrames = new ArrayList<>();
        List<Integer> tokenEndFrames = new ArrayList<>();

        int t = 0;
        int lastToken = blankId;
        S state = initialState;
        int symbolsAtCurrentFrame = 0;

        while (t < numEncoderFrames) {
            StepOutput<S> out = predictor.step(t, lastToken, state);
            int token = argMax(out.getTokenLogits());

            int durationSkip;
            if (durations.length > 0 && out.getDurationLogits() != null && out.getDurationLogits().length > 0) {
                int durIdx = argMax(out.getDurationLogits());
                durationSkip = durIdx < durations.length ? durations[durIdx] : 1;
            } else {
                durationSkip = (token == blankId) ? 1 : 0;
            }

            if (token != blankId) {
                emittedIds.add(token);
                tokenStartFrames.add(t);
                tokenEndFrames.add(Math.min(numEncoderFrames, t + Math.max(1, durationSkip)));
                lastToken = token;
                state = out.getNextState();
                symbolsAtCurrentFrame++;

                if (durationSkip > 0) {
                    t += durationSkip;
                    symbolsAtCurrentFrame = 0;
                } else if (symbolsAtCurrentFrame >= maxSymbolsPerStep) {
                    t += 1;
                    symbolsAtCurrentFrame = 0;
                }
            } else {
                // Blank MUST always advance by at least 1 frame even if TDT predicts duration 0.
                t += Math.max(1, durationSkip);
                symbolsAtCurrentFrame = 0;
            }
        }

        String text = CtcDecoder.detokenize(emittedIds, vocabulary);
        double totalDuration = numEncoderFrames * frameDurationSeconds;
        TranscriptionResult.TranscriptionResultBuilder rb = TranscriptionResult.builder()
                .text(text)
                .durationSeconds(totalDuration);

        if (!emittedIds.isEmpty() && !text.isEmpty()) {
            double segStart = timeOffsetSeconds + tokenStartFrames.get(0) * frameDurationSeconds;
            double segEnd = timeOffsetSeconds + tokenEndFrames.get(tokenEndFrames.size() - 1) * frameDurationSeconds;
            rb.segment(TranscriptionSegment.builder()
                    .startSeconds(segStart)
                    .endSeconds(segEnd)
                    .text(text)
                    .tokens(emittedIds.stream().mapToInt(Integer::intValue).toArray())
                    .build());
        }
        return rb.build();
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
}
