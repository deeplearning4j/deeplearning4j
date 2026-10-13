/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  ******************************************************************************
 */
package org.eclipse.deeplearning4j.llm.generation;

import lombok.extern.slf4j.Slf4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.IntFunction;

/**
 * Opt-in observation of raw and post-constraint token rankings.
 *
 * <p>This diagnostic consumes candidate LISTS - the top {@code topK} ids and values of the raw
 * row and of the masked row, read back from a device {@code top_k} - plus the mask's allowed
 * count; it never needs a full logits row on the host. It never mutates logits, the constraint
 * automaton, sampling state, or generated tokens. Callers test {@link #wouldCapture} first so a
 * disabled or filtered diagnostic costs no device work at all. Enable it with
 * {@value #ENABLED_PROPERTY}. Optional properties narrow the emitted-text context and bound
 * output volume:</p>
 *
 * <ul>
 *     <li>{@value #TOP_K_PROPERTY}: candidates per ranking (default 10, maximum 100)</li>
 *     <li>{@value #EMITTED_CONTAINS_PROPERTY}: log only after emitted text contains this value</li>
 *     <li>{@value #MAX_EVENTS_PROPERTY}: maximum matching decode steps (default 200)</li>
 *     <li>{@value #CONTEXT_CHARS_PROPERTY}: emitted-text tail length (default 320)</li>
 * </ul>
 */
@Slf4j
final class ConstraintCandidateDiagnostics {

    static final String ENABLED_PROPERTY =
            "org.eclipse.deeplearning4j.llm.constraint.candidateDiagnostics";
    static final String TOP_K_PROPERTY = ENABLED_PROPERTY + ".topK";
    static final String EMITTED_CONTAINS_PROPERTY = ENABLED_PROPERTY + ".emittedContains";
    static final String MAX_EVENTS_PROPERTY = ENABLED_PROPERTY + ".maxEvents";
    static final String CONTEXT_CHARS_PROPERTY = ENABLED_PROPERTY + ".contextChars";

    private final boolean enabled;
    private final int topK;
    private final String emittedContains;
    private final int maxEvents;
    private final int contextChars;
    private int capturedEvents;

    private ConstraintCandidateDiagnostics(
            boolean enabled,
            int topK,
            String emittedContains,
            int maxEvents,
            int contextChars) {
        this.enabled = enabled;
        this.topK = bounded(topK, 1, 100);
        this.emittedContains = emittedContains == null ? "" : emittedContains;
        this.maxEvents = bounded(maxEvents, 1, 10_000);
        this.contextChars = bounded(contextChars, 32, 4_096);
    }

    static ConstraintCandidateDiagnostics fromSystemProperties() {
        return new ConstraintCandidateDiagnostics(
                Boolean.parseBoolean(System.getProperty(ENABLED_PROPERTY, "false")),
                Integer.getInteger(TOP_K_PROPERTY, 10),
                System.getProperty(EMITTED_CONTAINS_PROPERTY, ""),
                Integer.getInteger(MAX_EVENTS_PROPERTY, 200),
                Integer.getInteger(CONTEXT_CHARS_PROPERTY, 320));
    }

    static ConstraintCandidateDiagnostics configuredForTest(
            boolean enabled,
            int topK,
            String emittedContains,
            int maxEvents,
            int contextChars) {
        return new ConstraintCandidateDiagnostics(
                enabled, topK, emittedContains, maxEvents, contextChars);
    }

    /** Candidates per ranking: the {@code limit} of the caller's raw / masked top-K. */
    int topK() {
        return topK;
    }

    /**
     * Whether a capture at {@code emittedText} would record an event: enabled, under the event
     * limit and matching the emitted-text filter. Callers skip the ranking work otherwise.
     */
    boolean wouldCapture(String emittedText) {
        if (!enabled || capturedEvents >= maxEvents) {
            return false;
        }
        String emitted = emittedText == null ? "" : emittedText;
        return emittedContains.isEmpty() || emitted.contains(emittedContains);
    }

    /**
     * Capture and log one step from candidate lists.
     *
     * @param rawIds         raw-row ids by rank (value desc, ties to the lower id; NaN / -inf excluded)
     * @param rawValues      their values
     * @param allowedIds     masked-row ids by rank, allowed tokens only
     * @param allowedValues  their values
     * @param allowedCount   number of tokens the mask allows
     * @param vocabularySize row width
     */
    Snapshot captureAndLog(
            String emittedText,
            int[] rawIds,
            float[] rawValues,
            int[] allowedIds,
            float[] allowedValues,
            int allowedCount,
            int vocabularySize,
            boolean greedy,
            IntFunction<String> tokenRenderer) {
        return log(capture(emittedText, rawIds, rawValues, allowedIds, allowedValues, allowedCount,
                vocabularySize, greedy, tokenRenderer));
    }

    /** Host-row form of the candidate-list {@code captureAndLog} (tests and host-only callers). */
    Snapshot captureAndLog(
            String emittedText,
            float[] rawLogits,
            float[] maskedLogits,
            boolean greedy,
            IntFunction<String> tokenRenderer) {
        return log(capture(emittedText, rawLogits, maskedLogits, greedy, tokenRenderer));
    }

    private static Snapshot log(Snapshot snapshot) {
        if (snapshot != null) {
            log.info("[ConstraintCandidates] event={} greedy={} emitted=\"{}\" "
                            + "rawTop={} allowedTop={} allowed={}/{}",
                    snapshot.event(), snapshot.greedy(), snapshot.emittedTail(),
                    formatCandidates(snapshot.rawTop()),
                    formatCandidates(snapshot.allowedTop()),
                    snapshot.allowedCount(), snapshot.vocabularySize());
        }
        return snapshot;
    }

    /**
     * Snapshot from candidate lists (the device path). The first {@link #topK()} entries of each
     * list are recorded.
     */
    Snapshot capture(
            String emittedText,
            int[] rawIds,
            float[] rawValues,
            int[] allowedIds,
            float[] allowedValues,
            int allowedCount,
            int vocabularySize,
            boolean greedy,
            IntFunction<String> tokenRenderer) {
        if (!wouldCapture(emittedText)) {
            return null;
        }
        if (rawIds == null || rawValues == null || rawIds.length != rawValues.length
                || allowedIds == null || allowedValues == null || allowedIds.length != allowedValues.length) {
            throw new IllegalArgumentException(
                    "Raw and allowed candidate ids and values must be non-null and of equal length");
        }
        if (tokenRenderer == null) {
            throw new IllegalArgumentException("tokenRenderer must not be null");
        }
        int event = ++capturedEvents;
        String emitted = emittedText == null ? "" : emittedText;
        return new Snapshot(
                event,
                greedy,
                escapeTail(emitted, contextChars),
                candidates(rawIds, rawValues, topK, tokenRenderer),
                candidates(allowedIds, allowedValues, topK, tokenRenderer),
                allowedCount,
                vocabularySize);
    }

    /**
     * Host reference over full rows (tests): ranks both rows (value desc, ties to the lower id,
     * NaN and -inf excluded) and counts the masked row's non-NaN, non -inf columns as allowed.
     */
    Snapshot capture(
            String emittedText,
            float[] rawLogits,
            float[] maskedLogits,
            boolean greedy,
            IntFunction<String> tokenRenderer) {
        if (!wouldCapture(emittedText)) {
            return null;
        }
        if (rawLogits == null || maskedLogits == null
                || rawLogits.length != maskedLogits.length) {
            throw new IllegalArgumentException(
                    "Raw and masked logits must be non-null and have equal vocabulary length");
        }
        int[] rawIds = topIds(rawLogits, topK);
        int[] allowedIds = topIds(maskedLogits, topK);
        int allowed = 0;
        for (float value : maskedLogits) {
            if (!Float.isNaN(value) && value > Float.NEGATIVE_INFINITY) {
                allowed++;
            }
        }
        return capture(emittedText, rawIds, valuesOf(rawLogits, rawIds), allowedIds,
                valuesOf(maskedLogits, allowedIds), allowed, rawLogits.length, greedy, tokenRenderer);
    }

    private static List<Candidate> candidates(
            int[] ids, float[] values, int limit, IntFunction<String> tokenRenderer) {
        int size = Math.min(limit, ids.length);
        List<Candidate> result = new ArrayList<>(size);
        for (int index = 0; index < size; index++) {
            result.add(new Candidate(ids[index], values[index], tokenRenderer.apply(ids[index])));
        }
        return List.copyOf(result);
    }

    private static float[] valuesOf(float[] logits, int[] ids) {
        float[] values = new float[ids.length];
        for (int index = 0; index < ids.length; index++) {
            values[index] = logits[ids[index]];
        }
        return values;
    }

    private static int[] topIds(float[] logits, int limit) {
        int size = Math.min(limit, logits.length);
        int[] ids = new int[size];
        float[] scores = new float[size];
        Arrays.fill(ids, -1);
        Arrays.fill(scores, Float.NEGATIVE_INFINITY);

        for (int tokenId = 0; tokenId < logits.length; tokenId++) {
            float score = logits[tokenId];
            if (Float.isNaN(score) || score == Float.NEGATIVE_INFINITY) {
                continue;
            }
            int insertion = size;
            for (int index = 0; index < size; index++) {
                if (ids[index] < 0 || score > scores[index]
                        || (score == scores[index] && tokenId < ids[index])) {
                    insertion = index;
                    break;
                }
            }
            if (insertion >= size) {
                continue;
            }
            for (int index = size - 1; index > insertion; index--) {
                ids[index] = ids[index - 1];
                scores[index] = scores[index - 1];
            }
            ids[insertion] = tokenId;
            scores[insertion] = score;
        }
        int filled = 0;
        while (filled < size && ids[filled] >= 0) {
            filled++;
        }
        return Arrays.copyOf(ids, filled);
    }

    private static String formatCandidates(List<Candidate> candidates) {
        StringBuilder value = new StringBuilder("[");
        for (int index = 0; index < candidates.size(); index++) {
            if (index > 0) {
                value.append(", ");
            }
            Candidate candidate = candidates.get(index);
            value.append("{id=").append(candidate.tokenId())
                    .append(", logit=").append(candidate.logit())
                    .append(", text=\"").append(escapeTail(candidate.text(), 160))
                    .append("\"}");
        }
        return value.append(']').toString();
    }

    private static String escapeTail(String value, int maxChars) {
        String escaped = value == null ? "" : value
                .replace("\\", "\\\\")
                .replace("\r", "\\r")
                .replace("\n", "\\n")
                .replace("\t", "\\t")
                .replace("\"", "\\\"");
        return escaped.length() <= maxChars
                ? escaped : "…" + escaped.substring(escaped.length() - maxChars);
    }

    private static int bounded(int value, int minimum, int maximum) {
        return Math.max(minimum, Math.min(maximum, value));
    }

    static final class Candidate {
        private final int tokenId;
        private final float logit;
        private final String text;

        Candidate(int tokenId, float logit, String text) {
            this.tokenId = tokenId;
            this.logit = logit;
            this.text = text;
        }

        int tokenId() {
            return tokenId;
        }

        float logit() {
            return logit;
        }

        String text() {
            return text;
        }
    }

    static final class Snapshot {
        private final int event;
        private final boolean greedy;
        private final String emittedTail;
        private final List<Candidate> rawTop;
        private final List<Candidate> allowedTop;
        private final int allowedCount;
        private final int vocabularySize;

        Snapshot(
                int event,
                boolean greedy,
                String emittedTail,
                List<Candidate> rawTop,
                List<Candidate> allowedTop,
                int allowedCount,
                int vocabularySize) {
            this.event = event;
            this.greedy = greedy;
            this.emittedTail = emittedTail;
            this.rawTop = rawTop;
            this.allowedTop = allowedTop;
            this.allowedCount = allowedCount;
            this.vocabularySize = vocabularySize;
        }

        int event() {
            return event;
        }

        boolean greedy() {
            return greedy;
        }

        String emittedTail() {
            return emittedTail;
        }

        List<Candidate> rawTop() {
            return rawTop;
        }

        List<Candidate> allowedTop() {
            return allowedTop;
        }

        /** Number of tokens the step's mask allows. */
        int allowedCount() {
            return allowedCount;
        }

        int vocabularySize() {
            return vocabularySize;
        }
    }
}
