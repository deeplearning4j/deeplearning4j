/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.llm.generation.batch;

import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.List;

/**
 * Sliding suffix holdback filter for real-time SSE token streaming with stop sequences.
 *
 * <p>Holds back at most {@code maxStopLength - 1} trailing characters so a partial stop string
 * spanning multiple BPE tokens is never leaked to a streaming client. When a stop sequence
 * matches, returns only the text strictly preceding the earliest stop sequence and transitions
 * to {@link #isStopped()}.</p>
 */
public final class StreamingStopFilter {

    private final List<String> stopSequences;
    private final int maxHoldbackChars;
    private final StringBuilder pending = new StringBuilder();
    private boolean stopped;
    private String matchedStopSequence;

    public StreamingStopFilter(Collection<String> stopSequences) {
        if (stopSequences == null || stopSequences.isEmpty()) {
            this.stopSequences = Collections.emptyList();
            this.maxHoldbackChars = 0;
            return;
        }
        List<String> cleaned = new ArrayList<>();
        int maxLen = 0;
        for (String s : stopSequences) {
            if (s != null && !s.isEmpty()) {
                cleaned.add(s);
                if (s.length() > maxLen) {
                    maxLen = s.length();
                }
            }
        }
        this.stopSequences = Collections.unmodifiableList(cleaned);
        this.maxHoldbackChars = Math.max(0, maxLen - 1);
    }

    public boolean hasStopSequences() {
        return !stopSequences.isEmpty();
    }

    public boolean isStopped() {
        return stopped;
    }

    public String getMatchedStopSequence() {
        return matchedStopSequence;
    }

    /**
     * Append a newly decoded token delta and return the guaranteed-safe prefix that cannot
     * be part of any configured stop sequence.
     */
    public String push(String delta) {
        if (stopped || delta == null || delta.isEmpty()) {
            return "";
        }
        if (stopSequences.isEmpty()) {
            return delta;
        }
        pending.append(delta);
        String buf = pending.toString();

        int earliestIdx = -1;
        String earliestStop = null;
        for (String stop : stopSequences) {
            int idx = buf.indexOf(stop);
            if (idx >= 0 && (earliestIdx < 0 || idx < earliestIdx)) {
                earliestIdx = idx;
                earliestStop = stop;
            }
        }
        if (earliestIdx >= 0) {
            stopped = true;
            matchedStopSequence = earliestStop;
            pending.setLength(0);
            return earliestIdx == 0 ? "" : buf.substring(0, earliestIdx);
        }

        int safeLen = buf.length() - maxHoldbackChars;
        if (safeLen <= 0) {
            return "";
        }
        // Only hold back the longest trailing suffix that is actually a prefix of some stop sequence.
        int actualHoldback = longestMatchingStopPrefixSuffix(buf);
        int emitLen = buf.length() - actualHoldback;
        if (emitLen <= 0) {
            return "";
        }
        String emit = buf.substring(0, emitLen);
        pending.delete(0, emitLen);
        return emit;
    }

    /** Flush any buffered trailing characters on normal (non-stopped) stream completion. */
    public String flush() {
        if (stopped || pending.length() == 0) {
            return "";
        }
        String rest = pending.toString();
        pending.setLength(0);
        return rest;
    }

    private int longestMatchingStopPrefixSuffix(String buf) {
        int maxPossible = Math.min(buf.length(), maxHoldbackChars);
        for (int len = maxPossible; len >= 1; len--) {
            String suffix = buf.substring(buf.length() - len);
            for (String stop : stopSequences) {
                if (stop.length() > len && stop.startsWith(suffix)) {
                    return len;
                }
            }
        }
        return 0;
    }
}
