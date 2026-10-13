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

package org.eclipse.deeplearning4j.llm.generation;

import java.util.List;
import java.util.function.IntUnaryOperator;

/**
 * The ONE token-level stop-sequence matcher of the Java decode loops ({@code TextGenerator}
 * single-sequence and batch generation, {@code GenerationPipeline}): a token history matches when
 * it ENDS with one of the configured stop sequences, compared id by id. {@code null} and empty
 * sequences never match (an empty sequence would otherwise end every history).
 */
public final class StopSequenceMatcher {

    private StopSequenceMatcher() {
    }

    /** True when {@code tokens} ends with any of {@code stopSequences}. */
    public static boolean endsWithAny(List<Integer> tokens, List<int[]> stopSequences) {
        return tokens != null && endsWithAny(tokens.size(), tokens::get, stopSequences);
    }

    /** True when {@code tokens} ends with any of {@code stopSequences}. */
    public static boolean endsWithAny(int[] tokens, List<int[]> stopSequences) {
        return tokens != null && endsWithAny(tokens.length, i -> tokens[i], stopSequences);
    }

    /**
     * The longest configured stop sequence: a history only needs its last {@code longest - 1}
     * tokens before the newest one to decide a match.
     */
    public static int longest(List<int[]> stopSequences) {
        int longest = 0;
        if (stopSequences != null) {
            for (int[] sequence : stopSequences) {
                if (sequence != null) longest = Math.max(longest, sequence.length);
            }
        }
        return longest;
    }

    private static boolean endsWithAny(int size, IntUnaryOperator tokenAt, List<int[]> stopSequences) {
        if (stopSequences == null) {
            return false;
        }
        for (int[] sequence : stopSequences) {
            if (sequence == null || sequence.length == 0 || sequence.length > size) continue;
            final int start = size - sequence.length;
            boolean matches = true;
            for (int i = 0; i < sequence.length; i++) {
                if (tokenAt.applyAsInt(start + i) != sequence[i]) {
                    matches = false;
                    break;
                }
            }
            if (matches) return true;
        }
        return false;
    }
}
