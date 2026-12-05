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

package org.eclipse.deeplearning4j.vlm.model;

import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.internal.Variable;

import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Finds, in a decoder graph, the variable that holds the logits of EVERY position a pass feeds, for a decoder whose
 * declared logits output keeps only the last position.
 *
 * <p>A speculative verify pass feeds {@code [recorded token, d_0 .. d_{K-1}]} and compares the model's own token after
 * each of those {@code K + 1} rows with the drafts, so it needs one logits row per fed position:
 * {@code [batch, rows, vocab]}. A decoder exported for plain generation often declares as its logits output only
 * the last row, and produces it by slicing the head's output: {@code logits = slice(lm_logits, last position)}. The
 * variable ahead of that slice has every row, and a pass can request it by name instead of the declared output
 * (a graph executes only what its requested outputs need, so the slice is skipped).</p>
 *
 * <p>The walk starts at the declared output and climbs through ops that only change layout or element type
 * ({@code squeeze}, {@code reshape}, {@code expand_dims}, {@code identity}, {@code cast}) until it reaches an op that
 * selects positions ({@code slice}, {@code strided_slice}, {@code gather}, {@code gather_nd}); the answer is that
 * op's data input. Anything else on the way (a matmul, an add, ...) means the output is computed, not selected: a
 * head applied to hidden states that were already cut to the last position leaves no full-sequence logits anywhere
 * in the graph, and the answer is {@code null}.</p>
 *
 * <p>The graph carries no static extents (the sequence axis is dynamic), so the walk establishes only that the
 * variable is what the declared output was selected from. The caller still checks that a pass's result really is
 * {@code [batch, rows, vocab]}.</p>
 */
public final class DecoderLogitsLocator {

    /** Ops that pick positions out of their first input: that input holds every position the output keeps some of. */
    private static final Set<String> SELECTING_OPS = Set.of("slice", "strided_slice", "gather", "gather_nd");

    /** Ops that carry every element of their first input through, changing only its layout or element type. */
    private static final Set<String> LAYOUT_OPS = Set.of("squeeze", "reshape", "expand_dims", "identity", "cast");

    private DecoderLogitsLocator() {
    }

    /**
     * The name of the variable the declared logits output was selected from, or {@code null} when it was not
     * selected from one (the graph has no logits of every position to verify against).
     *
     * @param decoder           the decoder graph
     * @param logitsOutputName  the declared logits output
     * @return the pre-selection logits variable, or {@code null}
     */
    public static String findFullSequenceLogitsName(SameDiff decoder, String logitsOutputName) {
        if (decoder == null || logitsOutputName == null) {
            return null;
        }
        Set<String> visited = new HashSet<>();
        String current = logitsOutputName;
        while (visited.add(current)) {
            SameDiffOp producer = producerOf(decoder, current);
            if (producer == null) {
                return null;
            }
            List<String> inputs = producer.getInputsToOp();
            if (inputs == null || inputs.isEmpty()) {
                return null;
            }
            String type = producer.getOp().opName();
            if (SELECTING_OPS.contains(type)) {
                String preSelection = inputs.get(0);
                // computed by an op, not a placeholder, constant or parameter: those hold no logits
                return producerOf(decoder, preSelection) != null ? preSelection : null;
            }
            if (!LAYOUT_OPS.contains(type)) {
                return null;
            }
            current = inputs.get(0);
        }
        return null;
    }

    /** The op that computes {@code variableName}, or {@code null} for a placeholder, constant or unknown name. */
    private static SameDiffOp producerOf(SameDiff decoder, String variableName) {
        Variable variable = decoder.getVariables().get(variableName);
        if (variable == null || variable.getOutputOfOp() == null) {
            return null;
        }
        SameDiffOp op = decoder.getOps().get(variable.getOutputOfOp());
        return op != null && op.getOp() != null ? op : null;
    }
}
