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

package org.eclipse.deeplearning4j.llm.generation.constraint;

import java.util.function.IntFunction;

/**
 * Immutable token-id to decoded-piece table of one tokenizer over a logits vocabulary width,
 * resolved once and shared by every constrained decode step. Piece lookup through a tokenizer
 * (vocabulary lookup with a one-token decode fallback for added / special tokens) is the
 * dominant host cost of a vocabulary-wide constraint scan; with the table each scan is a plain
 * array read, and the table is safe to read from the background prefetch thread.
 */
public final class ConstraintPieceTable implements IntFunction<String> {

    private final Object source;
    private final String[] pieces;

    private ConstraintPieceTable(Object source, String[] pieces) {
        this.source = source;
        this.pieces = pieces;
    }

    /**
     * Resolve every id in {@code [0, vocabSize)} once.
     *
     * @param source    identity of the tokenizer the pieces come from ({@link #isFor})
     * @param vocabSize logits vocabulary width (may exceed the tokenizer's own vocabulary; the
     *                  lookup decides what such ids map to)
     * @param pieceOf   token id to decoded piece; may return null
     */
    public static ConstraintPieceTable build(Object source, int vocabSize, IntFunction<String> pieceOf) {
        if (vocabSize <= 0) {
            throw new IllegalArgumentException("vocabSize must be positive; got: " + vocabSize);
        }
        if (pieceOf == null) {
            throw new IllegalArgumentException("pieceOf must not be null");
        }
        String[] pieces = new String[vocabSize];
        for (int id = 0; id < vocabSize; id++) {
            pieces[id] = pieceOf.apply(id);
        }
        return new ConstraintPieceTable(source, pieces);
    }

    /** Whether this table was built from {@code source} over exactly {@code vocabSize} ids. */
    public boolean isFor(Object source, int vocabSize) {
        return this.source == source && pieces.length == vocabSize;
    }

    /** The decoded piece of {@code id}; null for ids outside the table or without a piece. */
    @Override
    public String apply(int id) {
        return id >= 0 && id < pieces.length ? pieces[id] : null;
    }

    /** Number of ids the table covers. */
    public int vocabSize() {
        return pieces.length;
    }
}
