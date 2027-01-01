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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.function.IntFunction;

/**
 * Immutable token-id to decoded-piece table of one tokenizer over a logits vocabulary width,
 * resolved once and shared by every constrained decode step. Piece lookup through a tokenizer
 * (vocabulary lookup with a one-token decode fallback for added / special tokens) is the
 * dominant host cost of a vocabulary-wide constraint scan; with the table each scan is a plain
 * array read, and the table is safe to read from the background prefetch thread.
 *
 * <p>On the first full-vocabulary constraint scan, {@link #getPrefixTrie()} lazily builds a
 * compact radix-compressed codepoint prefix trie (porting llama.cpp PR #36319) so prefix-monotone
 * constraints prune dead vocabulary subtrees in O(visited nodes) instead of O(vocabSize).</p>
 */
public final class ConstraintPieceTable implements IntFunction<String> {

    private final Object source;
    private final String[] pieces;
    private volatile PrefixTrie prefixTrie;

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

    /**
     * Lazily builds and returns the immutable radix-compressed codepoint prefix trie over all
     * non-empty decoded pieces in this table. Safe for concurrent callers.
     */
    public PrefixTrie getPrefixTrie() {
        PrefixTrie trie = prefixTrie;
        if (trie == null) {
            synchronized (this) {
                trie = prefixTrie;
                if (trie == null) {
                    trie = PrefixTrie.build(pieces);
                    prefixTrie = trie;
                }
            }
        }
        return trie;
    }

    /**
     * Compact, immutable radix-compressed codepoint prefix trie over vocabulary pieces.
     * Edge labels never split UTF-16 surrogate pairs.
     */
    public static final class PrefixTrie {

        private static final Node[] EMPTY_CHILDREN = new Node[0];

        static final class Node {
            final String prefix;
            final int[] tokenIds;
            final Node[] children;

            Node(String prefix, int[] tokenIds, Node[] children) {
                this.prefix = prefix;
                this.tokenIds = tokenIds;
                this.children = children;
            }
        }

        final Node root;
        private final int nodeCount;
        private final int vocabSize;

        private PrefixTrie(Node root, int nodeCount, int vocabSize) {
            this.root = root;
            this.nodeCount = nodeCount;
            this.vocabSize = vocabSize;
        }

        public int nodeCount() {
            return nodeCount;
        }

        public int vocabSize() {
            return vocabSize;
        }

        static PrefixTrie build(String[] pieces) {
            int nonEmpty = 0;
            for (String p : pieces) {
                if (p != null && !p.isEmpty()) {
                    nonEmpty++;
                }
            }
            Integer[] sorted = new Integer[nonEmpty];
            int idx = 0;
            for (int id = 0; id < pieces.length; id++) {
                String p = pieces[id];
                if (p != null && !p.isEmpty()) {
                    sorted[idx++] = id;
                }
            }
            Arrays.sort(sorted, Comparator.comparing((Integer id) -> pieces[id]).thenComparingInt(Integer::intValue));
            int[] ids = new int[nonEmpty];
            for (int i = 0; i < nonEmpty; i++) {
                ids[i] = sorted[i];
            }
            int[] counter = new int[]{0};
            Node root = buildNode(pieces, ids, 0, nonEmpty, 0, "", counter);
            return new PrefixTrie(root, counter[0], pieces.length);
        }

        private static Node buildNode(String[] pieces, int[] ids, int lo, int hi,
                                      int depth, String prefix, int[] counter) {
            counter[0]++;
            int termEnd = lo;
            while (termEnd < hi && pieces[ids[termEnd]].length() == depth) {
                termEnd++;
            }
            int[] tokenIds = null;
            if (termEnd > lo) {
                tokenIds = Arrays.copyOfRange(ids, lo, termEnd);
            }
            if (termEnd >= hi) {
                return new Node(prefix, tokenIds, EMPTY_CHILDREN);
            }

            List<Node> childList = new ArrayList<>();
            int cur = termEnd;
            while (cur < hi) {
                int cp = pieces[ids[cur]].codePointAt(depth);
                int gEnd = cur + 1;
                while (gEnd < hi && pieces[ids[gEnd]].codePointAt(depth) == cp) {
                    gEnd++;
                }
                String first = pieces[ids[cur]];
                String last = pieces[ids[gEnd - 1]];
                int lcp = commonPrefixLength(first, last, depth);
                String childPrefix = first.substring(0, lcp);
                childList.add(buildNode(pieces, ids, cur, gEnd, lcp, childPrefix, counter));
                cur = gEnd;
            }
            return new Node(prefix, tokenIds, childList.toArray(EMPTY_CHILDREN));
        }

        private static int commonPrefixLength(String a, String b, int start) {
            int max = Math.min(a.length(), b.length());
            int i = start;
            while (i < max && a.charAt(i) == b.charAt(i)) {
                i++;
            }
            // Never split a UTF-16 surrogate pair across a trie edge.
            if (i > start && Character.isHighSurrogate(a.charAt(i - 1))) {
                i--;
            }
            return i;
        }
    }
}
