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

import java.util.Arrays;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.function.IntFunction;

/**
 * A per-constraint-state cache of the piece-level allowed-token set: for one
 * (constraint, emittedText, vocabSize) state, which token ids extend the emitted text.
 *
 * <h2>Cache key</h2>
 * <p>The key is the constraint INSTANCE (identity), the emitted text and the vocabulary width.
 * The constraint identity matters: {@link ConstraintMasker#enforceOutputBlockBudget} replaces the
 * active constraint with a narrowed one over the same emitted text, and one cache may be shared
 * by maskers over different constraints - a text-only key would serve the stale set of another
 * automaton. Tokens whose decoded piece is {@code null} or empty are never allowed (they cannot
 * advance any text-based constraint).</p>
 *
 * <h2>Cache sizing and eviction</h2>
 * <p>The cache is capped at {@value #MAX_ENTRIES} entries. When the cap is reached the
 * entire map is cleared (simple "clear on full" policy: text grows monotonically during a
 * single generation pass, so re-hits after a clear are unlikely).</p>
 *
 * <h2>Thread safety and prefetch</h2>
 * <p>Thread-safe. {@link #prefetch} computes the set of the NEXT state on a shared daemon thread
 * while the device runs the next forward pass; {@link #getAllowedTokens} joins a pending prefetch
 * of the same key instead of recomputing it. The constraint must be pure (it is only read) and
 * the piece lookup must be safe to call from another thread (for example a
 * {@link ConstraintPieceTable}).</p>
 *
 * @author Eclipse Deeplearning4j Contributors
 */
public class ConstraintVocabCache {

    /** Maximum number of state keys stored before the cache is cleared. */
    static final int MAX_ENTRIES = 512;

    /** One daemon thread for every cache: prefetch work is host-only and off the decode thread. */
    private static final class PrefetchExecutor {
        static final ExecutorService INSTANCE = Executors.newSingleThreadExecutor(runnable -> {
            Thread thread = new Thread(runnable, "constraint-vocab-prefetch");
            thread.setDaemon(true);
            return thread;
        });
    }

    /** Allowed set of one state: a dense flag per id plus the ascending allowed ids. */
    static final class Entry {
        final boolean[] allowed;
        final int[] allowedIds;

        Entry(boolean[] allowed, int[] allowedIds) {
            this.allowed = allowed;
            this.allowedIds = allowedIds;
        }
    }

    private static final class Key {
        private final TextConstraint constraint;
        private final String emittedText;
        private final int vocabSize;
        private final int hash;

        Key(TextConstraint constraint, String emittedText, int vocabSize) {
            this.constraint = constraint;
            this.emittedText = emittedText == null ? "" : emittedText;
            this.vocabSize = vocabSize;
            this.hash = (System.identityHashCode(constraint) * 31 + this.emittedText.hashCode()) * 31 + vocabSize;
        }

        @Override
        public boolean equals(Object other) {
            if (this == other) {
                return true;
            }
            if (!(other instanceof Key)) {
                return false;
            }
            Key key = (Key) other;
            return constraint == key.constraint && vocabSize == key.vocabSize
                    && emittedText.equals(key.emittedText);
        }

        @Override
        public int hashCode() {
            return hash;
        }
    }

    private final ConcurrentHashMap<Key, CompletableFuture<Entry>> cache = new ConcurrentHashMap<>();

    /**
     * Returns a boolean array of length {@code vocabSize} where {@code result[id] == true}
     * means token {@code id} is an allowed continuation given {@code emittedText} under
     * {@code constraint}. Cached per (constraint, emittedText, vocabSize); callers must
     * <em>not</em> mutate the returned array.
     *
     * @param constraint  the active constraint; must be stateless / pure
     * @param emittedText the text generated so far
     * @param vocabSize   total vocabulary size
     * @param idToPiece   function mapping token ID to its decoded piece; may return
     *                    {@code null} for out-of-vocabulary or special tokens
     * @return the allowed-token flags (do not mutate)
     */
    public boolean[] getAllowedTokens(
            TextConstraint constraint,
            String emittedText,
            int vocabSize,
            IntFunction<String> idToPiece) {
        return entry(constraint, emittedText, vocabSize, idToPiece).allowed;
    }

    /**
     * The ids {@link #getAllowedTokens} allows, ascending - lets a caller visit only the allowed
     * ids instead of the whole vocabulary. Callers must not mutate the returned array.
     */
    public int[] getAllowedTokenIds(
            TextConstraint constraint,
            String emittedText,
            int vocabSize,
            IntFunction<String> idToPiece) {
        return entry(constraint, emittedText, vocabSize, idToPiece).allowedIds;
    }

    /**
     * Start computing the allowed set of a state on the shared prefetch thread, unless it is
     * cached or already pending. Returns immediately.
     */
    public void prefetch(
            TextConstraint constraint,
            String emittedText,
            int vocabSize,
            IntFunction<String> idToPiece) {
        validate(constraint, vocabSize, idToPiece);
        Key key = new Key(constraint, emittedText, vocabSize);
        if (cache.containsKey(key)) {
            return;
        }
        evictIfFull();
        CompletableFuture<Entry> pending = new CompletableFuture<>();
        if (cache.putIfAbsent(key, pending) != null) {
            return;
        }
        try {
            PrefetchExecutor.INSTANCE.execute(() -> complete(pending, key, idToPiece));
        } catch (RuntimeException rejected) {
            // The executor refused the task: compute on the caller's next lookup instead.
            cache.remove(key, pending);
        }
    }

    Entry entry(TextConstraint constraint, String emittedText, int vocabSize, IntFunction<String> idToPiece) {
        validate(constraint, vocabSize, idToPiece);
        Key key = new Key(constraint, emittedText, vocabSize);
        CompletableFuture<Entry> existing = cache.get(key);
        if (existing == null) {
            evictIfFull();
            CompletableFuture<Entry> created = new CompletableFuture<>();
            existing = cache.putIfAbsent(key, created);
            if (existing == null) {
                complete(created, key, idToPiece);
                existing = created;
            }
        }
        try {
            return existing.join();
        } catch (CompletionException failure) {
            cache.remove(key, existing);
            Throwable cause = failure.getCause() != null ? failure.getCause() : failure;
            if (cause instanceof RuntimeException) {
                throw (RuntimeException) cause;
            }
            if (cause instanceof Error) {
                throw (Error) cause;
            }
            throw new IllegalStateException("constraint vocabulary scan failed", cause);
        }
    }

    private static void validate(TextConstraint constraint, int vocabSize, IntFunction<String> idToPiece) {
        if (constraint == null) {
            throw new IllegalArgumentException("constraint must not be null");
        }
        if (vocabSize < 0) {
            throw new IllegalArgumentException("vocabSize must be >= 0; got: " + vocabSize);
        }
        if (idToPiece == null) {
            throw new IllegalArgumentException("idToPiece must not be null");
        }
    }

    private void evictIfFull() {
        if (cache.size() >= MAX_ENTRIES) {
            cache.clear();
        }
    }

    private static void complete(CompletableFuture<Entry> target, Key key, IntFunction<String> idToPiece) {
        try {
            target.complete(computeAllowedTokens(key.constraint, key.emittedText, key.vocabSize, idToPiece));
        } catch (Throwable failure) {
            target.completeExceptionally(failure);
        }
    }

    /**
     * Computes the allowed set from scratch for the given state. When {@code idToPiece} is a
     * {@link ConstraintPieceTable} matching {@code vocabSize}, walks its lazily constructed
     * codepoint prefix trie and prunes dead subtrees via {@link TextConstraint#canPrunePrefix}.
     */
    private static Entry computeAllowedTokens(
            TextConstraint constraint,
            String emittedText,
            int vocabSize,
            IntFunction<String> idToPiece) {
        if (idToPiece instanceof ConstraintPieceTable) {
            ConstraintPieceTable table = (ConstraintPieceTable) idToPiece;
            if (table.vocabSize() == vocabSize) {
                return computeAllowedTokensWithTrie(constraint, emittedText, vocabSize, table.getPrefixTrie());
            }
        }
        return computeAllowedTokensLinear(constraint, emittedText, vocabSize, idToPiece);
    }

    static Entry computeAllowedTokensLinear(
            TextConstraint constraint,
            String emittedText,
            int vocabSize,
            IntFunction<String> idToPiece) {
        boolean[] allowed = new boolean[vocabSize];
        int[] ids = new int[Math.min(vocabSize, 64)];
        int count = 0;
        for (int id = 0; id < vocabSize; id++) {
            String piece = idToPiece.apply(id);
            if (piece != null && !piece.isEmpty() && constraint.canExtend(emittedText, piece)) {
                allowed[id] = true;
                if (count == ids.length) {
                    ids = Arrays.copyOf(ids, Math.min(vocabSize, Math.max(1, count * 2)));
                }
                ids[count++] = id;
            }
        }
        return new Entry(allowed, count == ids.length ? ids : Arrays.copyOf(ids, count));
    }

    private static Entry computeAllowedTokensWithTrie(
            TextConstraint constraint,
            String emittedText,
            int vocabSize,
            ConstraintPieceTable.PrefixTrie trie) {
        boolean[] allowed = new boolean[vocabSize];
        int[] ids = new int[Math.min(vocabSize, 64)];
        int[] countHolder = new int[]{0};
        int[][] idsHolder = new int[][]{ids};
        visitTrieChildren(constraint, emittedText, vocabSize, trie.root, allowed, idsHolder, countHolder);
        int count = countHolder[0];
        int[] resultIds = count == idsHolder[0].length ? idsHolder[0] : Arrays.copyOf(idsHolder[0], count);
        Arrays.sort(resultIds);
        return new Entry(allowed, resultIds);
    }

    private static void visitTrieChildren(
            TextConstraint constraint,
            String emittedText,
            int vocabSize,
            ConstraintPieceTable.PrefixTrie.Node parent,
            boolean[] allowed,
            int[][] idsHolder,
            int[] countHolder) {
        for (ConstraintPieceTable.PrefixTrie.Node child : parent.children) {
            if (child.children.length == 0) {
                if (child.tokenIds != null && constraint.canExtend(emittedText, child.prefix)) {
                    recordAllowed(child.tokenIds, vocabSize, allowed, idsHolder, countHolder);
                }
                continue;
            }
            if (constraint.canPrunePrefix(emittedText, child.prefix)) {
                continue;
            }
            if (child.tokenIds != null && constraint.canExtend(emittedText, child.prefix)) {
                recordAllowed(child.tokenIds, vocabSize, allowed, idsHolder, countHolder);
            }
            visitTrieChildren(constraint, emittedText, vocabSize, child, allowed, idsHolder, countHolder);
        }
    }

    private static void recordAllowed(
            int[] tokenIds,
            int vocabSize,
            boolean[] allowed,
            int[][] idsHolder,
            int[] countHolder) {
        int count = countHolder[0];
        int[] ids = idsHolder[0];
        for (int id : tokenIds) {
            if (!allowed[id]) {
                allowed[id] = true;
                if (count == ids.length) {
                    ids = Arrays.copyOf(ids, Math.min(vocabSize, Math.max(1, count * 2)));
                }
                ids[count++] = id;
            }
        }
        idsHolder[0] = ids;
        countHolder[0] = count;
    }

    /**
     * Clears all cached entries. Useful for resetting between generation calls.
     */
    public void clear() {
        cache.clear();
    }

    /**
     * Returns the current number of entries held in the cache (pending prefetches included).
     *
     * @return cache size
     */
    public int size() {
        return cache.size();
    }
}
