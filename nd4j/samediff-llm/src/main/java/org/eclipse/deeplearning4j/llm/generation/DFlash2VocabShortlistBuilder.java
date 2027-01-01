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

import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.eclipse.deeplearning4j.llm.tokenizer.TokenizerFactory;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Deterministic, weight-free frequency-calibrated vocabulary shortlist builder for DFlash2 / MTP
 * draft LM-heads (adapted from {@code mavizao/napkin} {@code selecao_cabeca_draft_395.py}).
 *
 * <p>Operates strictly on a {@link Tokenizer} (or pre-tokenized ID streams) and a calibration
 * corpus — never opening model weights — and produces a deterministic, frequency-ranked subset of
 * vocabulary IDs (default capacity {@code 65,536}) that plugs directly into
 * {@link DFlash2SessionState#applyVocabShortlist(org.nd4j.autodiff.samediff.SameDiff, long[])}
 * or {@code -Dnd4j.dflash2.vocabShortlistPath=/path/to/ids.i32le}.</p>
 *
 * <p>Binary persistence uses the NAPKIN-compatible {@code ids.i32le} format (packed little-endian
 * 32-bit signed integers, {@code 4 * capacity} bytes) alongside optional newline-delimited
 * {@code .txt} files and SHA-256 fingerprints.</p>
 */
public final class DFlash2VocabShortlistBuilder {

    public static final int DEFAULT_CAPACITY = 65536;

    /** Result of a shortlist calibration run. */
    public static final class ShortlistResult {
        private final long[] vocabIds;
        private final int vocabSize;
        private final int observedUniqueTokens;
        private final int structuralBackfillCount;
        private final long totalTokensCounted;
        private final String sha256;

        ShortlistResult(long[] vocabIds,
                        int vocabSize,
                        int observedUniqueTokens,
                        int structuralBackfillCount,
                        long totalTokensCounted,
                        String sha256) {
            this.vocabIds = vocabIds;
            this.vocabSize = vocabSize;
            this.observedUniqueTokens = observedUniqueTokens;
            this.structuralBackfillCount = structuralBackfillCount;
            this.totalTokensCounted = totalTokensCounted;
            this.sha256 = sha256;
        }

        public long[] getVocabIds() {
            return Arrays.copyOf(vocabIds, vocabIds.length);
        }

        public int size() {
            return vocabIds.length;
        }

        public int getVocabSize() {
            return vocabSize;
        }

        public int getObservedUniqueTokens() {
            return observedUniqueTokens;
        }

        public int getStructuralBackfillCount() {
            return structuralBackfillCount;
        }

        public long getTotalTokensCounted() {
            return totalTokensCounted;
        }

        public String getSha256() {
            return sha256;
        }
    }

    private final int vocabSize;
    private final long[] counts;
    private final Set<Integer> pinnedSpecialIds = new HashSet<>();
    private long totalTokensCounted = 0L;

    public DFlash2VocabShortlistBuilder(int vocabSize) {
        if (vocabSize <= 0) {
            throw new IllegalArgumentException("vocabSize must be positive, got: " + vocabSize);
        }
        this.vocabSize = vocabSize;
        this.counts = new long[vocabSize];
    }

    /** Pin special token IDs (e.g. BOS/EOS/tool markers) so they are always retained in the shortlist. */
    public DFlash2VocabShortlistBuilder pinTokenId(int tokenId) {
        if (tokenId >= 0 && tokenId < vocabSize) {
            pinnedSpecialIds.add(tokenId);
        }
        return this;
    }

    public DFlash2VocabShortlistBuilder pinTokenIds(Collection<Integer> tokenIds) {
        if (tokenIds != null) {
            for (Integer id : tokenIds) {
                if (id != null) pinTokenId(id);
            }
        }
        return this;
    }

    /** Pin BOS and EOS token IDs reported by a {@link Tokenizer}. */
    public DFlash2VocabShortlistBuilder pinTokenizerSpecials(Tokenizer tokenizer) {
        if (tokenizer != null) {
            pinTokenId(tokenizer.getBosTokenId());
            pinTokenId(tokenizer.getEosTokenId());
        }
        return this;
    }

    /** Observe raw token IDs with uniform weight 1. */
    public DFlash2VocabShortlistBuilder observeIds(int[] ids) {
        return observeIds(ids, 1L);
    }

    /** Observe raw token IDs with an explicit positive stratum weight. */
    public DFlash2VocabShortlistBuilder observeIds(int[] ids, long weight) {
        if (ids == null || weight <= 0L) return this;
        for (int id : ids) {
            if (id >= 0 && id < vocabSize) {
                counts[id] += weight;
                totalTokensCounted++;
            }
        }
        return this;
    }

    /** Encode and observe a collection of calibration texts via a {@link Tokenizer}. */
    public DFlash2VocabShortlistBuilder observeTexts(Tokenizer tokenizer, Collection<String> texts) {
        return observeTexts(tokenizer, texts, 1L, Integer.MAX_VALUE);
    }

    /**
     * Encode and observe a stratum of texts with optional document cap and weight so multi-domain
     * calibration corpora (e.g. code, JSON, prose, chat) stay balanced.
     */
    public DFlash2VocabShortlistBuilder observeTexts(Tokenizer tokenizer,
                                                    Collection<String> texts,
                                                    long stratumWeight,
                                                    int maxDocs) {
        if (tokenizer == null || texts == null || stratumWeight <= 0L || maxDocs <= 0) {
            return this;
        }
        pinTokenizerSpecials(tokenizer);
        int seen = 0;
        for (String text : texts) {
            if (seen >= maxDocs) break;
            if (text == null || text.isEmpty()) continue;
            Encoding enc = tokenizer.encode(text, false);
            if (enc != null && enc.getIds() != null) {
                observeIds(enc.getIds(), stratumWeight);
            }
            seen++;
        }
        return this;
    }

    /**
     * Observe a stratified corpus map ({@code stratumName -> texts}), capping each stratum to
     * {@code maxDocsPerStratum} documents with equal per-stratum weight.
     */
    public DFlash2VocabShortlistBuilder observeStratifiedCorpus(Tokenizer tokenizer,
                                                               Map<String, ? extends Collection<String>> strata,
                                                               int maxDocsPerStratum) {
        if (tokenizer == null || strata == null) return this;
        pinTokenizerSpecials(tokenizer);
        List<String> keys = new ArrayList<>(strata.keySet());
        Collections.sort(keys);
        for (String stratum : keys) {
            observeTexts(tokenizer, strata.get(stratum), 1L, maxDocsPerStratum);
        }
        return this;
    }

    /**
     * Build the deterministic shortlist of {@code capacity} unique vocabulary IDs.
     *
     * <p>Order is strictly deterministic: pinned special IDs first (ascending ID), then observed
     * tokens sorted by frequency descending with token ID ascending on ties, and finally (when
     * {@code allowStructuralBackfill} is true) lowest unseen IDs {@code 0..vocabSize-1} to reach
     * exact {@code capacity}. When {@code allowStructuralBackfill} is false and fewer than
     * {@code capacity} unique tokens were observed, throws {@link IllegalStateException}
     * (fail-loud contract matching NAPKIN's {@code --reserva-estrutural}).</p>
     */
    public ShortlistResult build(int capacity, boolean allowStructuralBackfill) {
        if (capacity <= 0 || capacity > vocabSize) {
            throw new IllegalArgumentException(
                    "capacity must be in [1, " + vocabSize + "], got: " + capacity);
        }

        List<Integer> pinned = new ArrayList<>(pinnedSpecialIds);
        Collections.sort(pinned);

        List<Integer> observed = new ArrayList<>();
        int observedUnique = 0;
        for (int id = 0; id < vocabSize; id++) {
            if (counts[id] > 0L) {
                observedUnique++;
                if (!pinnedSpecialIds.contains(id)) {
                    observed.add(id);
                }
            }
        }
        observed.sort((a, b) -> {
            int cmp = Long.compare(counts[b], counts[a]);
            return cmp != 0 ? cmp : Integer.compare(a, b);
        });

        long[] selected = new long[capacity];
        boolean[] used = new boolean[vocabSize];
        int pos = 0;

        for (int id : pinned) {
            if (pos >= capacity) break;
            selected[pos++] = id;
            used[id] = true;
        }
        for (int id : observed) {
            if (pos >= capacity) break;
            selected[pos++] = id;
            used[id] = true;
        }

        int backfill = 0;
        if (pos < capacity) {
            if (!allowStructuralBackfill) {
                throw new IllegalStateException(
                        "Calibration corpus observed only " + pos
                                + " unique tokens (pinned+observed), below requested capacity="
                                + capacity + "; enable allowStructuralBackfill or expand corpus.");
            }
            for (int id = 0; id < vocabSize && pos < capacity; id++) {
                if (!used[id]) {
                    selected[pos++] = id;
                    used[id] = true;
                    backfill++;
                }
            }
        }

        String sha256 = sha256OfInt32Le(selected);
        return new ShortlistResult(selected, vocabSize, observedUnique, backfill, totalTokensCounted, sha256);
    }

    /** Write shortlist in NAPKIN-compatible packed little-endian {@code int32} format ({@code ids.i32le}). */
    public static void writeInt32Le(Path path, long[] vocabIds) throws IOException {
        if (path.getParent() != null) {
            Files.createDirectories(path.getParent());
        }
        byte[] bytes = encodeInt32Le(vocabIds);
        Files.write(path, bytes);
    }

    /** Write shortlist as newline-delimited decimal token IDs ({@code .txt}). */
    public static void writeTextIds(Path path, long[] vocabIds) throws IOException {
        if (path.getParent() != null) {
            Files.createDirectories(path.getParent());
        }
        StringBuilder sb = new StringBuilder(vocabIds.length * 8);
        for (long id : vocabIds) {
            sb.append(id).append('\n');
        }
        Files.writeString(path, sb.toString(), StandardCharsets.UTF_8);
    }

    /**
     * Load a shortlist from either binary {@code .i32le} / {@code .bin} (little-endian int32 array)
     * or newline/comma-delimited text file ({@code .txt}, {@code .csv}, {@code .ids}).
     */
    public static long[] loadIds(Path path) throws IOException {
        if (path == null || !Files.isRegularFile(path)) {
            throw new IOException("Shortlist file does not exist: " + path);
        }
        String name = path.getFileName().toString().toLowerCase();
        if (name.endsWith(".i32le") || name.endsWith(".bin")) {
            byte[] raw = Files.readAllBytes(path);
            if (raw.length == 0 || (raw.length % 4) != 0) {
                throw new IOException("Invalid .i32le shortlist byte length: " + raw.length + " (" + path + ")");
            }
            int n = raw.length / 4;
            ByteBuffer bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
            long[] ids = new long[n];
            for (int i = 0; i < n; i++) {
                int id = bb.getInt();
                if (id < 0) {
                    throw new IOException("Negative token ID " + id + " at index " + i + " in " + path);
                }
                ids[i] = id;
            }
            return ids;
        }
        List<String> lines = Files.readAllLines(path, StandardCharsets.UTF_8);
        List<Long> parsed = new ArrayList<>(lines.size());
        for (String line : lines) {
            String trimmed = line.trim();
            if (trimmed.isEmpty() || trimmed.startsWith("#")) continue;
            for (String tok : trimmed.split("[,\\s]+")) {
                if (tok.isEmpty()) continue;
                long id = Long.parseLong(tok);
                if (id < 0L) {
                    throw new IOException("Negative token ID " + id + " in " + path);
                }
                parsed.add(id);
            }
        }
        long[] ids = new long[parsed.size()];
        for (int i = 0; i < parsed.size(); i++) {
            ids[i] = parsed.get(i);
        }
        return ids;
    }

    public static byte[] encodeInt32Le(long[] vocabIds) {
        ByteBuffer bb = ByteBuffer.allocate(vocabIds.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (long id : vocabIds) {
            if (id < 0 || id > Integer.MAX_VALUE) {
                throw new IllegalArgumentException("Token ID out of int32 range: " + id);
            }
            bb.putInt((int) id);
        }
        return bb.array();
    }

    public static String sha256OfInt32Le(long[] vocabIds) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] digest = md.digest(encodeInt32Le(vocabIds));
            StringBuilder hex = new StringBuilder(digest.length * 2);
            for (byte b : digest) {
                hex.append(String.format("%02x", b & 0xff));
            }
            return hex.toString();
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 unavailable", e);
        }
    }

    /**
     * Standalone CLI entry point:
     * {@code --tokenizer <path> --corpus <fileOrDir> --out <ids.i32le> [--capacity 65536] [--backfill]}
     */
    public static void main(String[] args) throws Exception {
        Map<String, String> flags = new HashMap<>();
        boolean backfill = false;
        for (int i = 0; i < args.length; i++) {
            if ("--backfill".equals(args[i])) {
                backfill = true;
            } else if (args[i].startsWith("--") && i + 1 < args.length) {
                flags.put(args[i], args[++i]);
            }
        }
        String tokPath = flags.get("--tokenizer");
        String corpusPath = flags.get("--corpus");
        String outPath = flags.get("--out");
        int capacity = Integer.parseInt(flags.getOrDefault("--capacity", String.valueOf(DEFAULT_CAPACITY)));
        if (tokPath == null || corpusPath == null || outPath == null) {
            System.err.println("Usage: DFlash2VocabShortlistBuilder --tokenizer <path> --corpus <fileOrDir> "
                    + "--out <ids.i32le|.txt> [--capacity 65536] [--backfill]");
            System.exit(2);
        }

        java.io.File tokFile = new java.io.File(tokPath);
        try (Tokenizer tokenizer = tokFile.isDirectory()
                ? TokenizerFactory.fromDirectory(tokFile)
                : TokenizerFactory.createHuggingFace(tokFile)) {
            DFlash2VocabShortlistBuilder builder = new DFlash2VocabShortlistBuilder(tokenizer.getVocabSize());
            builder.pinTokenizerSpecials(tokenizer);
            Path cp = Paths.get(corpusPath);
            Map<String, List<String>> strata = new LinkedHashMap<>();
            if (Files.isDirectory(cp)) {
                try (java.util.stream.Stream<Path> walk = Files.walk(cp)) {
                    walk.filter(Files::isRegularFile).sorted().forEach(p -> {
                        try {
                            String key = cp.relativize(p).getNameCount() > 1
                                    ? cp.relativize(p).getName(0).toString()
                                    : "default";
                            strata.computeIfAbsent(key, k -> new ArrayList<>())
                                    .add(Files.readString(p, StandardCharsets.UTF_8));
                        } catch (IOException ignored) {
                        }
                    });
                }
            } else {
                strata.put("default", Files.readAllLines(cp, StandardCharsets.UTF_8));
            }
            builder.observeStratifiedCorpus(tokenizer, strata, 1024);
            ShortlistResult res = builder.build(capacity, backfill);
            Path op = Paths.get(outPath);
            if (outPath.toLowerCase().endsWith(".txt")) {
                writeTextIds(op, res.getVocabIds());
            } else {
                writeInt32Le(op, res.getVocabIds());
            }
            System.out.printf("Wrote %d shortlist IDs to %s (observedUnique=%d, backfill=%d, tokens=%d, sha256=%s)%n",
                    res.size(), op, res.getObservedUniqueTokens(), res.getStructuralBackfillCount(),
                    res.getTotalTokensCounted(), res.getSha256());
        }
    }
}
