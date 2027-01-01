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

import lombok.Getter;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Thread-safe runtime registry for multi-LoRA adapters served concurrently over a single shared
 * base model in {@link ContinuousBatchEngine}.
 *
 * <p>Each registered {@link LoraAdapter} holds low-rank {@code (A, B)} factor matrices and
 * scaling factor {@code alpha / rank} without duplicating base model weights. During batched
 * decode, active lanes are grouped by {@code adapterId} and evaluated via SGMV-style grouped
 * batched matmul {@code (X_group @ A) @ B * scale} directly on device.</p>
 */
public final class MultiLoraAdapterRegistry implements AutoCloseable {

    /** Single low-rank LoRA projection pair: {@code delta(x) = ((x @ loraA) @ loraB) * scale}. */
    @Getter
    public static final class LoraMatrixPair implements AutoCloseable {
        private final INDArray loraA;
        private final INDArray loraB;
        private final float scale;
        private final Map<DataType, INDArray> cachedAByDtype = new ConcurrentHashMap<>();
        private final Map<DataType, INDArray> cachedScaledBByDtype = new ConcurrentHashMap<>();

        public LoraMatrixPair(INDArray loraA, INDArray loraB, float scale) {
            this.loraA = Objects.requireNonNull(loraA, "loraA");
            this.loraB = Objects.requireNonNull(loraB, "loraB");
            if (loraA.rank() != 2 || loraB.rank() != 2) {
                throw new IllegalArgumentException("LoRA A and B must be rank-2 matrices");
            }
            if (loraA.size(1) != loraB.size(0)) {
                throw new IllegalArgumentException("LoRA rank mismatch: A.cols="
                        + loraA.size(1) + " != B.rows=" + loraB.size(0));
            }
            this.scale = scale;
        }

        public long getInputDim() {
            return loraA.size(0);
        }

        public long getRank() {
            return loraA.size(1);
        }

        public long getOutputDim() {
            return loraB.size(1);
        }

        /**
         * Return {@code loraA} cast to {@code dtype} (cached for the lifetime of this pair).
         * Caller MUST NOT close the returned {@link INDArray}.
         */
        public INDArray getLoraA(DataType dtype) {
            DataType target = dtype == null ? loraA.dataType() : dtype;
            if (loraA.dataType() == target) {
                return loraA;
            }
            return cachedAByDtype.computeIfAbsent(target, t -> loraA.castTo(t));
        }

        /**
         * Return pre-scaled {@code loraB * scale} in {@code dtype} (cached for the lifetime of
         * this pair). Caller MUST NOT close the returned {@link INDArray}.
         */
        public INDArray getScaledLoraB(DataType dtype) {
            DataType target = dtype == null ? loraB.dataType() : dtype;
            if (scale == 1.0f && loraB.dataType() == target) {
                return loraB;
            }
            return cachedScaledBByDtype.computeIfAbsent(target, t -> {
                INDArray bCast = loraB.dataType() == t ? loraB : loraB.castTo(t);
                if (scale == 1.0f) {
                    return bCast;
                }
                INDArray scaled = bCast.mul(scale);
                if (bCast != loraB && !bCast.wasClosed()) {
                    bCast.close();
                }
                return scaled;
            });
        }

        /**
         * Compute {@code ((x @ loraA) @ loraB) * scale} for a grouped batch {@code x} of shape
         * {@code [groupBatch, inputDim]}. Caller owns and must close the returned {@link INDArray}.
         */
        public INDArray computeDelta(INDArray x) {
            DataType computeDtype = loraA.dataType();
            INDArray xCast = x.dataType() == computeDtype ? x : x.castTo(computeDtype);
            boolean closeXCast = xCast != x;
            try (INDArray lowRank = xCast.mmul(getLoraA(computeDtype))) {
                INDArray delta = lowRank.mmul(getScaledLoraB(computeDtype));
                if (delta.dataType() != x.dataType()) {
                    INDArray cast = delta.castTo(x.dataType());
                    delta.close();
                    return cast;
                }
                return delta;
            } finally {
                if (closeXCast && !xCast.wasClosed()) {
                    xCast.close();
                }
            }
        }

        @Override
        public void close() {
            for (INDArray cached : cachedAByDtype.values()) {
                if (cached != null && cached != loraA && !cached.wasClosed()) {
                    cached.close();
                }
            }
            cachedAByDtype.clear();
            for (INDArray cached : cachedScaledBByDtype.values()) {
                if (cached != null && cached != loraB && !cached.wasClosed()) {
                    cached.close();
                }
            }
            cachedScaledBByDtype.clear();
            if (!loraA.wasClosed()) {
                loraA.close();
            }
            if (!loraB.wasClosed()) {
                loraB.close();
            }
        }
    }

    /**
     * Cached horizontally-concatenated LoRA-A matrix for a shared-input projection group
     * (e.g. {@code attn_q/k/v} or {@code ffn_gate/up}), deduplicating identical {@code loraA}
     * references so {@code X @ A_group} runs in a single shrink GEMM (Strata PR #12839).
     */
    @Getter
    public static final class GroupedLoraA implements AutoCloseable {
        private final INDArray concatenatedA;
        private final boolean ownsConcatenatedA;
        private final Map<String, int[]> columnRanges;
        private final int uniqueMatrixCount;

        GroupedLoraA(INDArray concatenatedA,
                     boolean ownsConcatenatedA,
                     Map<String, int[]> columnRanges,
                     int uniqueMatrixCount) {
            this.concatenatedA = concatenatedA;
            this.ownsConcatenatedA = ownsConcatenatedA;
            this.columnRanges = columnRanges;
            this.uniqueMatrixCount = uniqueMatrixCount;
        }

        public int[] getColumnRange(String targetKey) {
            return targetKey == null ? null : columnRanges.get(targetKey);
        }

        @Override
        public void close() {
            if (ownsConcatenatedA && concatenatedA != null && !concatenatedA.wasClosed()) {
                concatenatedA.close();
            }
        }
    }

    /** Complete named LoRA adapter bundle (LM-head / logit delta + optional per-layer projections). */
    @Getter
    public static final class LoraAdapter implements AutoCloseable {
        private final String adapterId;
        private final int rank;
        private final float alpha;
        private final LoraMatrixPair lmHeadAdapter;
        private final LoraMatrixPair logitAdapter;
        private final Map<String, LoraMatrixPair> projectionAdapters;
        private final Map<String, GroupedLoraA> groupedACache = new ConcurrentHashMap<>();

        public LoraAdapter(String adapterId,
                           int rank,
                           float alpha,
                           LoraMatrixPair lmHeadAdapter,
                           LoraMatrixPair logitAdapter,
                           Map<String, LoraMatrixPair> projectionAdapters) {
            if (adapterId == null || adapterId.isBlank()) {
                throw new IllegalArgumentException("adapterId must not be blank");
            }
            if (rank <= 0) {
                throw new IllegalArgumentException("rank must be positive");
            }
            this.adapterId = adapterId.trim();
            this.rank = rank;
            this.alpha = alpha;
            this.lmHeadAdapter = lmHeadAdapter;
            this.logitAdapter = logitAdapter;
            this.projectionAdapters = projectionAdapters == null
                    ? Collections.emptyMap()
                    : Collections.unmodifiableMap(new LinkedHashMap<>(projectionAdapters));
        }

        public static LoraAdapter forLmHead(String adapterId, INDArray loraA, INDArray loraB, float alpha) {
            int rank = (int) loraA.size(1);
            float scale = alpha / Math.max(1, rank);
            return new LoraAdapter(adapterId, rank, alpha,
                    new LoraMatrixPair(loraA, loraB, scale), null, Collections.emptyMap());
        }

        public static LoraAdapter forLogits(String adapterId, INDArray loraA, INDArray loraB, float alpha) {
            int rank = (int) loraA.size(1);
            float scale = alpha / Math.max(1, rank);
            return new LoraAdapter(adapterId, rank, alpha,
                    null, new LoraMatrixPair(loraA, loraB, scale), Collections.emptyMap());
        }

        public static Builder builder(String adapterId, int rank, float alpha) {
            return new Builder(adapterId, rank, alpha);
        }

        public boolean hasPerLayerProjections() {
            return !projectionAdapters.isEmpty();
        }

        public LoraMatrixPair getProjection(String targetName) {
            return targetName == null ? null : projectionAdapters.get(targetName);
        }

        /**
         * Build or return a cached {@link GroupedLoraA} horizontally concatenating the {@code loraA}
         * matrices for {@code targetKeys} cast to {@code dtype}. Identical {@code loraA} matrix
         * instances within the group are deduplicated so shared-A projections execute zero redundant
         * columns (Strata PR #12839). Caller MUST NOT close the returned {@link GroupedLoraA}.
         */
        public GroupedLoraA getOrBuildGroupedLoraA(List<String> targetKeys, DataType dtype) {
            if (targetKeys == null || targetKeys.isEmpty()) {
                return null;
            }
            DataType resolvedDtype = dtype;
            if (resolvedDtype == null) {
                for (String key : targetKeys) {
                    LoraMatrixPair pair = projectionAdapters.get(key);
                    if (pair != null) {
                        resolvedDtype = pair.getLoraA().dataType();
                        break;
                    }
                }
            }
            if (resolvedDtype == null) {
                return null;
            }
            StringBuilder cacheKey = new StringBuilder(resolvedDtype.name());
            for (String key : targetKeys) {
                cacheKey.append('|').append(key);
            }
            final DataType targetDtype = resolvedDtype;
            return groupedACache.computeIfAbsent(cacheKey.toString(), k -> {
                List<INDArray> uniqueMats = new ArrayList<>(targetKeys.size());
                IdentityHashMap<INDArray, int[]> rangeByMatrix = new IdentityHashMap<>();
                Map<String, int[]> rangesByTarget = new LinkedHashMap<>();
                int colCursor = 0;
                long expectedInDim = -1L;
                for (String target : targetKeys) {
                    LoraMatrixPair pair = projectionAdapters.get(target);
                    if (pair == null) {
                        continue;
                    }
                    INDArray aMat = pair.getLoraA(targetDtype);
                    if (expectedInDim < 0L) {
                        expectedInDim = aMat.size(0);
                    } else if (aMat.size(0) != expectedInDim) {
                        throw new IllegalArgumentException("Shared-input LoRA group input dim mismatch for target "
                                + target + ": expected " + expectedInDim + ", got " + aMat.size(0));
                    }
                    int[] existingRange = rangeByMatrix.get(aMat);
                    if (existingRange != null) {
                        rangesByTarget.put(target, existingRange);
                    } else {
                        int cols = (int) aMat.size(1);
                        int[] range = new int[]{colCursor, colCursor + cols};
                        rangeByMatrix.put(aMat, range);
                        rangesByTarget.put(target, range);
                        uniqueMats.add(aMat);
                        colCursor += cols;
                    }
                }
                if (uniqueMats.isEmpty()) {
                    return null;
                }
                if (uniqueMats.size() == 1) {
                    return new GroupedLoraA(uniqueMats.get(0), false,
                            Collections.unmodifiableMap(rangesByTarget), 1);
                }
                INDArray stacked = Nd4j.hstack(uniqueMats);
                return new GroupedLoraA(stacked, true,
                        Collections.unmodifiableMap(rangesByTarget), uniqueMats.size());
            });
        }

        public static final class Builder {
            private final String adapterId;
            private final int rank;
            private final float alpha;
            private LoraMatrixPair lmHeadAdapter;
            private LoraMatrixPair logitAdapter;
            private final Map<String, LoraMatrixPair> projections = new LinkedHashMap<>();

            Builder(String adapterId, int rank, float alpha) {
                this.adapterId = adapterId;
                this.rank = rank;
                this.alpha = alpha;
            }

            public Builder lmHead(INDArray loraA, INDArray loraB) {
                this.lmHeadAdapter = new LoraMatrixPair(loraA, loraB, alpha / Math.max(1, rank));
                return this;
            }

            public Builder lmHead(INDArray loraA, INDArray loraB, float scale) {
                this.lmHeadAdapter = new LoraMatrixPair(loraA, loraB, scale);
                return this;
            }

            public Builder logits(INDArray loraA, INDArray loraB) {
                this.logitAdapter = new LoraMatrixPair(loraA, loraB, alpha / Math.max(1, rank));
                return this;
            }

            public Builder logits(INDArray loraA, INDArray loraB, float scale) {
                this.logitAdapter = new LoraMatrixPair(loraA, loraB, scale);
                return this;
            }

            /** Add a per-layer projection pair (e.g., {@code blk.0.attn_q}, {@code blk.0.ffn_gate}). */
            public Builder projection(String targetName, INDArray loraA, INDArray loraB) {
                Objects.requireNonNull(targetName, "targetName");
                this.projections.put(targetName.trim(), new LoraMatrixPair(loraA, loraB, alpha / Math.max(1, rank)));
                return this;
            }

            /** Add a per-layer projection pair with explicit scale (supports heterogeneous per-layer ranks &amp; scaling). */
            public Builder projection(String targetName, INDArray loraA, INDArray loraB, float scale) {
                Objects.requireNonNull(targetName, "targetName");
                this.projections.put(targetName.trim(), new LoraMatrixPair(loraA, loraB, scale));
                return this;
            }

            public LoraAdapter build() {
                return new LoraAdapter(adapterId, rank, alpha, lmHeadAdapter, logitAdapter, projections);
            }
        }

        @Override
        public void close() {
            for (GroupedLoraA grouped : groupedACache.values()) {
                if (grouped != null) {
                    grouped.close();
                }
            }
            groupedACache.clear();
            if (lmHeadAdapter != null) {
                lmHeadAdapter.close();
            }
            if (logitAdapter != null) {
                logitAdapter.close();
            }
            for (LoraMatrixPair pair : projectionAdapters.values()) {
                if (pair != null) {
                    pair.close();
                }
            }
        }
    }

    private static final ObjectMapper JSON = new ObjectMapper();

    private final Map<String, LoraAdapter> adapters = new ConcurrentHashMap<>();
    private final AtomicLong version = new AtomicLong(0L);

    /** Monotonic mutation version incremented on every register/unregister/close. */
    public long getVersion() {
        return version.get();
    }

    /** Register (or atomically replace) a LoRA adapter by ID. */
    public void register(LoraAdapter adapter) {
        Objects.requireNonNull(adapter, "adapter");
        LoraAdapter prev = adapters.put(adapter.getAdapterId(), adapter);
        version.incrementAndGet();
        if (prev != null && prev != adapter) {
            prev.close();
        }
    }

    /**
     * Load a HuggingFace PEFT LoRA adapter from a local directory (containing optional
     * {@code adapter_config.json} and {@code adapter_model.safetensors}) or directly from a
     * {@code .safetensors} file, register it under {@code adapterId}, and return it.
     */
    public LoraAdapter loadFromDirectory(String adapterId, Path path) throws IOException {
        Objects.requireNonNull(path, "path");
        if (adapterId == null || adapterId.isBlank()) {
            throw new IllegalArgumentException("adapterId must not be blank");
        }
        return loadFromDirectoryInternal(adapterId, path);
    }

    /**
     * Load a standard llama.cpp {@code .gguf} LoRA adapter file with default scale multiplier {@code 1.0f}
     * (Strata PR #12839 &amp; commit {@code c1a380418c}).
     */
    public LoraAdapter loadFromGguf(String adapterId, Path ggufPath) throws IOException {
        return loadFromGguf(adapterId, ggufPath, 1.0f);
    }

    /**
     * Load a standard llama.cpp {@code .gguf} LoRA adapter file ({@code *.lora_a} / {@code *.lora_b}
     * tensors plus {@code adapter.lora.alpha} metadata), apply an optional {@code scaleMultiplier}
     * (matching {@code --lora-scaled}), register it under {@code adapterId}, and return it.
     *
     * <p>Supports GGUF v2/v3 adapters encoded in {@code F32}, {@code F16}, {@code BF16}, and
     * {@code Q8_0}, including heterogeneous per-layer ranks.</p>
     */
    public LoraAdapter loadFromGguf(String adapterId, Path ggufPath, float scaleMultiplier) throws IOException {
        Objects.requireNonNull(ggufPath, "ggufPath");
        if (adapterId == null || adapterId.isBlank()) {
            throw new IllegalArgumentException("adapterId must not be blank");
        }
        if (!Files.isRegularFile(ggufPath)) {
            throw new IOException("GGUF LoRA adapter file not found: " + ggufPath);
        }

        GgufLoraFile parsed = readGgufLoraFile(ggufPath);
        Map<String, INDArray> aByTarget = parsed.loraATensors;
        Map<String, INDArray> bByTarget = parsed.loraBTensors;
        boolean success = false;
        try {
            int maxRank = 0;
            for (INDArray a : aByTarget.values()) {
                if (a != null && a.rank() == 2) {
                    maxRank = Math.max(maxRank, (int) a.size(1));
                }
            }
            if (maxRank <= 0) {
                throw new IOException("No valid rank-2 LoRA A/B pairs found in GGUF adapter: " + ggufPath);
            }
            float effectiveAlpha = parsed.loraAlpha > 0.0f ? parsed.loraAlpha : (float) maxRank;
            LoraAdapter.Builder builder = LoraAdapter.builder(adapterId, maxRank, effectiveAlpha * scaleMultiplier);
            int paired = 0;
            for (Map.Entry<String, INDArray> e : aByTarget.entrySet()) {
                String target = e.getKey();
                INDArray matA = e.getValue();
                INDArray matB = bByTarget.remove(target);
                if (matB == null) {
                    if (matA != null && !matA.wasClosed()) {
                        matA.close();
                    }
                    continue;
                }
                int pairRank = (int) matA.size(1);
                float pairScale = (effectiveAlpha / Math.max(1, pairRank)) * scaleMultiplier;
                if ("lm_head".equals(target)) {
                    builder.lmHead(matA, matB, pairScale);
                } else if ("logits".equals(target)) {
                    builder.logits(matA, matB, pairScale);
                } else {
                    builder.projection(target, matA, matB, pairScale);
                }
                paired++;
            }
            for (INDArray leftoverB : bByTarget.values()) {
                if (leftoverB != null && !leftoverB.wasClosed()) {
                    leftoverB.close();
                }
            }
            if (paired == 0) {
                throw new IOException("No matched LoRA A/B pairs found in GGUF adapter: " + ggufPath);
            }
            LoraAdapter adapter = builder.build();
            register(adapter);
            success = true;
            return adapter;
        } finally {
            if (!success) {
                for (INDArray t : aByTarget.values()) {
                    if (t != null && !t.wasClosed()) {
                        t.close();
                    }
                }
                for (INDArray t : bByTarget.values()) {
                    if (t != null && !t.wasClosed()) {
                        t.close();
                    }
                }
            }
        }
    }

    private LoraAdapter loadFromDirectoryInternal(String adapterId, Path path) throws IOException {
        if (Files.isRegularFile(path) && path.getFileName().toString().toLowerCase().endsWith(".gguf")) {
            return loadFromGguf(adapterId, path, 1.0f);
        }
        Path safetensorsPath;
        Path configPath = null;
        if (Files.isDirectory(path)) {
            safetensorsPath = path.resolve("adapter_model.safetensors");
            configPath = path.resolve("adapter_config.json");
        } else {
            safetensorsPath = path;
            Path sibling = path.getParent() != null ? path.getParent().resolve("adapter_config.json") : null;
            if (sibling != null && Files.isRegularFile(sibling)) {
                configPath = sibling;
            }
        }
        if (!Files.isRegularFile(safetensorsPath)) {
            throw new IOException("LoRA adapter weights file not found: " + safetensorsPath);
        }

        int configRank = 0;
        float configAlpha = 0.0f;
        if (configPath != null && Files.isRegularFile(configPath)) {
            JsonNode cfg = JSON.readTree(Files.readString(configPath, StandardCharsets.UTF_8));
            if (cfg.has("r")) {
                configRank = cfg.get("r").asInt(0);
            }
            if (cfg.has("lora_alpha")) {
                configAlpha = (float) cfg.get("lora_alpha").asDouble(0.0);
            }
        }

        Map<String, INDArray> rawTensors = readSafeTensors(safetensorsPath);
        Map<String, INDArray> aByTarget = new LinkedHashMap<>();
        Map<String, INDArray> bByTarget = new LinkedHashMap<>();
        boolean success = false;
        try {
            for (Map.Entry<String, INDArray> e : rawTensors.entrySet()) {
                String name = e.getKey();
                boolean isA = name.contains(".lora_A.") || name.endsWith(".lora_A") || name.endsWith("_lora_a");
                boolean isB = name.contains(".lora_B.") || name.endsWith(".lora_B") || name.endsWith("_lora_b");
                if (!isA && !isB) {
                    e.getValue().close();
                    continue;
                }
                String target = normalizePeftTargetName(name);
                if (isA) {
                    aByTarget.put(target, e.getValue());
                } else {
                    bByTarget.put(target, e.getValue());
                }
            }
            int inferredRank = configRank;
            for (Map.Entry<String, INDArray> e : aByTarget.entrySet()) {
                INDArray a = e.getValue();
                if (a.rank() == 2 && inferredRank <= 0) {
                    inferredRank = (int) Math.min(a.size(0), a.size(1));
                }
            }
            if (inferredRank <= 0) {
                throw new IOException("No valid rank-2 LoRA A/B tensor pairs found in " + safetensorsPath);
            }
            float alpha = configAlpha > 0.0f ? configAlpha : (float) inferredRank;
            LoraAdapter.Builder builder = LoraAdapter.builder(adapterId, inferredRank, alpha);
            int paired = 0;
            for (Map.Entry<String, INDArray> e : aByTarget.entrySet()) {
                String target = e.getKey();
                INDArray rawA = e.getValue();
                INDArray rawB = bByTarget.remove(target);
                if (rawB == null) {
                    rawA.close();
                    continue;
                }
                // PyTorch PEFT stores lora_A as [rank, inDim] and lora_B as [outDim, rank].
                // Transpose to [inDim, rank] and [rank, outDim] for (x @ A) @ B.
                INDArray matA = rawA.size(0) == inferredRank && rawA.size(1) != inferredRank
                        ? rawA.transpose().dup('c') : rawA;
                INDArray matB = rawB.size(1) == inferredRank && rawB.size(0) != inferredRank
                        ? rawB.transpose().dup('c') : rawB;
                if (matA != rawA) rawA.close();
                if (matB != rawB) rawB.close();
                if ("lm_head".equals(target)) {
                    builder.lmHead(matA, matB);
                } else if ("logits".equals(target)) {
                    builder.logits(matA, matB);
                } else {
                    builder.projection(target, matA, matB);
                }
                paired++;
            }
            for (INDArray leftoverB : bByTarget.values()) {
                if (leftoverB != null && !leftoverB.wasClosed()) leftoverB.close();
            }
            if (paired == 0) {
                throw new IOException("No matched LoRA A/B pairs found in " + safetensorsPath);
            }
            LoraAdapter adapter = builder.build();
            register(adapter);
            success = true;
            return adapter;
        } finally {
            if (!success) {
                for (INDArray t : aByTarget.values()) {
                    if (t != null && !t.wasClosed()) t.close();
                }
                for (INDArray t : bByTarget.values()) {
                    if (t != null && !t.wasClosed()) t.close();
                }
            }
        }
    }

    /** Structured descriptors of all currently registered runtime LoRA adapters (for REST status). */
    public List<Map<String, Object>> describeAdapters() {
        List<Map<String, Object>> list = new ArrayList<>(adapters.size());
        for (LoraAdapter adapter : adapters.values()) {
            Map<String, Object> row = new LinkedHashMap<>();
            row.put("adapterId", adapter.getAdapterId());
            row.put("rank", adapter.getRank());
            row.put("alpha", adapter.getAlpha());
            row.put("hasLmHead", adapter.getLmHeadAdapter() != null);
            row.put("hasLogits", adapter.getLogitAdapter() != null);
            row.put("projectionTargets", new ArrayList<>(adapter.getProjectionAdapters().keySet()));
            list.add(row);
        }
        return list;
    }

    private static String normalizePeftTargetName(String raw) {
        String s = raw;
        if (s.startsWith("base_model.model.")) {
            s = s.substring("base_model.model.".length());
        }
        int idxA = s.indexOf(".lora_A");
        int idxB = s.indexOf(".lora_B");
        int cut = idxA >= 0 ? idxA : idxB;
        if (cut > 0) {
            s = s.substring(0, cut);
        } else if (s.endsWith("_lora_a") || s.endsWith("_lora_b")) {
            s = s.substring(0, s.length() - 7);
        }
        if (s.endsWith(".lm_head") || "lm_head".equals(s)) {
            return "lm_head";
        }
        if (s.endsWith(".logits") || "logits".equals(s)) {
            return "logits";
        }
        if (s.startsWith("model.layers.")) {
            String rest = s.substring("model.layers.".length());
            int dot = rest.indexOf('.');
            if (dot > 0) {
                String layer = rest.substring(0, dot);
                String mod = rest.substring(dot + 1);
                if (mod.endsWith("q_a_proj")) return "blk." + layer + ".attn_q_a";
                if (mod.endsWith("q_b_proj")) return "blk." + layer + ".attn_q_b";
                if (mod.endsWith("kv_a_proj_with_mqa")) return "blk." + layer + ".attn_kv_a_mqa";
                if (mod.endsWith("q_proj")) return "blk." + layer + ".attn_q";
                if (mod.endsWith("k_proj")) return "blk." + layer + ".attn_k";
                if (mod.endsWith("v_proj")) return "blk." + layer + ".attn_v";
                if (mod.endsWith("o_proj")) return "blk." + layer + ".attn_output";
                if (mod.endsWith("gate_proj")) return "blk." + layer + ".ffn_gate";
                if (mod.endsWith("up_proj")) return "blk." + layer + ".ffn_up";
                if (mod.endsWith("down_proj")) return "blk." + layer + ".ffn_down";
            }
        }
        return s;
    }

    private static Map<String, INDArray> readSafeTensors(Path file) throws IOException {
        byte[] all = Files.readAllBytes(file);
        if (all.length < 8) {
            throw new IOException("Truncated safetensors file: " + file);
        }
        ByteBuffer hdrLenBuf = ByteBuffer.wrap(all, 0, 8).order(ByteOrder.LITTLE_ENDIAN);
        long headerLenLong = hdrLenBuf.getLong();
        if (headerLenLong <= 0 || 8L + headerLenLong > all.length) {
            throw new IOException("Invalid safetensors header length " + headerLenLong + " in " + file);
        }
        int headerLen = (int) headerLenLong;
        int dataBase = 8 + headerLen;
        String headerJson = new String(all, 8, headerLen, StandardCharsets.UTF_8);
        JsonNode root = JSON.readTree(headerJson);
        Map<String, INDArray> tensors = new LinkedHashMap<>();
        Iterator<Map.Entry<String, JsonNode>> fields = root.fields();
        while (fields.hasNext()) {
            Map.Entry<String, JsonNode> entry = fields.next();
            String name = entry.getKey();
            if ("__metadata__".equals(name)) {
                continue;
            }
            JsonNode meta = entry.getValue();
            String dtypeStr = meta.get("dtype").asText();
            JsonNode shapeNode = meta.get("shape");
            long[] shape = new long[shapeNode.size()];
            long numel = 1L;
            for (int i = 0; i < shape.length; i++) {
                shape[i] = shapeNode.get(i).asLong();
                numel *= shape[i];
            }
            JsonNode offsets = meta.get("data_offsets");
            int start = dataBase + offsets.get(0).asInt();
            int end = dataBase + offsets.get(1).asInt();
            if (start < dataBase || end > all.length || end < start) {
                throw new IOException("Invalid safetensors data offsets for tensor " + name);
            }
            float[] floats = decodeSafeTensorFloats(all, start, end, dtypeStr, (int) numel);
            tensors.put(name, Nd4j.create(floats, shape, 'c').castTo(DataType.FLOAT));
        }
        return tensors;
    }

    private static float[] decodeSafeTensorFloats(byte[] bytes, int start, int end, String dtype, int numel)
            throws IOException {
        ByteBuffer bb = ByteBuffer.wrap(bytes, start, end - start).order(ByteOrder.LITTLE_ENDIAN);
        float[] out = new float[numel];
        if ("F32".equalsIgnoreCase(dtype)) {
            for (int i = 0; i < numel; i++) {
                out[i] = bb.getFloat();
            }
            return out;
        }
        if ("BF16".equalsIgnoreCase(dtype)) {
            for (int i = 0; i < numel; i++) {
                int bits = (bb.getShort() & 0xFFFF) << 16;
                out[i] = Float.intBitsToFloat(bits);
            }
            return out;
        }
        if ("F16".equalsIgnoreCase(dtype)) {
            for (int i = 0; i < numel; i++) {
                out[i] = halfToFloat(bb.getShort() & 0xFFFF);
            }
            return out;
        }
        throw new IOException("Unsupported safetensors LoRA dtype: " + dtype + " (supported: F32, F16, BF16)");
    }

    private static final int GGUF_MAGIC = 0x46554747;
    private static final int GGUF_TYPE_UINT8 = 0;
    private static final int GGUF_TYPE_INT8 = 1;
    private static final int GGUF_TYPE_UINT16 = 2;
    private static final int GGUF_TYPE_INT16 = 3;
    private static final int GGUF_TYPE_UINT32 = 4;
    private static final int GGUF_TYPE_INT32 = 5;
    private static final int GGUF_TYPE_FLOAT32 = 6;
    private static final int GGUF_TYPE_BOOL = 7;
    private static final int GGUF_TYPE_STRING = 8;
    private static final int GGUF_TYPE_ARRAY = 9;
    private static final int GGUF_TYPE_UINT64 = 10;
    private static final int GGUF_TYPE_INT64 = 11;
    private static final int GGUF_TYPE_FLOAT64 = 12;

    private static final int GGML_TYPE_F32 = 0;
    private static final int GGML_TYPE_F16 = 1;
    private static final int GGML_TYPE_Q8_0 = 8;
    private static final int GGML_TYPE_BF16 = 30;

    private static final class GgufLoraFile {
        final float loraAlpha;
        final Map<String, INDArray> loraATensors;
        final Map<String, INDArray> loraBTensors;

        GgufLoraFile(float loraAlpha, Map<String, INDArray> loraATensors, Map<String, INDArray> loraBTensors) {
            this.loraAlpha = loraAlpha;
            this.loraATensors = loraATensors;
            this.loraBTensors = loraBTensors;
        }
    }

    private static final class GgufTensorDesc {
        final String name;
        final long[] dims;
        final int ggmlType;
        final long offset;

        GgufTensorDesc(String name, long[] dims, int ggmlType, long offset) {
            this.name = name;
            this.dims = dims;
            this.ggmlType = ggmlType;
            this.offset = offset;
        }
    }

    private static final class ChannelCursor {
        private final FileChannel ch;
        private long pos = 0L;
        private final ByteBuffer scratch = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);

        ChannelCursor(FileChannel ch) {
            this.ch = ch;
        }

        long position() {
            return pos;
        }

        void skip(long bytes) throws IOException {
            if (bytes < 0L) {
                throw new IOException("Negative GGUF skip: " + bytes);
            }
            pos += bytes;
        }

        void readFully(byte[] dst) throws IOException {
            ByteBuffer bb = ByteBuffer.wrap(dst);
            while (bb.hasRemaining()) {
                int n = ch.read(bb, pos);
                if (n < 0) {
                    throw new IOException("Unexpected EOF in GGUF adapter at offset " + pos);
                }
                pos += n;
            }
        }

        private ByteBuffer readExact(int count) throws IOException {
            scratch.clear();
            scratch.limit(count);
            while (scratch.hasRemaining()) {
                int n = ch.read(scratch, pos);
                if (n < 0) {
                    throw new IOException("Unexpected EOF in GGUF adapter at offset " + pos);
                }
                pos += n;
            }
            scratch.flip();
            return scratch;
        }

        int readUInt8() throws IOException {
            return readExact(1).get() & 0xFF;
        }

        short readInt16() throws IOException {
            return readExact(2).getShort();
        }

        int readInt32() throws IOException {
            return readExact(4).getInt();
        }

        long readInt64() throws IOException {
            return readExact(8).getLong();
        }

        float readFloat32() throws IOException {
            return readExact(4).getFloat();
        }

        double readFloat64() throws IOException {
            return readExact(8).getDouble();
        }

        String readString() throws IOException {
            long len = readInt64();
            if (len < 0L || len > 16L * 1024L * 1024L) {
                throw new IOException("Invalid GGUF string length: " + len);
            }
            byte[] bytes = new byte[(int) len];
            readFully(bytes);
            return new String(bytes, StandardCharsets.UTF_8);
        }

        void readFullyAt(byte[] dst, long fileOffset) throws IOException {
            ByteBuffer bb = ByteBuffer.wrap(dst);
            long p = fileOffset;
            while (bb.hasRemaining()) {
                int n = ch.read(bb, p);
                if (n < 0) {
                    throw new IOException("Unexpected EOF in GGUF tensor payload at offset " + p);
                }
                p += n;
            }
        }
    }

    private static GgufLoraFile readGgufLoraFile(Path ggufPath) throws IOException {
        Map<String, INDArray> aByTarget = new LinkedHashMap<>();
        Map<String, INDArray> bByTarget = new LinkedHashMap<>();
        boolean success = false;
        try (FileChannel ch = FileChannel.open(ggufPath, StandardOpenOption.READ)) {
            ChannelCursor cursor = new ChannelCursor(ch);
            int magic = cursor.readInt32();
            if (magic != GGUF_MAGIC) {
                throw new IOException("Invalid GGUF magic in LoRA adapter: 0x" + Integer.toHexString(magic));
            }
            int version = cursor.readInt32();
            if (version < 2 || version > 3) {
                throw new IOException("Unsupported GGUF version in LoRA adapter: " + version);
            }
            long tensorCount = cursor.readInt64();
            long kvCount = cursor.readInt64();
            if (tensorCount < 0L || tensorCount > 1_000_000L || kvCount < 0L || kvCount > 1_000_000L) {
                throw new IOException("Invalid GGUF header counts: tensors=" + tensorCount + " kv=" + kvCount);
            }

            float loraAlpha = 0.0f;
            long alignment = 32L;
            for (long i = 0; i < kvCount; i++) {
                String key = cursor.readString();
                int valueType = cursor.readInt32();
                Object val = readGgufMetadataValue(cursor, valueType);
                if ("adapter.lora.alpha".equals(key) && val instanceof Number) {
                    loraAlpha = ((Number) val).floatValue();
                } else if ("general.alignment".equals(key) && val instanceof Number) {
                    long candidate = ((Number) val).longValue();
                    if (candidate > 0L) {
                        alignment = candidate;
                    }
                }
            }

            List<GgufTensorDesc> descs = new ArrayList<>((int) tensorCount);
            for (long i = 0; i < tensorCount; i++) {
                String name = cursor.readString();
                int nDims = cursor.readInt32();
                if (nDims < 1 || nDims > 4) {
                    throw new IOException("Invalid GGUF tensor rank " + nDims + " for " + name);
                }
                long[] rawDims = new long[nDims];
                for (int d = 0; d < nDims; d++) {
                    rawDims[d] = cursor.readInt64();
                }
                int end = nDims;
                while (end > 2 && rawDims[end - 1] == 1L) {
                    end--;
                }
                long[] dims = end == nDims ? rawDims : Arrays.copyOf(rawDims, end);
                int ggmlType = cursor.readInt32();
                long offset = cursor.readInt64();
                descs.add(new GgufTensorDesc(name, dims, ggmlType, offset));
            }

            long headerEnd = cursor.position();
            long rem = headerEnd % alignment;
            long dataOffset = rem == 0L ? headerEnd : headerEnd + (alignment - rem);

            for (GgufTensorDesc desc : descs) {
                String lower = desc.name.toLowerCase();
                boolean isA = lower.endsWith(".lora_a") || lower.endsWith("_lora_a");
                boolean isB = lower.endsWith(".lora_b") || lower.endsWith("_lora_b");
                if (!isA && !isB) {
                    continue;
                }
                if (desc.dims.length != 2) {
                    throw new IOException("Expected rank-2 LoRA tensor in GGUF for " + desc.name
                            + ", got rank " + desc.dims.length);
                }
                // GGML column-major dims [ne0, ne1] correspond to row-major [ne1, ne0] in file bytes:
                //   lora_a: ne0 = inDim, ne1 = rank -> row-major [rank, inDim] -> transpose -> [inDim, rank]
                //   lora_b: ne0 = rank, ne1 = outDim -> row-major [outDim, rank] -> transpose -> [rank, outDim]
                long ne0 = desc.dims[0];
                long ne1 = desc.dims[1];
                int numel = Math.toIntExact(Math.multiplyExact(ne0, ne1));
                float[] decoded = readGgufTensorFloats(cursor, dataOffset + desc.offset, desc.ggmlType, numel);
                INDArray rowMajor = Nd4j.create(decoded, new long[]{ne1, ne0}, 'c');
                INDArray transposed = rowMajor.transpose().dup('c');
                rowMajor.close();
                String target = normalizeGgufLoraTargetName(desc.name);
                if (isA) {
                    aByTarget.put(target, transposed);
                } else {
                    bByTarget.put(target, transposed);
                }
            }
            success = true;
            return new GgufLoraFile(loraAlpha, aByTarget, bByTarget);
        } finally {
            if (!success) {
                for (INDArray t : aByTarget.values()) {
                    if (t != null && !t.wasClosed()) {
                        t.close();
                    }
                }
                for (INDArray t : bByTarget.values()) {
                    if (t != null && !t.wasClosed()) {
                        t.close();
                    }
                }
            }
        }
    }

    private static Object readGgufMetadataValue(ChannelCursor cursor, int valueType) throws IOException {
        switch (valueType) {
            case GGUF_TYPE_UINT8:
            case GGUF_TYPE_INT8:
            case GGUF_TYPE_BOOL:
                return cursor.readUInt8();
            case GGUF_TYPE_UINT16:
            case GGUF_TYPE_INT16:
                return (int) cursor.readInt16();
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:
                return cursor.readInt32();
            case GGUF_TYPE_FLOAT32:
                return cursor.readFloat32();
            case GGUF_TYPE_UINT64:
            case GGUF_TYPE_INT64:
                return cursor.readInt64();
            case GGUF_TYPE_FLOAT64:
                return cursor.readFloat64();
            case GGUF_TYPE_STRING:
                return cursor.readString();
            case GGUF_TYPE_ARRAY: {
                int elemType = cursor.readInt32();
                long count = cursor.readInt64();
                if (count < 0L || count > 10_000_000L) {
                    throw new IOException("Invalid GGUF array count: " + count);
                }
                int fixedSize = fixedGgufScalarBytes(elemType);
                if (fixedSize > 0) {
                    cursor.skip(Math.multiplyExact(count, (long) fixedSize));
                } else {
                    for (long i = 0; i < count; i++) {
                        readGgufMetadataValue(cursor, elemType);
                    }
                }
                return null;
            }
            default:
                throw new IOException("Unsupported GGUF metadata value type: " + valueType);
        }
    }

    private static int fixedGgufScalarBytes(int valueType) {
        switch (valueType) {
            case GGUF_TYPE_UINT8:
            case GGUF_TYPE_INT8:
            case GGUF_TYPE_BOOL:
                return 1;
            case GGUF_TYPE_UINT16:
            case GGUF_TYPE_INT16:
                return 2;
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:
            case GGUF_TYPE_FLOAT32:
                return 4;
            case GGUF_TYPE_UINT64:
            case GGUF_TYPE_INT64:
            case GGUF_TYPE_FLOAT64:
                return 8;
            default:
                return -1;
        }
    }

    private static float[] readGgufTensorFloats(ChannelCursor cursor, long fileOffset, int ggmlType, int numel)
            throws IOException {
        if (ggmlType == GGML_TYPE_F32) {
            byte[] raw = new byte[Math.multiplyExact(numel, 4)];
            cursor.readFullyAt(raw, fileOffset);
            return decodeSafeTensorFloats(raw, 0, raw.length, "F32", numel);
        }
        if (ggmlType == GGML_TYPE_F16) {
            byte[] raw = new byte[Math.multiplyExact(numel, 2)];
            cursor.readFullyAt(raw, fileOffset);
            return decodeSafeTensorFloats(raw, 0, raw.length, "F16", numel);
        }
        if (ggmlType == GGML_TYPE_BF16) {
            byte[] raw = new byte[Math.multiplyExact(numel, 2)];
            cursor.readFullyAt(raw, fileOffset);
            return decodeSafeTensorFloats(raw, 0, raw.length, "BF16", numel);
        }
        if (ggmlType == GGML_TYPE_Q8_0) {
            if (numel % 32 != 0) {
                throw new IOException("Q8_0 LoRA tensor element count must be divisible by 32, got " + numel);
            }
            int blocks = numel / 32;
            byte[] raw = new byte[Math.multiplyExact(blocks, 34)];
            cursor.readFullyAt(raw, fileOffset);
            ByteBuffer bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
            float[] out = new float[numel];
            for (int b = 0; b < blocks; b++) {
                float scale = halfToFloat(bb.getShort() & 0xFFFF);
                int base = b * 32;
                for (int j = 0; j < 32; j++) {
                    out[base + j] = bb.get() * scale;
                }
            }
            return out;
        }
        throw new IOException("Unsupported GGUF LoRA tensor type: " + ggmlType + " (supported: F32, F16, BF16, Q8_0)");
    }

    private static String normalizeGgufLoraTargetName(String raw) {
        String s = raw;
        String lower = s.toLowerCase();
        if (lower.endsWith(".lora_a") || lower.endsWith(".lora_b")
                || lower.endsWith("_lora_a") || lower.endsWith("_lora_b")) {
            s = s.substring(0, s.length() - 7);
        }
        if (s.endsWith(".weight")) {
            s = s.substring(0, s.length() - ".weight".length());
        }
        if ("output".equals(s) || "lm_head".equals(s) || s.endsWith(".lm_head")) {
            return "lm_head";
        }
        if ("logits".equals(s) || s.endsWith(".logits")) {
            return "logits";
        }
        if (s.startsWith("blk.") || s.startsWith("token_embd")) {
            return s;
        }
        return normalizePeftTargetName(s);
    }

    private static float halfToFloat(int hbits) {
        int mant = hbits & 0x03FF;
        int exp = hbits & 0x7C00;
        int sign = (hbits & 0x8000) << 16;
        if (exp == 0x7C00) {
            exp = 0x3FC00;
        } else if (exp != 0) {
            exp += 0x1C000;
        } else if (mant != 0) {
            exp = 0x1C400;
            do {
                mant <<= 1;
                exp -= 0x400;
            } while ((mant & 0x400) == 0);
            mant &= 0x3FF;
        }
        return Float.intBitsToFloat(sign | ((exp | mant) << 13));
    }

    /** Unregister and close a LoRA adapter; returns true if it existed. */
    public boolean unregister(String adapterId) {
        if (adapterId == null || adapterId.isBlank()) {
            return false;
        }
        LoraAdapter removed = adapters.remove(adapterId.trim());
        if (removed != null) {
            version.incrementAndGet();
            removed.close();
            return true;
        }
        return false;
    }

    public LoraAdapter get(String adapterId) {
        if (adapterId == null || adapterId.isBlank()) {
            return null;
        }
        return adapters.get(adapterId.trim());
    }

    public boolean contains(String adapterId) {
        return get(adapterId) != null;
    }

    public Set<String> listAdapterIds() {
        return Collections.unmodifiableSet(adapters.keySet());
    }

    public int size() {
        return adapters.size();
    }

    @Override
    public void close() {
        for (LoraAdapter adapter : adapters.values()) {
            if (adapter != null) {
                adapter.close();
            }
        }
        adapters.clear();
    }
}
