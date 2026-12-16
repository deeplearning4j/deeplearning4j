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
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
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

    /** Complete named LoRA adapter bundle (LM-head / logit delta + optional per-layer projections). */
    @Getter
    public static final class LoraAdapter implements AutoCloseable {
        private final String adapterId;
        private final int rank;
        private final float alpha;
        private final LoraMatrixPair lmHeadAdapter;
        private final LoraMatrixPair logitAdapter;
        private final Map<String, LoraMatrixPair> projectionAdapters;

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

            public Builder logits(INDArray loraA, INDArray loraB) {
                this.logitAdapter = new LoraMatrixPair(loraA, loraB, alpha / Math.max(1, rank));
                return this;
            }

            /** Add a per-layer projection pair (e.g., {@code blk.0.attn_q}, {@code blk.0.ffn_gate}). */
            public Builder projection(String targetName, INDArray loraA, INDArray loraB) {
                Objects.requireNonNull(targetName, "targetName");
                this.projections.put(targetName.trim(), new LoraMatrixPair(loraA, loraB, alpha / Math.max(1, rank)));
                return this;
            }

            public LoraAdapter build() {
                return new LoraAdapter(adapterId, rank, alpha, lmHeadAdapter, logitAdapter, projections);
            }
        }

        @Override
        public void close() {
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
