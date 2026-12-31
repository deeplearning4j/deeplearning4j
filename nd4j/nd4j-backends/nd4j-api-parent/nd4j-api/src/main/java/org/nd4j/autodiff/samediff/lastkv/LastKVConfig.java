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

package org.nd4j.autodiff.samediff.lastkv;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;
import org.nd4j.common.base.Preconditions;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;

/**
 * Unified LastKV configuration covering shared-KV regimes, retrofit options, APC-safe sliding
 * window sizing, and exact KV-cache memory compression reporting.
 */
@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
public class LastKVConfig implements Serializable {
    private static final long serialVersionUID = 1L;

    /**
     * LastKV KV-sharing and local-window mode.
     */
    public enum Mode {
        SHARED_LAST("shared_last"),
        AKV_LOCAL("akv_local"),
        BLEND("blend"),
        REPLACE_SOURCE("replace_source"),
        SLIDING_1C("sliding_1c"),
        SLIDING_1C_BLEND_1C("sliding_1c_blend_1c"),
        CHUNK_BLEND_PAGED("chunk_blend_paged");

        private final String wireName;

        Mode(String wireName) {
            this.wireName = wireName;
        }

        public String wireName() {
            return wireName;
        }

        public static Mode fromWireName(String raw) {
            Preconditions.checkNotNull(raw, "LastKV mode must not be null");
            String norm = raw.trim().toLowerCase(Locale.ROOT);
            for (Mode m : values()) {
                if (m.wireName.equals(norm) || m.name().equalsIgnoreCase(norm)) {
                    return m;
                }
            }
            throw new IllegalArgumentException("Unsupported LastKV mode: " + raw);
        }
    }

    /**
     * Zero-KV-overhead adapter parameterization for consumer layers.
     */
    public enum AdapterMode {
        NONE("none"),
        MKMV("mkmv"),
        XH_MKMV("xh_mkmv"),
        REGAIN_ROPE("regain_rope");

        private final String wireName;

        AdapterMode(String wireName) {
            this.wireName = wireName;
        }

        public String wireName() {
            return wireName;
        }

        public static AdapterMode fromWireName(String raw) {
            Preconditions.checkNotNull(raw, "LastKV adapter mode must not be null");
            String norm = raw.trim().toLowerCase(Locale.ROOT);
            for (AdapterMode m : values()) {
                if (m.wireName.equals(norm) || m.name().equalsIgnoreCase(norm)) {
                    return m;
                }
            }
            throw new IllegalArgumentException("Unsupported LastKV adapter_mode: " + raw);
        }
    }

    /**
     * Execution schedule for multi-layer consumer propagation during post-training.
     */
    public enum ExecutionMode {
        /** Uses Split-DAG Layer-Major acceleration for trailing layers after max(donorLayerIds) when possible. */
        AUTO("auto"),
        /** Strictly chunk-streaming across all layers. */
        CHUNK_MAJOR("chunk_major");

        private final String wireName;

        ExecutionMode(String wireName) {
            this.wireName = wireName;
        }

        public String wireName() {
            return wireName;
        }

        public static ExecutionMode fromWireName(String raw) {
            Preconditions.checkNotNull(raw, "LastKV execution mode must not be null");
            String norm = raw.trim().toLowerCase(Locale.ROOT);
            for (ExecutionMode m : values()) {
                if (m.wireName.equals(norm) || m.name().equalsIgnoreCase(norm)) {
                    return m;
                }
            }
            throw new IllegalArgumentException("Unsupported LastKV execution_mode: " + raw);
        }
    }

    /**
     * Exact KV-cache memory comparison between Full-KV and LastKV.
     */
    @Data
    @Builder
    @NoArgsConstructor
    @AllArgsConstructor
    public static class CacheMemoryReport implements Serializable {
        private static final long serialVersionUID = 1L;
        private int numLayers;
        private int numDonorLayers;
        private List<Integer> donorLayers;
        private long fullKvBytes;
        private long lastKvBytes;
        private double compressionRatio;
    }

    @Builder.Default
    private Mode mode = Mode.SLIDING_1C;

    @Builder.Default
    private int numLayers = 24;

    @Builder.Default
    private List<Integer> donorLayerIds = Collections.singletonList(23);

    @Builder.Default
    private int chunkSize = 1024;

    @Builder.Default
    private int sinkTokens = 0;

    @Builder.Default
    private AdapterMode adapterMode = AdapterMode.MKMV;

    @Builder.Default
    private int dynRank = 0;

    @Builder.Default
    private boolean gatedDyn = false;

    @Builder.Default
    private Double blendRatio = null;

    @Builder.Default
    private boolean viRmsNorm = true;

    @Builder.Default
    private ExecutionMode executionMode = ExecutionMode.AUTO;

    @Builder.Default
    private boolean freezeBackboneMlp = false;

    @Builder.Default
    private int ceChunkTokens = 2048;

    /**
     * Validate invariants and normalize {@code donorLayerIds} to sorted unique indices.
     */
    public void validate() {
        Preconditions.checkNotNull(mode, "LastKV mode must not be null");
        Preconditions.checkNotNull(adapterMode, "LastKV adapterMode must not be null");
        Preconditions.checkNotNull(executionMode, "LastKV executionMode must not be null");
        Preconditions.checkArgument(numLayers >= 1, "numLayers must be >= 1, got %s", numLayers);
        Preconditions.checkArgument(chunkSize >= 1, "chunkSize must be >= 1, got %s", chunkSize);
        Preconditions.checkArgument(sinkTokens >= 0, "sinkTokens must be >= 0, got %s", sinkTokens);
        Preconditions.checkArgument(dynRank >= 0, "dynRank must be >= 0, got %s", dynRank);
        Preconditions.checkArgument(ceChunkTokens >= 1, "ceChunkTokens must be >= 1, got %s", ceChunkTokens);
        if (blendRatio != null) {
            Preconditions.checkArgument(blendRatio > 0.0 && blendRatio <= 1.0,
                    "blendRatio must be in (0, 1], got %s", blendRatio);
        }
        Preconditions.checkArgument(donorLayerIds != null && !donorLayerIds.isEmpty(),
                "donorLayerIds must contain at least one donor layer index");
        Set<Integer> normalized = new TreeSet<>();
        for (Integer idx : donorLayerIds) {
            Preconditions.checkNotNull(idx, "donorLayerIds must not contain null");
            Preconditions.checkArgument(idx >= 0 && idx < numLayers,
                    "donor layer index %s out of range [0, %s)", idx.intValue(), numLayers);
            normalized.add(idx);
        }
        this.donorLayerIds = new ArrayList<>(normalized);
    }

    public int getNumDonorLayers() {
        return donorLayerIds == null ? 0 : donorLayerIds.size();
    }

    public boolean isDonor(int layerIdx) {
        return donorLayerIds != null && donorLayerIds.contains(layerIdx);
    }

    public int getMaxDonorLayer() {
        validate();
        return donorLayerIds.get(donorLayerIds.size() - 1);
    }

    /**
     * Resolve the donor layer assigned to a consumer layer: nearest donor {@code >= layerIdx}
     * if available, otherwise the last donor layer.
     */
    public int getDonorForConsumer(int layerIdx) {
        validate();
        Preconditions.checkArgument(!isDonor(layerIdx), "Layer %s is itself a donor layer", layerIdx);
        for (int donor : donorLayerIds) {
            if (donor >= layerIdx) {
                return donor;
            }
        }
        return donorLayerIds.get(donorLayerIds.size() - 1);
    }

    /**
     * Theoretical asymptotic long-context global KV reduction fraction {@code 1 - (K / L)}.
     */
    public double getGlobalKvReductionRatio() {
        validate();
        return 1.0 - (getNumDonorLayers() / (double) numLayers);
    }

    public boolean isCrossHeadAdapter() {
        return adapterMode == AdapterMode.XH_MKMV;
    }

    public boolean usesDualSubspaceAdapter() {
        return adapterMode == AdapterMode.MKMV || adapterMode == AdapterMode.XH_MKMV;
    }

    public boolean usesBlendGate() {
        return mode == Mode.BLEND || mode == Mode.SLIDING_1C_BLEND_1C;
    }

    /**
     * Exact APC-safe sliding window size for paged serving so unaligned-prefix block eviction
     * never drops required local consumer context:
     * <ul>
     *   <li>{@code BLEND}: {@code 3 * C}</li>
     *   <li>{@code SLIDING_1C}: {@code C + max(blockSize, C)}</li>
     *   <li>{@code SLIDING_1C_BLEND_1C}: {@code 2 * C + max(blockSize, C)}</li>
     * </ul>
     */
    public static int computeApcSafeSlidingWindow(Mode mode, int chunkSize, int blockSize) {
        Preconditions.checkNotNull(mode, "mode must not be null");
        Preconditions.checkArgument(chunkSize > 0, "chunkSize must be positive, got %s", chunkSize);
        Preconditions.checkArgument(blockSize > 0, "blockSize must be positive, got %s", blockSize);
        int bsEff = Math.max(blockSize, chunkSize);
        switch (mode) {
            case BLEND:
                return 3 * chunkSize;
            case SLIDING_1C:
                return chunkSize + bsEff;
            case SLIDING_1C_BLEND_1C:
                return 2 * chunkSize + bsEff;
            default:
                throw new IllegalArgumentException(
                        "computeApcSafeSlidingWindow supports BLEND, SLIDING_1C, or SLIDING_1C_BLEND_1C; got " + mode);
        }
    }

    /**
     * Compute exact KV-cache memory for LastKV (full-horizon donor layers + bounded consumer windows)
     * compared against Full-KV.
     */
    public CacheMemoryReport computeCacheMemoryReport(
            int batchSize, int seqLen, int numKvHeads, int headDim, int elemBytes) {
        validate();
        Preconditions.checkArgument(batchSize > 0 && seqLen > 0 && numKvHeads > 0 && headDim > 0 && elemBytes > 0,
                "All memory report dimensions must be positive");
        long perTokLayer = 2L * numKvHeads * headDim * elemBytes;
        long fullKvBytes = (long) batchSize * numLayers * seqLen * perTokLayer;
        int nDonors = getNumDonorLayers();
        int nConsumers = numLayers - nDonors;
        long consWin = Math.min((long) seqLen, (long) chunkSize + sinkTokens);
        long lastKvBytes = (long) batchSize * (nDonors * (long) seqLen + nConsumers * consWin) * perTokLayer;
        double ratio = fullKvBytes / (double) Math.max(lastKvBytes, 1L);
        return CacheMemoryReport.builder()
                .numLayers(numLayers)
                .numDonorLayers(nDonors)
                .donorLayers(new ArrayList<>(donorLayerIds))
                .fullKvBytes(fullKvBytes)
                .lastKvBytes(lastKvBytes)
                .compressionRatio(ratio)
                .build();
    }

    public Map<String, Object> toMap() {
        validate();
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("mode", mode.wireName());
        out.put("num_layers", numLayers);
        out.put("donor_layer_ids", new ArrayList<>(donorLayerIds));
        out.put("chunk_size", chunkSize);
        out.put("sink_tokens", sinkTokens);
        out.put("adapter_mode", adapterMode.wireName());
        out.put("dyn_rank", dynRank);
        out.put("gated_dyn", gatedDyn);
        out.put("blend_ratio", blendRatio);
        out.put("vi_rms_norm", viRmsNorm);
        out.put("execution_mode", executionMode.wireName());
        out.put("freeze_backbone_mlp", freezeBackboneMlp);
        out.put("ce_chunk_tokens", ceChunkTokens);
        return out;
    }

    @SuppressWarnings("unchecked")
    public static LastKVConfig fromMap(Map<String, Object> data) {
        Preconditions.checkNotNull(data, "Config map must not be null");
        LastKVConfigBuilder b = LastKVConfig.builder();
        if (data.get("mode") != null) {
            b.mode(Mode.fromWireName(String.valueOf(data.get("mode"))));
        }
        if (data.get("num_layers") != null) {
            b.numLayers(((Number) data.get("num_layers")).intValue());
        }
        if (data.get("donor_layer_ids") instanceof Collection) {
            List<Integer> donors = new ArrayList<>();
            for (Object o : (Collection<?>) data.get("donor_layer_ids")) {
                donors.add(((Number) o).intValue());
            }
            b.donorLayerIds(donors);
        }
        if (data.get("chunk_size") != null) {
            b.chunkSize(((Number) data.get("chunk_size")).intValue());
        }
        if (data.get("sink_tokens") != null) {
            b.sinkTokens(((Number) data.get("sink_tokens")).intValue());
        }
        if (data.get("adapter_mode") != null) {
            b.adapterMode(AdapterMode.fromWireName(String.valueOf(data.get("adapter_mode"))));
        }
        if (data.get("dyn_rank") != null) {
            b.dynRank(((Number) data.get("dyn_rank")).intValue());
        }
        if (data.get("gated_dyn") != null) {
            b.gatedDyn(Boolean.parseBoolean(String.valueOf(data.get("gated_dyn"))));
        }
        if (data.get("blend_ratio") != null) {
            b.blendRatio(((Number) data.get("blend_ratio")).doubleValue());
        }
        if (data.get("vi_rms_norm") != null) {
            b.viRmsNorm(Boolean.parseBoolean(String.valueOf(data.get("vi_rms_norm"))));
        }
        if (data.get("execution_mode") != null) {
            b.executionMode(ExecutionMode.fromWireName(String.valueOf(data.get("execution_mode"))));
        }
        if (data.get("freeze_backbone_mlp") != null) {
            b.freezeBackboneMlp(Boolean.parseBoolean(String.valueOf(data.get("freeze_backbone_mlp"))));
        }
        if (data.get("ce_chunk_tokens") != null) {
            b.ceChunkTokens(((Number) data.get("ce_chunk_tokens")).intValue());
        }
        LastKVConfig cfg = b.build();
        cfg.validate();
        return cfg;
    }

    /**
     * Extract a {@link LastKVConfig} from a HuggingFace {@code config.json} map (supporting
     * nested {@code text_config} and {@code lastkv_*} keys).
     */
    @SuppressWarnings("unchecked")
    public static LastKVConfig fromHfConfig(Map<String, Object> hfConfig) {
        Preconditions.checkNotNull(hfConfig, "hfConfig must not be null");
        Map<String, Object> textCfg = hfConfig.get("text_config") instanceof Map
                ? (Map<String, Object>) hfConfig.get("text_config")
                : hfConfig;

        int numLayers = getInt(textCfg, "num_hidden_layers",
                getInt(hfConfig, "num_layers", getInt(hfConfig, "layers", 24)));
        int chunkSize = getInt(textCfg, "lastkv_chunk_size", getInt(textCfg, "chunk_size", 1024));
        int sinkTokens = getInt(textCfg, "lastkv_sink_tokens", 0);

        List<Integer> donors = new ArrayList<>();
        Object rawDonors = textCfg.get("lastkv_donor_layers");
        if (rawDonors instanceof Collection && !((Collection<?>) rawDonors).isEmpty()) {
            for (Object o : (Collection<?>) rawDonors) {
                donors.add(((Number) o).intValue());
            }
        } else if (textCfg.get("v_layer_abs") != null) {
            donors.add(((Number) textCfg.get("v_layer_abs")).intValue());
        } else {
            donors.add(numLayers - 1);
        }

        Mode mode;
        AdapterMode adapterMode;
        int dynRank = 0;
        boolean gatedDyn = false;

        if (textCfg.get("lastkv_chunk_size") != null) {
            Object pcm = textCfg.get("lastkv_prev_chunk_mode");
            mode = pcm != null ? Mode.fromWireName(String.valueOf(pcm)) : Mode.CHUNK_BLEND_PAGED;
            if (getBool(textCfg, "lastkv_use_xh_mkmv", false)) {
                adapterMode = AdapterMode.XH_MKMV;
            } else if (getBool(textCfg, "lastkv_use_ph_mkmv", false)
                    || getBool(textCfg, "lastkv_use_mkmv", false)) {
                adapterMode = AdapterMode.MKMV;
            } else {
                adapterMode = AdapterMode.NONE;
            }
            if (getBool(textCfg, "lastkv_use_dyn_adapter", false)) {
                dynRank = getInt(textCfg, "lastkv_dyn_rank", 0);
                gatedDyn = getBool(textCfg, "lastkv_gated_dyn", false);
            }
        } else if (textCfg.get("prev_chunk_mode") != null) {
            mode = Mode.fromWireName(String.valueOf(textCfg.get("prev_chunk_mode")));
            adapterMode = AdapterMode.NONE;
        } else {
            mode = Mode.SHARED_LAST;
            adapterMode = AdapterMode.NONE;
        }

        Double blendRatio = textCfg.get("blend_ratio") instanceof Number
                ? ((Number) textCfg.get("blend_ratio")).doubleValue()
                : null;
        boolean viRmsNorm = getBool(textCfg, "vi_rms_norm", true);

        LastKVConfig cfg = LastKVConfig.builder()
                .mode(mode)
                .numLayers(numLayers)
                .donorLayerIds(donors)
                .chunkSize(chunkSize)
                .sinkTokens(sinkTokens)
                .adapterMode(adapterMode)
                .dynRank(dynRank)
                .gatedDyn(gatedDyn)
                .blendRatio(blendRatio)
                .viRmsNorm(viRmsNorm)
                .build();
        cfg.validate();
        return cfg;
    }

    private static int getInt(Map<String, Object> map, String key, int defaultValue) {
        Object val = map.get(key);
        return val instanceof Number ? ((Number) val).intValue() : defaultValue;
    }

    private static boolean getBool(Map<String, Object> map, String key, boolean defaultValue) {
        Object val = map.get(key);
        if (val instanceof Boolean) {
            return (Boolean) val;
        }
        return val != null ? Boolean.parseBoolean(String.valueOf(val)) : defaultValue;
    }
}
