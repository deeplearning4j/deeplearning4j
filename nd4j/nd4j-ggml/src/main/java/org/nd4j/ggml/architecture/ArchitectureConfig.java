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

package org.nd4j.ggml.architecture;

import lombok.Builder;
import lombok.Data;

import java.util.ArrayList;
import java.util.List;

/**
 * Configuration for model architecture.
 * Contains hyperparameters needed to construct the model graph.
 */
@Data
@Builder
public class ArchitectureConfig {

    /**
     * Number of target transformer layers. Bundled MTP predictor blocks are
     * tracked separately and are not part of the target trunk.
     */
    private int numLayers;

    /**
     * Number of bundled NextN/MTP predictor layers appended after the target trunk.
     */
    private int numMtpLayers;

    /**
     * Optional architecture identifier (e.g. GGUF {@code general.architecture} or HF {@code model_type})
     * used by {@link MtpStrategyRegistry} and diagnostics to select family-specific strategies.
     */
    private String architectureName;

    /**
     * Optional declarative {@link MtpSpec} overriding the default NextN predictor behavior
     * (concatenation order, split vs fused projection, position-0 masking, cache geometry).
     */
    private MtpSpec mtpSpec;

    /**
     * Hidden size / embedding dimension
     */
    private int hiddenSize;

    /**
     * Intermediate size for feed-forward layers
     */
    private int intermediateSize;

    /**
     * Number of attention heads
     */
    private int numAttentionHeads;

    /**
     * Number of key-value heads (for grouped-query attention)
     */
    private int numKVHeads;

    /**
     * Vocabulary size
     */
    private int vocabSize;

    /**
     * Maximum context/sequence length
     */
    private int contextLength;

    /**
     * Layer normalization epsilon
     */
    @Builder.Default
    private float layerNormEpsilon = 1e-5f;

    /**
     * RoPE frequency base
     */
    @Builder.Default
    private float ropeFreqBase = 10000.0f;

    /**
     * RoPE dimension count
     */
    private int ropeDimensionCount;

    /**
     * Whether to use RMS normalization (LLaMA-style) vs layer norm (BERT-style)
     */
    @Builder.Default
    private boolean useRmsNorm = true;

    /**
     * Whether to use SwiGLU activation (LLaMA-style) vs GELU (BERT-style)
     */
    @Builder.Default
    private boolean useSwiGLU = true;

    /**
     * Whether to use rotary position embeddings
     */
    @Builder.Default
    private boolean useRotaryEmbeddings = true;

    /**
     * Whether this is a decoder-only model
     */
    @Builder.Default
    private boolean decoderOnly = true;

    /**
     * Explicit head dimension. 0 means derive from hiddenSize / numAttentionHeads.
     * Some models (e.g. Qwen3.5) have head_dim != hidden_size / num_attention_heads.
     */
    private int headDim;

    /**
     * Per-layer type strings from GGUF metadata.
     * Example: ["linear_attention", "linear_attention", "linear_attention", "full_attention", ...]
     * Empty list means all layers use the default attention type.
     */
    @Builder.Default
    private List<String> layerTypes = new ArrayList<>();

    /**
     * Full attention interval: every Nth layer is full attention, rest are linear/GDN.
     * 0 means not specified (all layers same type). E.g., 4 means layers 3,7,11,15,... are full attention.
     */
    private int fullAttentionInterval;

    /**
     * Per-layer KV head counts. Some architectures (e.g., LFM-2) store head_count_kv
     * as a per-layer array where 0 means the layer has no attention.
     * Null means all layers use the global numKVHeads.
     */
    private List<Integer> kvHeadsPerLayer;

    /**
     * Fused RoPE pairing: 0 = split-half (dim i rotates with dim i + rotaryDims/2, ggml NEOX),
     * 1 = adjacent (dim 2i rotates with dim 2i + 1, ggml NORM). The value comes from the GGUF
     * architecture name unless the decoder sets it.
     */
    private int ropeType;

    // ========================================================================
    // MoE configuration
    // ========================================================================

    /**
     * Number of routed experts for MoE models. 0 = dense (no MoE).
     */
    private int numExperts;

    /**
     * Number of experts selected per token for MoE routing.
     */
    @Builder.Default
    private int numExpertsPerToken = 2;

    /**
     * Shared expert intermediate size. 0 = no shared experts.
     */
    private int sharedIntermediateSize;

    // ========================================================================
    // Routed-MoE configuration (DeepSeek-V2/V3 family, GLM-4.5 MoE)
    //
    // llama.cpp reads these from the GGUF keys {@code <arch>.expert_*},
    // {@code <arch>.leading_dense_block_count}
    // (llama.cpp src/models/deepseek2.cpp load_arch_hparams, glm4-moe.cpp load_arch_hparams).
    // ========================================================================

    /** Gating function id: unset (resolved per family by the architecture). */
    public static final int EXPERT_GATING_NONE = 0;
    /** Router probabilities are {@code softmax(logits)} (DeepSeek-V2). */
    public static final int EXPERT_GATING_SOFTMAX = 1;
    /** Router probabilities are {@code sigmoid(logits)} (DeepSeek-V3, GLM-4.5). */
    public static final int EXPERT_GATING_SIGMOID = 2;

    /**
     * Width of each routed expert's feed-forward ({@code expert_feed_forward_length}).
     * 0 = derive from the stacked expert tensors.
     */
    private int expertFeedForwardLength;

    /** Number of always-active shared experts ({@code expert_shared_count}). */
    private int numSharedExperts;

    /**
     * The first {@code leadingDenseBlockCount} decoder layers use a dense SwiGLU FFN instead of
     * routed experts ({@code leading_dense_block_count}).
     */
    private int leadingDenseBlockCount;

    /** Normalize the selected experts' weights to sum to one ({@code expert_weights_norm}). */
    private boolean expertWeightsNorm;

    /**
     * Routed scaling factor applied to the selected experts' weights
     * ({@code expert_weights_scale}). 0 and 1 both mean no scaling (llama.cpp
     * {@code llama-graph.cpp} build_moe_ffn skips the scale for those values).
     */
    @Builder.Default
    private float expertWeightsScale = 1.0f;

    /** Router gating function; one of the {@code EXPERT_GATING_*} constants. */
    private int expertGatingFunc;

    /**
     * Number of expert groups for group-limited routing ({@code expert_group_count}).
     * 0 or 1 disables group selection.
     */
    private int expertGroupCount;

    /** Number of expert groups kept per token ({@code expert_group_used_count}). */
    private int expertGroupUsedCount;

    // ========================================================================
    // Multi-head latent attention (MLA) configuration (DeepSeek-V2/V3 family)
    // ========================================================================

    /** Query low-rank bottleneck width ({@code attention.q_lora_rank}); 0 = direct query projection. */
    private int queryLoraRank;

    /** Key/value latent width ({@code attention.kv_lora_rank}); 0 = not an MLA model. */
    private int kvLoraRank;

    /**
     * Per-head query/key width before latent absorption: {@code qk_nope_head_dim + qk_rope_head_dim}
     * ({@code attention.key_length_mla}).
     */
    private int keyLengthMla;

    /** Per-head value width after the value up-projection ({@code attention.value_length_mla}). */
    private int valueLengthMla;

    // ========================================================================
    // YaRN rotary scaling (DeepSeek-V2/V3)
    // ========================================================================

    /** YaRN context-extension factor ({@code rope.scaling.factor}); 1 = no scaling. */
    @Builder.Default
    private float ropeScalingFactor = 1.0f;

    /** Pre-extension context length ({@code rope.scaling.original_context_length}); 0 = use contextLength. */
    private int ropeOriginalContextLength;

    /**
     * Attention-scale log multiplier ({@code rope.scaling.yarn_log_multiplier}); the GGUF value already
     * carries the converter's 0.1 factor, so the softmax scale is
     * {@code (1 + ropeYarnLogMultiplier * ln(ropeScalingFactor))^2 / sqrt(keyLengthMla)}.
     */
    private float ropeYarnLogMultiplier;

    /** YaRN fast-rotation correction bound (llama.cpp default). */
    @Builder.Default
    private float ropeYarnBetaFast = 32.0f;

    /** YaRN slow-rotation correction bound (llama.cpp default). */
    @Builder.Default
    private float ropeYarnBetaSlow = 1.0f;

    // ========================================================================
    // muP (maximal update parametrization) scaling multipliers
    // ========================================================================

    /**
     * Embedding multiplier (muP). Applied after token embedding gather.
     * Default 1.0 means no scaling.
     */
    @Builder.Default
    private double embeddingMultiplier = 1.0;

    /**
     * Attention multiplier (muP). Replaces 1/sqrt(d_k) scaling.
     * Default 0.0 means use standard 1/sqrt(d_k).
     */
    @Builder.Default
    private double attentionMultiplier = 0.0;

    /**
     * Residual multiplier (muP). Applied to residual connections.
     * Default 1.0 means no scaling.
     */
    @Builder.Default
    private double residualMultiplier = 1.0;

    /**
     * Logits scaling (muP). Applied to final logits before softmax.
     * Default 1.0 means no scaling.
     */
    @Builder.Default
    private double logitsScaling = 1.0;

    /**
     * Get the head dimension. Prefers explicit headDim when set,
     * otherwise falls back to hiddenSize / numAttentionHeads.
     */
    public int getHeadDimension() {
        if (headDim > 0) return headDim;
        if (numAttentionHeads == 0) return 0;
        return hiddenSize / numAttentionHeads;
    }

    /**
     * Get the number of KV heads for a specific layer.
     * Uses per-layer array if available, otherwise the global numKVHeads.
     */
    public int getNumKVHeadsForLayer(int layerIdx) {
        if (kvHeadsPerLayer != null && layerIdx < kvHeadsPerLayer.size()) {
            int perLayer = kvHeadsPerLayer.get(layerIdx);
            if (perLayer > 0) return perLayer;
        }
        return numKVHeads;
    }

    /**
     * Check if grouped-query attention is used
     */
    public boolean hasGroupedQueryAttention() {
        return numKVHeads > 0 && numKVHeads < numAttentionHeads;
    }

    /**
     * Emit accepted-prefix checkpoint outputs from the recurrent layers
     * (gated_delta_rule_with_prefix / causal_conv1d_with_prefix). Off by default:
     * the plain ops keep their exact legacy two-output graphs. When enabled, every
     * GDN/conv layer additionally exports a time-leading prefix tensor
     * ([W,B,H,D_k,D_v] / [W,B,D,K-1]) for accepted-prefix state selection in
     * bundled MTP decoding. Production target verification enables this before
     * graph freeze/capture; prefill and independent greedy references do not.
     */
    @Builder.Default
    private boolean exportRecurrentStatePrefixes = false;

    /**
     * Give every gated-delta-rule layer the shared INT32 scalar placeholder
     * {@link ModelArchitecture#RECURRENT_STATE_COMMIT_NAME}: while it is nonzero the
     * layers write their new state into their state inputs instead of their
     * {@code gdn_state_out} outputs. Callers feed 0 (identical to the flagless graph);
     * the native decode loop sets it around steps that commit, which removes the
     * per-token state copy. Off keeps the flagless op signature.
     */
    @Builder.Default
    private boolean inPlaceRecurrentStateCommit = false;

    // ========================================================================
    // Gated-delta (GDN) head facts
    // ========================================================================

    /**
     * Gated-delta KEY-head count ({@code ssm.group_count}; the value-head count is the
     * {@code ssm_a} vector's length). 0 = the key-head hook {@code getGdnKeyHeads} decides
     * (equal heads, the GGUF default).
     */
    private int ssmGroupCount;

    /**
     * Get the gated-delta key-head count for {@code valueHeads} value heads: the explicit
     * {@code ssm.group_count} when the config carries it, otherwise the architecture's
     * own rule.
     */
    public int getGdnKeyHeads(int valueHeads, int architectureRule) {
        if (ssmGroupCount > 0) return ssmGroupCount;
        return architectureRule;
    }

    /** Gated-delta value heads are GROUPED by key head: value head h reads q/k head h / group
     *  (the GatedDeltaRule op's own contract, and qwen3next's converter order). */
    public static final int GDN_V_HEADS_GROUPED = 1;
    /** Gated-delta value heads are TILED: value head h reads q/k head h % n_k (qwen35 GGUFs
     *  with {@code linear_num_key_heads != linear_num_value_heads}). */
    public static final int GDN_V_HEADS_TILED = 2;

    /**
     * The value-head order of the gated-delta tensors, one of the {@code GDN_V_HEADS_*}
     * constants. Unset (0) is valid only while the model's key and value head counts are
     * equal (the two orders coincide); a model with unequal heads must declare its order
     * explicitly -- the builder refuses an unequal-head model with no declared order
     * instead of inferring one silently.
     */
    private int gdnValueHeadOrder;

    /** The declared order, 0 when unset. */
    public int getGdnValueHeadOrder() {
        return gdnValueHeadOrder;
    }

    /**
     * The RECURRENT (gated-delta) layer indices from GGUF {@code attention.recurrent_layers},
     * when that array is present: the listed indices are the {@code linear_attention} layers and
     * every other index is full attention, overriding {@code fullAttentionInterval}.
     * Null/empty = not shipped (the interval rule stands).
     */
    private List<Integer> recurrentAttentionLayers;

    /** The recurrent layer indices, null when the GGUF does not ship the array. */
    public List<Integer> getRecurrentAttentionLayers() {
        return recurrentAttentionLayers;
    }

    /** The recurrent layer indices (builder/setter wiring; null keeps the interval rule). */
    public void setRecurrentAttentionLayers(List<Integer> indices) {
        this.recurrentAttentionLayers = indices;
    }

    // ========================================================================
    // Qwen4 / Qwen4-Exp extensions: Hyper-Connections, GDN output gate,
    // QSA sparse attention indexer, Per-Layer Embedding (PLE / Engram), M-RoPE
    // ========================================================================

    /** Number of parallel residual streams in Hyper-Connections (1 = standard single residual). */
    @Builder.Default
    private int hyperConnectionCount = 1;

    /** Bottleneck projection width of the Hyper-Connection gating MLP (e.g. 256 for Qwen4-35B-A3B). */
    private int hyperConnectionLowRank;

    /**
     * Output gate activation for Gated DeltaNet layers: {@code "silu"} (Qwen3.5 default) or
     * {@code "sigmoid"} (Qwen4).
     */
    @Builder.Default
    private String gdnOutputGateType = "silu";

    /** QSA indexer query head count (0 = dense full attention without QSA indexer). */
    private int indexerNumHeads;

    /** QSA indexer key/value head count (default 1 when QSA is enabled). */
    @Builder.Default
    private int indexerKvHeads = 1;

    /** QSA indexer per-head dimension (e.g. 128 for Qwen4-35B-A3B, 256 for Qwen4 dense). */
    private int indexerHeadDim;

    /** QSA token budget (e.g. 2048); selected blocks = budget / compressRatio. */
    private int indexerBudget;

    /** QSA key pooling compression ratio (e.g. 4); <= 1 disables block pooling. */
    private int indexerCompressRatio;

    /**
     * 0-indexed layer IDs that run Per-Layer Embedding (PLE / Engram) before attention HC.
     * Note: HuggingFace {@code ple_layer_ids} is 1-indexed; converters normalize to 0-indexed here.
     */
    @Builder.Default
    private List<Integer> pleLayerIds = new ArrayList<>();

    /** Per-layer embedding width (concatenated across all n-gram hash heads, e.g. 2048). */
    private int pleEmbedDim;

    /** Dilated depthwise causal Conv1d kernel size inside PLE (e.g. 4). */
    private int pleConvKernelSize;

    /** Maximum n-gram size for PLE hashing (e.g. 3 -> bigrams + trigrams, also conv dilation). */
    private int pleNgramSize;

    /** Number of hash heads per n-gram order (e.g. 8 -> (3-1)*8 = 16 total heads). */
    private int pleHeadsPerNgram;

    /** EOS token ID that resets PLE n-gram context history. */
    private int pleEosTokenId;

    /** Optional image token ID handled by PLE hashing (0 if unset). */
    private int pleImageTokenId;

    /** Explicit PLE SplitMix64 multipliers from GGUF {@code ple.layer_multipliers} (empty = derive). */
    @Builder.Default
    private List<Long> pleLayerMultipliers = new ArrayList<>();

    /** Explicit PLE per-head table offsets from GGUF {@code ple.head_offsets} (empty = derive). */
    @Builder.Default
    private List<Long> pleHeadOffsets = new ArrayList<>();

    /** Explicit PLE per-head prime vocab sizes from GGUF {@code ple.head_vocab_sizes} (empty = derive). */
    @Builder.Default
    private List<Long> pleHeadVocabSizes = new ArrayList<>();

    /** M-RoPE [T, H, W] section pair counts (e.g. [11, 11, 10] for Qwen4 rotary_dim=64). */
    private int[] mropeSection;
}
