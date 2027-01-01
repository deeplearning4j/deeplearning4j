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

import lombok.extern.slf4j.Slf4j;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.ggml.format.GGMLTensorInfo;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.ServiceConfigurationError;
import java.util.ServiceLoader;
import java.util.Set;

/**
 * Registry for model architecture handlers.
 * Maps architecture names to their implementations.
 *
 * <p>A GGUF {@code general.architecture} resolves by exact name: a handler's primary name or one of its
 * variants, compared case-insensitively. Any family member (a name containing one of
 * {@link #REFUSED_FAMILY_FRAGMENTS}) that no handler registers is refused with an
 * {@link UnsupportedArchitectureException} that lists what a trunk for it would need; it is never built by
 * whichever neighbouring trunk happens to contain the name fragment, and never resolved by hash order:
 * the fallback scan walks the handlers in registration order, with {@link GenericArchitecture} last.</p>
 */
@Slf4j
public class ArchitectureRegistry {

    /** Insertion order matters: the fallback scan walks the handlers in registration order, Generic last. */
    private static final Map<String, ModelArchitecture> architectures =
            Collections.synchronizedMap(new LinkedHashMap<>());

    /** Name fragments of the families whose unregistered members are refused instead of guessed. */
    private static final List<String> REFUSED_FAMILY_FRAGMENTS = List.of(
            "llama", "qwen", "olmo", "phi", "granite", "mistral", "mixtral", "codestral", "pixtral",
            "gemma", "glm", "codegeex", "whisper");

    private static final String ROUTED_EXPERTS =
            "routed top-k expert FFN over the stacked ffn_gate_exps/ffn_up_exps/ffn_down_exps tensors "
                    + "(LLaMAArchitecture's own MoE FFN mixes every expert by its full softmax weight, reads "
                    + "per-expert ffn_gate.N tensors and returns its input when they are absent; RoutedMoeFfn is "
                    + "the stacked top-k builder but only the deepseek2 and glm4moe decoders call it)";

    private static final String SHARED_EXPERT_GATE =
            "sigmoid gate on the shared expert (ffn_gate_inp_shexp): no nd4j-ggml builder reads that tensor and "
                    + "RoutedMoeFfn adds the shared experts ungated";

    private static final String QK_NORM =
            "per-head attn_q_norm/attn_k_norm RMSNorm before RoPE in the plain Q/K/V attention path "
                    + "(the plain path applies it only for decoders that opt in)";

    private static final String VISION_TOWER =
            "the model's own vision tower and M-RoPE layout: Qwen3VLArchitecture hard-codes Qwen3-VL's 27 ViT "
                    + "blocks, DeepStack taps 8/16/24 and M-RoPE sections 24/20/20";

    private static final String GDN_HEAD_GROUPING =
            "grouped gated-delta-rule heads (Qwen3-Next has fewer key heads than value heads, GGUF "
                    + "ssm.group_count): LLaMAArchitecture.buildGDNAttention takes the head count from ssm_a and "
                    + "getGdnKeyHeads has no override on the GGUF path";

    private static final String GDN_BETA_ALPHA =
            "beta and alpha from one fused projection (Hugging Face in_proj_ba): buildGDNAttention reads separate "
                    + "ssm_beta/ssm_alpha tensors and silently substitutes a constant beta of 1 and a "
                    + "data-independent decay when they are absent";

    private static final String MAMBA2 =
            "the Mamba-2 recurrence (ssm_in/ssm_conv1d/ssm_a/ssm_dt/ssm_d/ssm_out interleaved with attention, "
                    + "llama.cpp llm_arch_is_hybrid): GraniteArchitecture has no mamba or ssm code at all";

    private static final String ALTUP =
            "gemma3n's AltUp/Laurel correction (blk.N.altup_* and laurel tensors): no nd4j-ggml builder "
                    + "reads them (GemmaArchitecture handles per-layer embeddings but has no altup code)";

    private static final String ATTENTION_TEMPERATURE_SCALE =
            "attention.temperature_scale applied to Q (llama.cpp mistral3.cpp inp_attn_scale, the llama-4 "
                    + "temperature tuning): MistralArchitecture has no temperature-scaling path";

    private static final String REALTIME_ADA_NORM =
            "the realtime ada RMS norm (ffn_norm_ada_down/ffn_norm_ada_up with the sinusoidal output-delay "
                    + "t_cond, Voxtral-realtime): MistralArchitecture has no ada-norm or delay path; mistral3 is also "
                    + "per-layer dense-or-MoE (softmax gating with expert_weights_scale and an optional shared expert)";

    private static final String SLIDING_WINDOW =
            "sliding-window attention on the local layers (attn_sliding_window): GraniteArchitecture's dense "
                    + "graph attends over the full context on every layer";

    private static final String NO_TRUNK_CLASS =
            "an architecture class registered under this name that validates its tensor set, norms, RoPE pairing "
                    + "and FFN/MoE layout (the LLaMA-family trunks are validated only for the registered names)";

    /** GGUF architectures of a refused family that have no trunk, mapped to what a trunk for each needs. */
    private static final Map<String, List<String>> MISSING_TRUNK_PIECES = Map.ofEntries(
            Map.entry("qwen2moe", List.of(ROUTED_EXPERTS, SHARED_EXPERT_GATE)),
            Map.entry("qwen3moe", List.of(ROUTED_EXPERTS, QK_NORM)),
            Map.entry("qwen2vl", List.of(VISION_TOWER)),
            Map.entry("qwen3vlmoe", List.of(VISION_TOWER, ROUTED_EXPERTS)),
            Map.entry("olmoe", List.of(ROUTED_EXPERTS)),
            Map.entry("phimoe", List.of(ROUTED_EXPERTS)),
            Map.entry("granitemoe", List.of(ROUTED_EXPERTS)),
            Map.entry("granitemoeshared", List.of(ROUTED_EXPERTS, SHARED_EXPERT_GATE)),
            Map.entry("granitehybrid", List.of(ROUTED_EXPERTS, SHARED_EXPERT_GATE, MAMBA2)),
            Map.entry("graniteswitch", List.of(ROUTED_EXPERTS)),
            Map.entry("granite_swa", List.of(SLIDING_WINDOW)),
            Map.entry("mistral3", List.of(ATTENTION_TEMPERATURE_SCALE, REALTIME_ADA_NORM)),
            Map.entry("gemma3n", List.of(ALTUP)));

    static {
        // Register built-in architectures
        register(new LLaMAArchitecture());
        // DeepSeek-V2/V3/R1 (GGUF architecture "deepseek2"): latent attention + routed MoE + NextN/MTP
        register(new DeepSeek2Architecture());
        register(new GraniteArchitecture());
        register(new MistralArchitecture());
        register(new GemmaArchitecture());
        register(new NemotronArchitecture());
        register(new LFM2Architecture());
        // Liquid AI LFM-3 (GGUF "lfm3"): 3-way hybrid conv(L=7) + SWA + full_attention (zero-tail partial RoPE) + head gate + sandwich norms
        register(new LFM3Architecture());
        // ByteDance Seed Ouro (GGUF "ouro"): looped universal transformer with sandwich norms and between-loop output norm
        register(new OuroArchitecture());
        // HRM-Text (GGUF "hrm_text"): alternating low/high transformer stacks with weightless norms and sigmoid-gated GQA
        register(new HrmTextArchitecture());
        // SenseNova-Loop (GGUF "sensenova_loop"): looped Qwen3.5 hybrid backbone + manifold-constrained hyper-connections (mHC)
        register(new SenseNovaLoopArchitecture());
        // Thinking Machines Lab Inkling-2 & Inkling-2-Loop (GGUF "inkling2", "inkling2_loop"): Block AttnRes + rel-bias zero-sink attn + SiTU MoE + cross-pass loop controller
        register(new Inkling2Architecture());
        // Z.ai GLM-5 / GLM-5.1 / GLM-5.2 (GGUF "glm-dsa") and GLM-5.4 (GGUF "glm-loop"): MLA + Lightning Indexer DSA + optional 2-cycle SWA loop + boundary gates + MoE
        register(new GlmLoopArchitecture());
        register(new OLMoArchitecture());
        register(new PhiArchitecture());
        register(new OpenELMArchitecture());
        register(new GptOssArchitecture());
        register(new MiniCpmO55AudioArchitecture());
        register(new WhisperArchitecture());
        register(new GLMArchitecture());
        register(new Llama4Architecture());
        register(new SmolVLM2Architecture());
        register(new Qwen3VLArchitecture());
        register(new MiniCPMVArchitecture());
        // MiniCPM-o 5.5 / MiniCPM-V 4.7 Vision Encoder + 16x Hierarchical Spatial Merger (GGUF mmproj "clip" + projector_type "minicpmo5")
        register(new MiniCpmO55VisionArchitecture());
        // Qwen3-Next (GGUF architecture "qwen3next"): hybrid gated-delta/full attention + routed MoE + NextN/MTP
        register(new Qwen3NextArchitecture());
        // Qwen3.5-MoE (GGUF architecture "qwen35moe"): the qwen35 hybrid layers with a routed FFN + NextN/MTP
        register(new Qwen35MoeArchitecture());
        // Qwen4 / Qwen4-MoE / Qwen4-Exp (GGUF "qwen4exp"): Hyper-Connections + GDN(sigmoid) + QSA + PLE + MoE/Dense + MTP
        register(new Qwen4Architecture());
        // Meta Muse Glimmer 1.0/1.5 (GGUF "muse-glimmer"): normed embeddings + SWA/NoPE + QK-norm + attn gate + sandwich norms + softcap
        register(new MuseGlimmerArchitecture());
        // Meta Muse Glimmer 1.0/1.5 Vision Encoder + Multimodal Adapter/Projection (GGUF mmproj "clip" + projector_type "muse_glimmer"/"muse_glimmer_1_5")
        register(new MuseGlimmerVisionArchitecture());
        // Mistral 5 / NemoChonk (GGUF "nemochonk"): 3-stream wide residual + GDP (Householder r=3) + NoPE MQA + DSA indexer + clamped ReLU^2 + Shortcut Latent MoE + MTP
        register(new NemoChonkArchitecture());
        // BitNet b1.58 (GGUF "bitnet"): sub-layer RMSNorm (attn_sub_norm/ffn_sub_norm) + bitnet.hidden_activation (relu2 for Microsoft 2B4T / silu for 1bitLLM) + TQ1_0/TQ2_0
        register(new BitNetArchitecture());
        // Tencent Hy4.1-Flash (GGUF "hy_v4_flash" / "hy4-flash"): multi-stream Hyper-Connections + hybrid SWA/DSA MLA + external Engram streaming + latent clamped-SwiGLU MoE
        register(new Hy4FlashArchitecture());
        register(new GenericArchitecture());
        loadServiceProviders();
    }

    private ArchitectureRegistry() {
        // Utility class
    }

    private static void loadServiceProviders() {
        ServiceLoader<ModelArchitecture> loader = ServiceLoader.load(ModelArchitecture.class);
        for (ModelArchitecture plugin : loader) {
            try {
                if (plugin != null && !(plugin instanceof GenericArchitecture)) {
                    register(plugin, true);
                    log.info("Loaded ModelArchitecture plugin via ServiceLoader: {} ({})",
                            plugin.getName(), plugin.getClass().getName());
                }
            } catch (Exception | ServiceConfigurationError e) {
                log.warn("Failed to load ModelArchitecture plugin via ServiceLoader: {}", e.getMessage(), e);
            }
        }
    }

    /**
     * Re-scan {@link ServiceLoader} for {@link ModelArchitecture} plugins declared under
     * {@code META-INF/services/org.nd4j.ggml.architecture.ModelArchitecture}.
     */
    public static void reloadPlugins() {
        loadServiceProviders();
    }

    /**
     * Register an architecture handler, overwriting any prior registration under the same name(s).
     * Registers both the primary name and all variant names.
     */
    public static void register(ModelArchitecture architecture) {
        register(architecture, true);
    }

    /**
     * Register an architecture handler.
     *
     * @param architecture handler to register
     * @param overwrite    when {@code false}, throws {@link IllegalStateException} if the primary name
     *                     or any variant is already registered
     */
    public static void register(ModelArchitecture architecture, boolean overwrite) {
        if (architecture == null || architecture.getName() == null || architecture.getName().isBlank()) {
            throw new IllegalArgumentException("ModelArchitecture and its primary name must be non-null");
        }
        synchronized (architectures) {
            if (!overwrite) {
                String primaryKey = normalize(architecture.getName());
                if (architectures.containsKey(primaryKey)) {
                    throw new IllegalStateException("Architecture already registered: " + architecture.getName());
                }
                if (architecture.getSupportedVariants() != null) {
                    for (String variant : architecture.getSupportedVariants()) {
                        if (variant != null && architectures.containsKey(normalize(variant))) {
                            throw new IllegalStateException("Architecture variant already registered: " + variant);
                        }
                    }
                }
            }
            architectures.put(normalize(architecture.getName()), architecture);
            if (architecture.getSupportedVariants() != null) {
                for (String variant : architecture.getSupportedVariants()) {
                    if (variant != null && !variant.isBlank()) {
                        architectures.put(normalize(variant), architecture);
                    }
                }
            }
        }
        log.debug("Registered architecture: {} with variants: {}",
                architecture.getName(), architecture.getSupportedVariants());
    }

    /**
     * Remove a registered architecture by name or variant key.
     *
     * @return the removed handler, or {@code null} if not registered
     */
    public static ModelArchitecture unregister(String name) {
        if (name == null) {
            return null;
        }
        return architectures.remove(normalize(name));
    }

    /**
     * Get an architecture by name
     */
    public static ModelArchitecture getArchitecture(String name) {
        return architectures.get(normalize(name));
    }

    /**
     * Detect the appropriate architecture from model metadata.
     *
     * @throws UnsupportedArchitectureException if the architecture is a {@code llama*} or {@code qwen*} name that
     *                                          no handler registers
     */
    public static ModelArchitecture detectArchitecture(GGMLMetadata metadata) {
        String archName = metadata.getArchitecture();

        if (archName != null) {
            String key = normalize(archName);
            ModelArchitecture registered = architectures.get(key);
            if (registered != null && registered.canHandle(metadata)) {
                return registered;
            }
            if (registered == null) {
                refuseUnregisteredFamilyMember(archName, key);
            }
        }

        // Try all registered non-generic architectures (e.g. CLIP mmproj vision projectors)
        List<ModelArchitecture> snapshot;
        synchronized (architectures) {
            snapshot = new ArrayList<>(architectures.values());
        }
        for (ModelArchitecture arch : snapshot) {
            if (!(arch instanceof GenericArchitecture) && arch.canHandle(metadata)) {
                return arch;
            }
        }

        // For unrecognized fine-tuned / derived checkpoints outside refused families, try
        // base-model provenance and structural tensor-signature compatibility before falling
        // back to GenericArchitecture (which imports 0 ops).
        ModelArchitecture inferred = inferCompatibleArchitecture(metadata);
        if (inferred != null) {
            return inferred;
        }

        // Fall back to generic architecture
        return architectures.get("generic");
    }

    /**
     * Attempt to map an unregistered architecture (typically a fine-tune or derivative model whose
     * converter wrote a new {@code general.architecture} name) to a compatible registered trunk.
     *
     * <p>Two ordered tiers, both fail-closed against incompatible structures (MoE, SSM, vision,
     * audio, AltUp, MLA, encoder-only):</p>
     * <ol>
     *   <li><b>Base-model provenance</b>: inspects {@code general.base_model.*} / {@code general.finetune}
     *       / {@code general.name} and verifies structural tensor compatibility when tensors are present.</li>
     *   <li><b>Structural tensor signature</b>: when tensors and core dimensions are present for a dense
     *       decoder ({@code expertCount == 0}) with no exotic tensors, maps standard split-QKV SwiGLU
     *       check-points to {@link LLaMAArchitecture} and fused-QKV/gate-up checkpoints to
     *       {@link PhiArchitecture}.</li>
     * </ol>
     *
     * @return a compatible registered trunk, or {@code null} when no safe mapping can be proven
     */
    private static ModelArchitecture inferCompatibleArchitecture(GGMLMetadata metadata) {
        if (metadata == null) {
            return null;
        }
        String archName = metadata.getArchitecture();
        if (archName != null) {
            String key = normalize(archName);
            if ("generic".equals(key) || "unknown".equals(key) || "bert".equals(key) || key.contains("clip")) {
                return null;
            }
        }

        List<GGMLTensorInfo> tensors = metadata.getTensors();
        boolean hasTensors = tensors != null && !tensors.isEmpty();
        Set<String> tensorNames = hasTensors ? collectTensorNames(tensors) : Collections.emptySet();

        // Tier 1: base-model provenance (e.g. general.base_model.0.name / repo_url)
        String baseArch = metadata.inferBaseArchitectureFromProvenance();
        if (baseArch != null) {
            ModelArchitecture candidate = architectures.get(normalize(baseArch));
            if (candidate != null && isSafeProvenanceTarget(candidate)
                    && isCompatibleWithTarget(candidate, metadata, tensorNames, hasTensors)) {
                log.info("Architecture '{}' is not directly registered; mapped via base-model provenance ('{}') to {}",
                        archName, baseArch, candidate.getClass().getSimpleName());
                return candidate;
            }
        }

        // Tier 2: structural tensor-signature fallback for dense decoder-only checkpoints
        if (!hasTensors
                || metadata.getNumLayers() <= 0
                || metadata.getHiddenSize() <= 0
                || metadata.getNumAttentionHeads() <= 0
                || metadata.getExpertCount() > 0) {
            return null;
        }

        if (hasUnsupportedExoticTensors(tensorNames, false)) {
            return null;
        }

        boolean hasCore = tensorNames.contains("token_embd.weight")
                && tensorNames.contains("output_norm.weight")
                && tensorNames.contains("blk.0.attn_norm.weight")
                && tensorNames.contains("blk.0.attn_output.weight")
                && tensorNames.contains("blk.0.ffn_down.weight");
        if (!hasCore) {
            return null;
        }

        // Standard dense GQA-SwiGLU LLaMA-layout decoder (e.g. EXAONE, Solar, SmolLM, InternLM3, Baichuan)
        boolean hasSplitQkv = tensorNames.contains("blk.0.attn_q.weight")
                && tensorNames.contains("blk.0.attn_k.weight")
                && tensorNames.contains("blk.0.attn_v.weight");
        boolean hasSwiGlu = tensorNames.contains("blk.0.ffn_gate.weight")
                && tensorNames.contains("blk.0.ffn_up.weight")
                && (tensorNames.contains("blk.0.ffn_norm.weight")
                        || tensorNames.contains("blk.0.post_attention_norm.weight"));
        boolean hasSandwichNorm = tensorNames.contains("blk.0.post_ffw_norm.weight");
        if (hasSplitQkv && hasSwiGlu && !tensorNames.contains("blk.0.attn_qkv.weight") && !hasSandwichNorm) {
            ModelArchitecture llama = architectures.get("llama");
            if (llama != null) {
                log.info("Architecture '{}' is not directly registered; mapped via dense GQA-SwiGLU tensor signature to {}",
                        archName, llama.getClass().getSimpleName());
                return llama;
            }
        }

        // Fused-QKV + fused-gate-up Phi-layout dense decoder
        if (tensorNames.contains("blk.0.attn_qkv.weight")
                && tensorNames.contains("blk.0.ffn_gate_up.weight")
                && tensorNames.contains("blk.0.ffn_norm.weight")
                && !hasSandwichNorm) {
            ModelArchitecture phi = architectures.get("phi3");
            if (phi != null) {
                log.info("Architecture '{}' is not directly registered; mapped via fused-QKV tensor signature to {}",
                        archName, phi.getClass().getSimpleName());
                return phi;
            }
        }

        return null;
    }

    /**
     * Trunks whose {@code buildGraph} reads tensors and hyperparameters safely for an arbitrary
     * {@code general.architecture} name without requiring exact-name generation switching (e.g.
     * Gemma 1/2/3/4 or Muse Glimmer strict assertions).
     */
    private static boolean isSafeProvenanceTarget(ModelArchitecture candidate) {
        return candidate instanceof LLaMAArchitecture
                || candidate instanceof MistralArchitecture
                || candidate instanceof PhiArchitecture
                || candidate instanceof GraniteArchitecture
                || candidate instanceof OLMoArchitecture
                || candidate instanceof NemotronArchitecture
                || candidate instanceof LFM2Architecture
                || candidate instanceof OpenELMArchitecture;
    }

    private static boolean isCompatibleWithTarget(ModelArchitecture candidate, GGMLMetadata metadata,
                                                  Set<String> tensorNames, boolean hasTensors) {
        boolean allowsMoe = candidate instanceof MistralArchitecture
                || candidate instanceof NemotronArchitecture
                || candidate instanceof LFM2Architecture;
        if (metadata.getExpertCount() > 0 && !allowsMoe) {
            return false;
        }
        if (!hasTensors) {
            return true;
        }
        boolean allowsSsm = candidate instanceof LLaMAArchitecture
                || candidate instanceof NemotronArchitecture
                || candidate instanceof LFM2Architecture;
        if (hasUnsupportedExoticTensors(tensorNames, allowsSsm)) {
            return false;
        }
        if (!tensorNames.contains("token_embd.weight") || !tensorNames.contains("output_norm.weight")) {
            return false;
        }
        if (candidate instanceof PhiArchitecture) {
            boolean hasFused = tensorNames.contains("blk.0.attn_qkv.weight")
                    && tensorNames.contains("blk.0.attn_output.weight");
            boolean hasSplit = tensorNames.contains("blk.0.attn_q.weight")
                    && tensorNames.contains("blk.0.attn_k.weight")
                    && tensorNames.contains("blk.0.attn_v.weight");
            return hasFused || hasSplit;
        }
        return tensorNames.contains("blk.0.attn_output.weight")
                && tensorNames.contains("blk.0.ffn_down.weight")
                && (tensorNames.contains("blk.0.attn_q.weight") || allowsSsm);
    }

    private static Set<String> collectTensorNames(List<GGMLTensorInfo> tensors) {
        Set<String> names = new HashSet<>(tensors.size() * 2);
        for (GGMLTensorInfo t : tensors) {
            if (t != null && t.getName() != null) {
                names.add(t.getName());
            }
        }
        return names;
    }

    private static boolean hasUnsupportedExoticTensors(Set<String> tensorNames, boolean allowSsm) {
        for (String name : tensorNames) {
            String lower = name.toLowerCase(Locale.ROOT);
            if (lower.contains("ffn_gate_exps") || lower.contains("ffn_up_exps")
                    || lower.contains("ffn_down_exps") || lower.contains("ffn_gate_inp")
                    || lower.contains("ffn_gate_shexp")
                    || lower.startsWith("v.blk.") || lower.startsWith("mm.")
                    || lower.startsWith("audio.") || lower.contains("altup")
                    || lower.contains("laurel") || lower.contains("attn_kv_a")
                    || lower.contains("attn_q_a") || lower.contains("attn_indexer")
                    || lower.contains("ffn_norm_ada") || lower.contains("per_layer_")
                    || lower.contains("attn_sinks") || lower.contains("token_types")
                    || lower.contains("position_embd") || lower.contains("encoder.layer")
                    || lower.startsWith("bert.") || lower.startsWith("transformer.h.")) {
                return true;
            }
            if (!allowSsm && (lower.contains("ssm_") || lower.contains("shortconv"))) {
                return true;
            }
        }
        return false;
    }

    /**
     * Check if an architecture is registered
     */
    public static boolean hasArchitecture(String name) {
        return architectures.containsKey(normalize(name));
    }

    /**
     * Get all registered architecture names
     */
    public static Set<String> getRegisteredArchitectures() {
        return architectures.keySet();
    }

    private static String normalize(String name) {
        return name.toLowerCase(Locale.ROOT);
    }

    /**
     * Refuse a {@code llama*} or {@code qwen*} name that no handler registers. The pieces listed are the known ones
     * for the GGUF architectures in {@link #MISSING_TRUNK_PIECES}; any other name of the family is refused for
     * lack of a validated class.
     */
    private static void refuseUnregisteredFamilyMember(String archName, String key) {
        for (String fragment : REFUSED_FAMILY_FRAGMENTS) {
            if (key.contains(fragment)) {
                List<String> pieces = MISSING_TRUNK_PIECES.get(key);
                if (pieces == null) {
                    pieces = List.of(NO_TRUNK_CLASS);
                }
                throw new UnsupportedArchitectureException(archName, pieces, registeredNamesContaining(fragment));
            }
        }
    }

    private static List<String> registeredNamesContaining(String fragment) {
        List<String> names = new ArrayList<>();
        synchronized (architectures) {
            for (String registered : architectures.keySet()) {
                if (registered.contains(fragment)) {
                    names.add(registered);
                }
            }
        }
        Collections.sort(names);
        return names;
    }
}
