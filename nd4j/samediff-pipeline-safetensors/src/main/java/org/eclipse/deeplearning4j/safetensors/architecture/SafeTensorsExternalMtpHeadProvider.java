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

package org.eclipse.deeplearning4j.safetensors.architecture;

import com.google.gson.Gson;
import com.google.gson.reflect.TypeToken;
import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.safetensors.SafeTensorsReader;
import org.nd4j.autodiff.samediff.ExternalMtpHeadProvider;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.architecture.ArchitectureConfig;
import org.nd4j.ggml.architecture.DFlash2GraphBuilder;
import org.nd4j.ggml.architecture.ExternalMtpGraphBuilder;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.io.File;
import java.io.IOException;
import java.lang.reflect.Type;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.stream.Stream;

/**
 * {@link ExternalMtpHeadProvider} for HuggingFace SafeTensors sidecar MTP / EAGLE-1/2 / EAGLE-3
 * predictor checkpoints (either a directory containing {@code *.safetensors} + optional
 * {@code config.json}, or a single {@code .safetensors} file).
 *
 * <p>Handles all standard HuggingFace EAGLE / NextN tensor naming conventions:</p>
 * <ul>
 *   <li>EAGLE-3 ({@code yuhuili/EAGLE3-*}, {@code lmsys/SGLang-EAGLE3-*}, {@code nvidia/*-Eagle3}):
 *       {@code fc.weight}, {@code midlayer.hidden_norm.weight}, {@code midlayer.input_layernorm.weight},
 *       {@code midlayer.self_attn.{q,k,v,o}_proj.weight}, {@code midlayer.post_attention_layernorm.weight},
 *       {@code midlayer.mlp.{gate,up,down}_proj.weight}, {@code norm.weight}, {@code lm_head.weight},
 *       {@code d2t} / {@code t2d}.</li>
 *   <li>EAGLE-1 / EAGLE-2: {@code fc.weight} ({@code [D, 2*D]}), {@code layers.0.*} or {@code midlayer.*}.</li>
 *   <li>Standalone NextN / DeepSeek / Qwen / GLM / MiMo MTP checkpoints: {@code mtp.*}, {@code layers.0.*},
 *       {@code model.layers.0.*}, {@code enorm}/{@code hnorm}/{@code eh_proj} (or {@code e_proj}/{@code h_proj}).</li>
 * </ul>
 */
@Slf4j
public class SafeTensorsExternalMtpHeadProvider implements ExternalMtpHeadProvider {

    private static final Gson GSON = new Gson();
    private static final Type MAP_TYPE = new TypeToken<Map<String, Object>>() {}.getType();

    @Override
    public boolean supports(Path headPath) {
        if (headPath == null || !Files.exists(headPath)) {
            return false;
        }
        if (Files.isRegularFile(headPath)) {
            return headPath.getFileName().toString().toLowerCase(Locale.ROOT).endsWith(".safetensors");
        }
        if (Files.isDirectory(headPath)) {
            try (Stream<Path> s = Files.list(headPath)) {
                return s.anyMatch(p -> Files.isRegularFile(p)
                        && p.getFileName().toString().toLowerCase(Locale.ROOT).endsWith(".safetensors"));
            } catch (IOException e) {
                return false;
            }
        }
        return false;
    }

    @Override
    public InjectionResult inject(SameDiff targetDecoder, Path headPath) throws IOException {
        List<File> stFiles = collectSafeTensorsFiles(headPath);
        if (stFiles.isEmpty()) {
            throw new IOException("No .safetensors files found at " + headPath);
        }
        Map<String, INDArray> rawWeights = SafeTensorsReader.loadFiles(stFiles);
        Map<String, Object> configMap = loadOptionalConfigJson(headPath);

        if (isDFlash2Checkpoint(rawWeights, configMap)) {
            return DFlash2GraphBuilder.inject(targetDecoder, rawWeights, configMap);
        }

        if (isNemoChonkMtpOverlay(rawWeights)) {
            Map<String, INDArray> overlay = normalizeNemoChonkOverlayWeights(rawWeights);
            return ExternalMtpGraphBuilder.inject(
                    targetDecoder, overlay, parseConfig(configMap), ExternalMtpGraphBuilder.FORMAT_NEMOCHONK_OVERLAY);
        }

        Map<String, INDArray> canonical = normalizeSafeTensorsHeadWeights(rawWeights);
        ArchitectureConfig cfg = parseConfig(configMap);
        String formatHint = inferFormatHintFromConfig(configMap);

        return ExternalMtpGraphBuilder.inject(targetDecoder, canonical, cfg, formatHint);
    }

    static List<File> collectSafeTensorsFiles(Path headPath) throws IOException {
        List<File> files = new ArrayList<>();
        if (Files.isRegularFile(headPath)) {
            files.add(headPath.toFile());
            return files;
        }
        try (Stream<Path> s = Files.list(headPath)) {
            s.filter(Files::isRegularFile)
                    .filter(p -> p.getFileName().toString().toLowerCase(Locale.ROOT).endsWith(".safetensors"))
                    .sorted(Comparator.comparing(p -> p.getFileName().toString()))
                    .forEach(p -> files.add(p.toFile()));
        }
        return files;
    }

    static Map<String, Object> loadOptionalConfigJson(Path headPath) throws IOException {
        Path dir = Files.isDirectory(headPath) ? headPath : headPath.getParent();
        if (dir == null) return null;
        Path cfgPath = dir.resolve("config.json");
        if (!Files.isRegularFile(cfgPath)) {
            return null;
        }
        String json = Files.readString(cfgPath, StandardCharsets.UTF_8);
        return GSON.fromJson(json, MAP_TYPE);
    }

    /**
     * Detects a DFlash2 parallel block-diffusion drafter checkpoint (e.g.
     * {@code RadixArk/Qwen4-35B-A3B-Dflash2}): {@code architectures} containing
     * {@code DFlash2DraftModel} / {@code DFlashDraftModel}, {@code dflash_config} in
     * {@code config.json}, or DFlash2-specific tensors ({@code candidate_selector.predecessor_codebook},
     * {@code layers.0.attention_conv.base_kernel}).
     */
    public static boolean isDFlash2Checkpoint(Map<String, INDArray> raw, Map<String, Object> configMap) {
        if (configMap != null) {
            Object archObj = configMap.get("architectures");
            if (archObj instanceof List) {
                for (Object item : (List<?>) archObj) {
                    if (item != null) {
                        String lower = item.toString().toLowerCase(Locale.ROOT);
                        if (lower.contains("dflash") || lower.contains("dspark")) {
                            return true;
                        }
                    }
                }
            }
            if (configMap.get("dflash_config") instanceof Map) {
                return true;
            }
        }
        if (raw == null || raw.isEmpty()) {
            return false;
        }
        return raw.containsKey("candidate_selector.predecessor_codebook")
                || raw.containsKey("model.candidate_selector.predecessor_codebook")
                || raw.containsKey("layers.0.attention_conv.base_kernel")
                || raw.containsKey("model.layers.0.attention_conv.base_kernel")
                || raw.containsKey("markov_w1.weight")
                || raw.containsKey("model.markov_w1.weight");
    }

    /**
     * Detects a NemoChonk EAGLE-3 MTP overlay (e.g. {@code eagle3_v10_crown.safetensors}):
     * fine-tuned {@code mtp_linear} / {@code mtp_fc_3tap} + {@code mtp_layers.0.*} tensors
     * intended to overlay NemoChonk's bundled {@code mtp_layers.0} (which supplies the 512 routed MXFP4 experts).
     */
    static boolean isNemoChonkMtpOverlay(Map<String, INDArray> raw) {
        if (raw == null || raw.isEmpty()) {
            return false;
        }
        boolean hasMtpGlue = raw.containsKey("mtp_fc_3tap.weight")
                || (raw.containsKey("mtp_linear.weight") && raw.containsKey("mtp_norm_e.weight"));
        boolean hasMtpLayer0 = false;
        boolean hasRoutedExperts = false;
        for (String k : raw.keySet()) {
            if (k.startsWith("mtp_layers.0.")) {
                hasMtpLayer0 = true;
                if (k.contains(".experts.")) {
                    hasRoutedExperts = true;
                }
            }
        }
        return hasMtpGlue && hasMtpLayer0 && !hasRoutedExperts;
    }

    /**
     * Normalizes NemoChonk EAGLE-3 MTP overlay keys into canonical {@code blk.0.*} keys consumed by
     * {@link ExternalMtpGraphBuilder#FORMAT_NEMOCHONK_OVERLAY}.
     */
    static Map<String, INDArray> normalizeNemoChonkOverlayWeights(Map<String, INDArray> raw) {
        Map<String, INDArray> out = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> e : raw.entrySet()) {
            String k = e.getKey();
            INDArray v = e.getValue();
            if ("mtp_norm_e.weight".equals(k)) {
                out.put("blk.0.nextn.enorm.weight", v);
            } else if ("mtp_norm_h.weight".equals(k)) {
                out.put("blk.0.nextn.hnorm.weight", v);
            } else if ("mtp_linear.weight".equals(k)) {
                out.put("blk.0.nextn.eh_proj.weight", v);
            } else if ("mtp_norm.weight".equals(k)) {
                out.put("blk.0.nextn.shared_head_norm.weight", v);
            } else if ("mtp_fc_3tap.weight".equals(k)) {
                out.put("blk.0.nextn.fc_3tap.weight", v);
            } else if (k.startsWith("mtp_layers.0.")) {
                String sub = k.substring("mtp_layers.0.".length());
                if ("attention_norm.weight".equals(sub)) {
                    out.put("blk.0.attn_norm.weight", v);
                } else if ("attention.wq.weight".equals(sub)) {
                    out.put("blk.0.attn_q.weight", v);
                } else if ("attention.wk.weight".equals(sub)) {
                    out.put("blk.0.attn_k.weight", v);
                } else if ("attention.wv.weight".equals(sub)) {
                    out.put("blk.0.attn_v.weight", v);
                } else if ("attention.wo.weight".equals(sub)) {
                    out.put("blk.0.attn_output.weight", v);
                } else if ("ffn_norm.weight".equals(sub)) {
                    out.put("blk.0.ffn_norm.weight", v);
                } else if ("shortcut_moe_pre_norm.weight".equals(sub)) {
                    out.put("blk.0.ffn_pre_exp_norm.weight", v);
                } else if ("gate.weight".equals(sub) || "ffn.gate.weight".equals(sub)) {
                    out.put("blk.0.ffn_gate_inp.weight", v);
                } else if ("router_biases".equals(sub) || "router_biases.bias".equals(sub)
                        || "ffn.router_biases".equals(sub)) {
                    out.put("blk.0.ffn_exp_probs_b.bias", v);
                } else if ("routed_expert_down_proj.weight".equals(sub)
                        || "ffn.routed_expert_down_proj.weight".equals(sub)) {
                    out.put("blk.0.ffn_latent_down.weight", v);
                } else if ("routed_expert_norm.weight".equals(sub)
                        || "ffn.routed_expert_norm.weight".equals(sub)) {
                    out.put("blk.0.ffn_routed_norm.weight", v);
                } else if ("routed_expert_up_proj.weight".equals(sub)
                        || "ffn.routed_expert_up_proj.weight".equals(sub)) {
                    out.put("blk.0.ffn_latent_up.weight", v);
                } else if ("shared_experts.w1.weight".equals(sub)
                        || "ffn.shared_experts.w1.weight".equals(sub)) {
                    out.put("blk.0.ffn_up_shexp.weight", v);
                } else if ("shared_experts.w2.weight".equals(sub)
                        || "ffn.shared_experts.w2.weight".equals(sub)) {
                    out.put("blk.0.ffn_down_shexp.weight", v);
                } else if ("attention.indexer.wk.weight".equals(sub)) {
                    out.put("blk.0.indexer.attn_k.weight", v);
                } else if ("attention.indexer.wq_b.weight".equals(sub)) {
                    out.put("blk.0.indexer.attn_q_b.weight", v);
                } else if ("attention.indexer.k_norm.weight".equals(sub)) {
                    out.put("blk.0.indexer.k_norm.weight", v);
                } else if ("attention.indexer.k_norm.bias".equals(sub)) {
                    out.put("blk.0.indexer.k_norm.bias", v);
                } else if ("attention.indexer.q_norm.weight".equals(sub)) {
                    out.put("blk.0.indexer.q_norm.weight", v);
                } else if ("attention.indexer.q_norm.bias".equals(sub)) {
                    out.put("blk.0.indexer.q_norm.bias", v);
                } else if ("attention.indexer.weights_proj.weight".equals(sub)
                        || "attention.indexer.wk_weights_proj.weight".equals(sub)) {
                    out.put("blk.0.indexer.proj.weight", v);
                }
            }
        }
        return out;
    }

    /**
     * Normalizes HuggingFace SafeTensors sidecar MTP / EAGLE-1/2 / EAGLE-3 keys into the
     * canonical schema expected by {@link ExternalMtpGraphBuilder}.
     */
    static Map<String, INDArray> normalizeSafeTensorsHeadWeights(Map<String, INDArray> raw) {
        Map<String, INDArray> out = new LinkedHashMap<>();

        // Determine layer prefix if present: midlayer., model.midlayer., mtp.layers.0., layers.0., model.layers.0., mtp.
        String layerPrefix = detectLayerPrefix(raw);

        for (Map.Entry<String, INDArray> e : raw.entrySet()) {
            String orig = e.getKey();
            INDArray val = e.getValue();
            String k = orig;
            if (k.startsWith("model.")) {
                k = k.substring("model.".length());
            }

            // Vocabulary mapping tables (EAGLE-3)
            if ("d2t".equals(k) || "draft_to_target".equals(k)) {
                out.put("d2t", val);
                continue;
            }
            if ("t2d".equals(k) || "target_to_draft".equals(k)) {
                out.put("t2d", val);
                continue;
            }

            // Top-level fusion / embedding / head / norm weights
            if ("fc.weight".equals(k) || "fc.bias".equals(k)) {
                out.put(k, val);
                continue;
            }
            if ("norm.weight".equals(k) || "final_norm.weight".equals(k)) {
                out.put("norm.weight", val);
                continue;
            }
            if ("lm_head.weight".equals(k) || "shared_head.head.weight".equals(k)) {
                out.put("lm_head.weight", val);
                continue;
            }
            if ("embed_tokens.weight".equals(k)) {
                out.put("embed_tokens.weight", val);
                continue;
            }
            if ("hidden_norm.weight".equals(k)) {
                out.put("hidden_norm.weight", val);
                continue;
            }

            // Strip detected layer prefix (e.g. midlayer., layers.0., mtp.layers.0., mtp.)
            String sub = k;
            if (layerPrefix != null && orig.startsWith(layerPrefix)) {
                sub = orig.substring(layerPrefix.length());
            } else if (layerPrefix != null && k.startsWith(layerPrefix)) {
                sub = k.substring(layerPrefix.length());
            }

            // NextN glue tensors
            if (sub.equals("enorm.weight") || sub.equals("pre_fc_norm_embedding.weight")) {
                out.put("blk.0.nextn.enorm.weight", val);
                continue;
            }
            if (sub.equals("hnorm.weight") || sub.equals("pre_fc_norm_hidden.weight")) {
                out.put("blk.0.nextn.hnorm.weight", val);
                continue;
            }
            if (sub.equals("eh_proj.weight") || sub.equals("fc.weight") && (raw.containsKey(layerPrefix + "enorm.weight")
                    || raw.containsKey(layerPrefix + "pre_fc_norm_embedding.weight"))) {
                out.put("blk.0.nextn.eh_proj.weight", val);
                continue;
            }
            if (sub.equals("e_proj.weight")) {
                out.put("blk.0.nextn.e_proj.weight", val);
                continue;
            }
            if (sub.equals("h_proj.weight")) {
                out.put("blk.0.nextn.h_proj.weight", val);
                continue;
            }
            if (sub.equals("shared_head.norm.weight") || sub.equals("norm.weight") && out.containsKey("blk.0.nextn.enorm.weight")) {
                out.put("blk.0.nextn.shared_head_norm.weight", val);
                continue;
            }
            if (sub.equals("shared_head.head.weight")) {
                out.put("blk.0.nextn.shared_head_head.weight", val);
                continue;
            }

            // EAGLE-3 hidden_norm inside midlayer
            if (sub.equals("hidden_norm.weight")) {
                out.put("hidden_norm.weight", val);
                continue;
            }

            // Standard decoder block tensors inside layer
            if (sub.equals("input_layernorm.weight")) {
                out.put("blk.0.attn_norm.weight", val);
            } else if (sub.equals("post_attention_layernorm.weight")) {
                out.put("blk.0.ffn_norm.weight", val);
            } else if (sub.equals("self_attn.q_proj.weight")) {
                out.put("blk.0.attn_q.weight", val);
            } else if (sub.equals("self_attn.q_proj.bias")) {
                out.put("blk.0.attn_q.bias", val);
            } else if (sub.equals("self_attn.k_proj.weight")) {
                out.put("blk.0.attn_k.weight", val);
            } else if (sub.equals("self_attn.k_proj.bias")) {
                out.put("blk.0.attn_k.bias", val);
            } else if (sub.equals("self_attn.v_proj.weight")) {
                out.put("blk.0.attn_v.weight", val);
            } else if (sub.equals("self_attn.v_proj.bias")) {
                out.put("blk.0.attn_v.bias", val);
            } else if (sub.equals("self_attn.o_proj.weight")) {
                out.put("blk.0.attn_output.weight", val);
            } else if (sub.equals("self_attn.o_proj.bias")) {
                out.put("blk.0.attn_output.bias", val);
            } else if (sub.equals("self_attn.q_norm.weight")) {
                out.put("blk.0.attn_q_norm.weight", val);
            } else if (sub.equals("self_attn.k_norm.weight")) {
                out.put("blk.0.attn_k_norm.weight", val);
            } else if (sub.equals("mlp.gate_proj.weight")) {
                out.put("blk.0.ffn_gate.weight", val);
            } else if (sub.equals("mlp.up_proj.weight")) {
                out.put("blk.0.ffn_up.weight", val);
            } else if (sub.equals("mlp.down_proj.weight")) {
                out.put("blk.0.ffn_down.weight", val);
            } else if (sub.startsWith("blk.0.")) {
                out.put(sub, val);
            } else {
                // Preserve already-canonical or auxiliary tensors
                out.put(orig, val);
            }
        }

        // If NextN checkpoint placed norm.weight alongside eh_proj/enorm, map to shared_head_norm.weight
        if ((out.containsKey("blk.0.nextn.enorm.weight") || out.containsKey("blk.0.nextn.eh_proj.weight"))
                && out.containsKey("norm.weight")
                && !out.containsKey("blk.0.nextn.shared_head_norm.weight")) {
            out.put("blk.0.nextn.shared_head_norm.weight", out.get("norm.weight"));
        }
        return out;
    }

    private static String detectLayerPrefix(Map<String, INDArray> raw) {
        String[] candidates = {
                "midlayer.",
                "model.midlayer.",
                "mtp.layers.0.",
                "model.mtp.layers.0.",
                "mtp.",
                "model.layers.0.",
                "layers.0."
        };
        for (String c : candidates) {
            for (String k : raw.keySet()) {
                if (k.startsWith(c)) {
                    return c;
                }
            }
        }
        return null;
    }

    private static ArchitectureConfig parseConfig(Map<String, Object> cfg) {
        if (cfg == null) return null;
        int numHeads = intVal(cfg, "num_attention_heads", 0);
        int numKvHeads = intVal(cfg, "num_key_value_heads", numHeads);
        int headDim = intVal(cfg, "head_dim", 0);
        int hidden = intVal(cfg, "hidden_size", 0);
        if (headDim <= 0 && hidden > 0 && numHeads > 0) {
            headDim = hidden / numHeads;
        }
        int inter = intVal(cfg, "intermediate_size", 0);
        float eps = floatVal(cfg, "rms_norm_eps", 1e-6f);
        float ropeTheta = floatVal(cfg, "rope_theta", 10000.0f);
        int ropeDim = intVal(cfg, "rope_dimension_count", headDim);
        return ArchitectureConfig.builder()
                .numAttentionHeads(numHeads)
                .numKVHeads(numKvHeads)
                .headDim(headDim)
                .intermediateSize(inter)
                .layerNormEpsilon(eps)
                .ropeFreqBase(ropeTheta)
                .ropeDimensionCount(ropeDim)
                .build();
    }

    private static String inferFormatHintFromConfig(Map<String, Object> cfg) {
        if (cfg == null) return null;
        Object archs = cfg.get("architectures");
        String archStr = archs != null ? archs.toString().toLowerCase(Locale.ROOT) : "";
        String modelType = String.valueOf(cfg.getOrDefault("model_type", "")).toLowerCase(Locale.ROOT);
        if (archStr.contains("eagle3") || modelType.contains("eagle3") || cfg.containsKey("draft_vocab_size")) {
            return ExternalMtpGraphBuilder.FORMAT_EAGLE3;
        }
        if (archStr.contains("eagle") || modelType.contains("eagle")) {
            return null; // Let weight inspection distinguish EAGLE-1/2 vs EAGLE-3
        }
        if (archStr.contains("mtp") || modelType.contains("mtp")) {
            return ExternalMtpGraphBuilder.FORMAT_NEXTN;
        }
        return null;
    }

    private static int intVal(Map<String, Object> m, String key, int def) {
        Object v = m.get(key);
        return v instanceof Number ? ((Number) v).intValue() : def;
    }

    private static float floatVal(Map<String, Object> m, String key, float def) {
        Object v = m.get(key);
        return v instanceof Number ? ((Number) v).floatValue() : def;
    }
}
