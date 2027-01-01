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

import org.nd4j.autodiff.samediff.ExternalMtpHeadProvider;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.convert.GGMLToSameDiffConverter;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.ggml.format.GGUFReader;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * {@link ExternalMtpHeadProvider} for standalone {@code .gguf} MTP / EAGLE-1/2 / EAGLE-3 /
 * DFlash / DFlash2 / DSpark sidecar head files.
 */
public class GgufExternalMtpHeadProvider implements ExternalMtpHeadProvider {

    @Override
    public boolean supports(Path headPath) {
        if (headPath == null || !Files.isRegularFile(headPath)) {
            return false;
        }
        return headPath.getFileName().toString().toLowerCase(Locale.ROOT).endsWith(".gguf");
    }

    @Override
    public InjectionResult inject(SameDiff targetDecoder, Path headPath) throws IOException {
        DataType dtype = TargetHiddenTapper.inferWorkingDtype(targetDecoder);
        try (GGUFReader reader = new GGUFReader(headPath.toFile())) {
            GGMLMetadata meta = reader.getMetadata();
            GGMLToSameDiffConverter converter = new GGMLToSameDiffConverter(
                    ConversionOptions.builder().targetDataType(dtype).build());
            Map<String, INDArray> raw = converter.loadWeightsFromGGUF(reader, reader.readTensorInfos(), null);
            if (isDFlashOrDSparkGguf(meta, raw)) {
                Map<String, INDArray> dflashWeights = normalizeGgufDFlashWeights(raw);
                Map<String, Object> dflashConfig = buildDFlashConfigFromGguf(meta, raw);
                return DFlash2GraphBuilder.inject(targetDecoder, dflashWeights, dflashConfig);
            }
            Map<String, INDArray> normalized = normalizeGgufHeadKeys(raw);
            ArchitectureConfig cfg = buildConfigFromGgufMetadata(meta);
            return ExternalMtpGraphBuilder.inject(targetDecoder, normalized, cfg, null);
        } catch (IOException e) {
            throw e;
        } catch (Exception e) {
            throw new IOException("Failed to inject GGUF external MTP head from " + headPath + ": " + e.getMessage(), e);
        }
    }

    public static boolean isDFlashOrDSparkGguf(GGMLMetadata meta, Map<String, INDArray> raw) {
        if (meta != null && meta.getArchitecture() != null) {
            String arch = meta.getArchitecture().toLowerCase(Locale.ROOT);
            if ("dflash".equals(arch) || "dflash2".equals(arch) || "dspark".equals(arch)) {
                return true;
            }
        }
        return raw != null && (raw.containsKey("markov_w1.weight")
                || raw.containsKey("enc.output_norm.weight"));
    }

    public static Map<String, INDArray> normalizeGgufDFlashWeights(Map<String, INDArray> raw) {
        Map<String, INDArray> out = new LinkedHashMap<>();
        if (raw == null) {
            return out;
        }
        for (Map.Entry<String, INDArray> e : raw.entrySet()) {
            String k = e.getKey();
            INDArray v = e.getValue();
            if (k == null || v == null) {
                continue;
            }
            if ("enc.output_norm.weight".equals(k)) {
                out.put("hidden_norm.weight", v);
            } else if ("output_norm.weight".equals(k)) {
                out.put("norm.weight", v);
            } else if ("token_embd.weight".equals(k)) {
                out.put("embed_tokens.weight", v);
            } else if ("output.weight".equals(k)) {
                out.put("lm_head.weight", v);
            } else if (k.startsWith("blk.")) {
                int dot = k.indexOf('.', 4);
                if (dot > 4) {
                    String layerIdx = k.substring(4, dot);
                    String rest = k.substring(dot + 1);
                    String mapped = mapGgufLayerSuffix(rest);
                    out.put("layers." + layerIdx + "." + mapped, v);
                } else {
                    out.put(k, v);
                }
            } else {
                out.put(k, v);
            }
        }
        return out;
    }

    private static String mapGgufLayerSuffix(String rest) {
        switch (rest) {
            case "attn_norm.weight": return "input_layernorm.weight";
            case "attn_q.weight": return "self_attn.q_proj.weight";
            case "attn_k.weight": return "self_attn.k_proj.weight";
            case "attn_v.weight": return "self_attn.v_proj.weight";
            case "attn_output.weight": return "self_attn.o_proj.weight";
            case "attn_q_norm.weight": return "self_attn.q_norm.weight";
            case "attn_k_norm.weight": return "self_attn.k_norm.weight";
            case "ffn_norm.weight": return "post_attention_layernorm.weight";
            case "ffn_gate.weight": return "mlp.gate_proj.weight";
            case "ffn_up.weight": return "mlp.up_proj.weight";
            case "ffn_down.weight": return "mlp.down_proj.weight";
            default: return rest;
        }
    }

    public static Map<String, Object> buildDFlashConfigFromGguf(GGMLMetadata meta, Map<String, INDArray> raw) {
        Map<String, Object> cfg = new LinkedHashMap<>();
        Map<String, Object> dc = new LinkedHashMap<>();
        if (meta == null) {
            cfg.put("dflash_config", dc);
            return cfg;
        }
        if (meta.getHiddenSize() > 0) cfg.put("hidden_size", meta.getHiddenSize());
        if (meta.getNumLayers() > 0) cfg.put("num_hidden_layers", meta.getNumLayers());
        if (meta.getNumAttentionHeads() > 0) cfg.put("num_attention_heads", meta.getNumAttentionHeads());
        if (meta.getNumKVHeads() > 0) cfg.put("num_key_value_heads", meta.getNumKVHeads());
        if (meta.getAttentionKeyLength() > 0) cfg.put("head_dim", meta.getAttentionKeyLength());
        if (meta.getLayerNormEpsilon() > 0f) cfg.put("rms_norm_eps", (double) meta.getLayerNormEpsilon());
        if (meta.getRopeFreqBase() > 0f) cfg.put("rope_theta", (double) meta.getRopeFreqBase());

        Map<String, Object> rawMeta = meta.getRawMetadata() != null ? meta.getRawMetadata() : Map.of();
        String arch = meta.getArchitecture() != null ? meta.getArchitecture().toLowerCase(Locale.ROOT) : "dflash";

        Object blockSize = lookupArchKey(rawMeta, arch, "block_size");
        if (blockSize instanceof Number) {
            int bs = ((Number) blockSize).intValue();
            cfg.put("block_size", bs);
            dc.put("block_size", bs);
        }
        Object maskId = lookupArchKey(rawMeta, arch, "mask_token_id");
        if (maskId instanceof Number) {
            long mid = ((Number) maskId).longValue();
            cfg.put("mask_token_id", mid);
            dc.put("mask_token_id", mid);
        }
        Object targetLayers = lookupArchKey(rawMeta, arch, "target_layers");
        if (targetLayers == null) {
            targetLayers = lookupArchKey(rawMeta, arch, "target_layer_ids");
        }
        List<Integer> taps = toIntList(targetLayers);
        if (!taps.isEmpty()) {
            dc.put("target_layer_ids", taps);
        }
        Object hasConf = lookupArchKey(rawMeta, arch, "has_confidence_head");
        if (hasConf != null) {
            boolean hc = toBool(hasConf, raw != null && raw.containsKey("conf_proj.weight"));
            cfg.put("enable_confidence_head", hc);
            dc.put("enable_confidence_head", hc);
        }
        Object sampleAnchor = lookupArchKey(rawMeta, arch, "sample_from_anchor");
        if (sampleAnchor != null) {
            boolean sa = toBool(sampleAnchor, true);
            cfg.put("sample_from_anchor", sa);
            dc.put("sample_from_anchor", sa);
        }
        Object swa = lookupArchKey(rawMeta, arch, "attention.sliding_window");
        if (swa instanceof Number && ((Number) swa).intValue() > 0) {
            cfg.put("use_sliding_window", true);
            cfg.put("sliding_window", ((Number) swa).intValue());
        } else {
            cfg.put("use_sliding_window", false);
        }
        int ropeDim = meta.getRopeDimensionCount();
        if (ropeDim <= 0) {
            List<Integer> sections = toIntList(lookupArchKey(rawMeta, arch, "rope.dimension_sections"));
            int sum = 0;
            for (int s : sections) {
                sum += s;
            }
            if (sum > 0) {
                ropeDim = sum * 2;
            }
        }
        if (ropeDim > 0) {
            cfg.put("rope_dim", ropeDim);
        }
        cfg.put("dflash_config", dc);
        return cfg;
    }

    private static Object lookupArchKey(Map<String, Object> rawMeta, String arch, String suffix) {
        Object v = rawMeta.get(arch + "." + suffix);
        if (v != null) return v;
        v = rawMeta.get("dflash." + suffix);
        if (v != null) return v;
        return rawMeta.get("dspark." + suffix);
    }

    private static List<Integer> toIntList(Object obj) {
        List<Integer> out = new ArrayList<>();
        if (obj instanceof int[]) {
            for (int x : (int[]) obj) out.add(x);
        } else if (obj instanceof long[]) {
            for (long x : (long[]) obj) out.add((int) x);
        } else if (obj instanceof List) {
            for (Object item : (List<?>) obj) {
                if (item instanceof Number) out.add(((Number) item).intValue());
            }
        }
        return out;
    }

    private static boolean toBool(Object obj, boolean def) {
        if (obj instanceof Boolean) return (Boolean) obj;
        if (obj instanceof Number) return ((Number) obj).intValue() != 0;
        if (obj instanceof String) return Boolean.parseBoolean(((String) obj).trim());
        return def;
    }

    static Map<String, INDArray> normalizeGgufHeadKeys(Map<String, INDArray> raw) {
        Map<String, INDArray> out = new LinkedHashMap<>();
        // Locate the first block index present in the GGUF (either blk.0.* or blk.<N>.*)
        int firstBlk = -1;
        for (String key : raw.keySet()) {
            if (key.startsWith("blk.")) {
                int dot = key.indexOf('.', 4);
                if (dot > 4) {
                    try {
                        int idx = Integer.parseInt(key.substring(4, dot));
                        if (firstBlk < 0 || idx < firstBlk) firstBlk = idx;
                    } catch (NumberFormatException ignored) {
                    }
                }
            }
        }
        String srcBlkPrefix = firstBlk >= 0 ? ("blk." + firstBlk + ".") : null;
        for (Map.Entry<String, INDArray> e : raw.entrySet()) {
            String k = e.getKey();
            if (srcBlkPrefix != null && k.startsWith(srcBlkPrefix)) {
                out.put("blk.0." + k.substring(srcBlkPrefix.length()), e.getValue());
            } else if ("output.weight".equals(k)) {
                out.put("lm_head.weight", e.getValue());
            } else if ("output_norm.weight".equals(k)) {
                out.put("norm.weight", e.getValue());
            } else if ("token_embd.weight".equals(k)) {
                out.put("embed_tokens.weight", e.getValue());
            } else {
                out.put(k, e.getValue());
            }
        }
        return out;
    }

    private static ArchitectureConfig buildConfigFromGgufMetadata(GGMLMetadata meta) {
        if (meta == null) return null;
        return ArchitectureConfig.builder()
                .numAttentionHeads(meta.getNumAttentionHeads())
                .numKVHeads(meta.getNumKVHeads())
                .headDim(meta.getAttentionKeyLength())
                .intermediateSize(meta.getIntermediateSize())
                .layerNormEpsilon(meta.getLayerNormEpsilon() > 0f
                        ? meta.getLayerNormEpsilon() : 1e-6f)
                .ropeFreqBase(meta.getRopeFreqBase() > 0f ? meta.getRopeFreqBase() : 10000.0f)
                .ropeDimensionCount(meta.getRopeDimensionCount())
                .ropeType(meta.getRopeType())
                .build();
    }
}
