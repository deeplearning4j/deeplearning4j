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

import lombok.extern.slf4j.Slf4j;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Registry for SafeTensors architecture builders.
 *
 * <p>Maps HuggingFace architecture names (from config.json "architectures" field)
 * to their corresponding graph builders. Auto-detects architecture from config.json.</p>
 *
 * <p>Example usage:</p>
 * <pre>{@code
 * Map<String, Object> config = parseConfigJson(configFile);
 * SafeTensorsArchitecture arch = SafeTensorsArchitectureRegistry.detect(config);
 * SameDiff graph = arch.buildGraph(weights, config);
 * }</pre>
 */
@Slf4j
public class SafeTensorsArchitectureRegistry {

    private static final Map<String, SafeTensorsArchitecture> architectures = new ConcurrentHashMap<>();

    static {
        register(new Qwen3VLSafeTensorsBuilder());
        register(new Qwen35SafeTensorsBuilder());
        register(new Qwen4SafeTensorsBuilder());
        register(new MuseGlimmerSafeTensorsBuilder());
        register(new SmolVLM2SafeTensorsBuilder());
        register(new Lfm3SafeTensorsBuilder());
        register(new OuroSafeTensorsBuilder());
        register(new HrmTextSafeTensorsBuilder());
        register(new SenseNovaLoopSafeTensorsBuilder());
        register(new Inkling2SafeTensorsBuilder());
        register(new GlmLoopSafeTensorsBuilder());
        register(new NemoChonkSafeTensorsBuilder());
    }

    private SafeTensorsArchitectureRegistry() {
    }

    /**
     * Register an architecture builder.
     */
    public static void register(SafeTensorsArchitecture architecture) {
        architectures.put(architecture.getName().toLowerCase(), architecture);
        for (String arch : architecture.getSupportedArchitectures()) {
            architectures.put(arch.toLowerCase(), architecture);
        }
        log.debug("Registered SafeTensors architecture: {} with variants: {}",
                architecture.getName(), architecture.getSupportedArchitectures());
    }

    /**
     * Detect the appropriate architecture from a parsed config.json.
     *
     * @param config parsed config.json map
     * @return the matching architecture builder, or null if none found
     */
    public static SafeTensorsArchitecture detect(Map<String, Object> config) {
        if (config == null) {
            return null;
        }

        // Check "architectures" field (HuggingFace standard)
        SafeTensorsArchitecture direct = detectDirect(config, config);
        if (direct != null) {
            return direct;
        }

        // Try each registered architecture
        for (SafeTensorsArchitecture arch : architectures.values()) {
            if (arch.canHandle(config)) {
                return arch;
            }
        }

        // Check nested text_config (multimodal wrappers / fine-tunes that wrap a known text trunk)
        Object textConfigObj = config.get("text_config");
        if (textConfigObj instanceof Map) {
            @SuppressWarnings("unchecked")
            Map<String, Object> textConfig = (Map<String, Object>) textConfigObj;
            SafeTensorsArchitecture fromText = detectByKey(textConfig);
            if (fromText != null) {
                log.info("SafeTensors config matched {} via nested text_config (outer model_type={})",
                        fromText.getName(), config.get("model_type"));
                return fromText;
            }
        }

        // Base-model provenance fallback for fine-tuned SafeTensors models with custom model_type/architectures
        if (hasTransformerStructure(config)) {
            SafeTensorsArchitecture fromProvenance = detectFromProvenance(config);
            if (fromProvenance != null) {
                log.info("SafeTensors config (model_type={}, architectures={}) mapped via base-model provenance to {}",
                        config.get("model_type"), config.get("architectures"), fromProvenance.getName());
                return fromProvenance;
            }
        }

        return null;
    }

    private static SafeTensorsArchitecture detectDirect(Map<String, Object> lookupSource, Map<String, Object> fullConfig) {
        Object archField = lookupSource.get("architectures");
        if (archField instanceof List) {
            for (Object arch : (List<?>) archField) {
                if (arch == null) {
                    continue;
                }
                String archName = arch.toString().toLowerCase(Locale.ROOT);
                SafeTensorsArchitecture builder = architectures.get(archName);
                if (builder != null && builder.canHandle(fullConfig)) {
                    return builder;
                }
            }
        }

        // Check "model_type" field
        Object modelType = lookupSource.get("model_type");
        if (modelType != null) {
            SafeTensorsArchitecture builder = architectures.get(modelType.toString().toLowerCase(Locale.ROOT));
            if (builder != null && builder.canHandle(fullConfig)) {
                return builder;
            }
        }
        return null;
    }

    private static SafeTensorsArchitecture detectByKey(Map<String, Object> subConfig) {
        Object archField = subConfig.get("architectures");
        if (archField instanceof List) {
            for (Object arch : (List<?>) archField) {
                if (arch == null) {
                    continue;
                }
                SafeTensorsArchitecture builder = architectures.get(arch.toString().toLowerCase(Locale.ROOT));
                if (builder != null) {
                    return builder;
                }
            }
        }
        Object modelType = subConfig.get("model_type");
        if (modelType != null) {
            return architectures.get(modelType.toString().toLowerCase(Locale.ROOT));
        }
        return null;
    }

    private static boolean hasTransformerStructure(Map<String, Object> config) {
        if (config.containsKey("num_hidden_layers") && config.containsKey("hidden_size")) {
            return true;
        }
        Object textConfigObj = config.get("text_config");
        if (textConfigObj instanceof Map) {
            Map<?, ?> tc = (Map<?, ?>) textConfigObj;
            return tc.containsKey("num_hidden_layers") && tc.containsKey("hidden_size");
        }
        return false;
    }

    private static SafeTensorsArchitecture detectFromProvenance(Map<String, Object> config) {
        List<String> hints = new ArrayList<>();
        collectProvenanceHints(config, hints);
        Object textConfigObj = config.get("text_config");
        if (textConfigObj instanceof Map) {
            @SuppressWarnings("unchecked")
            Map<String, Object> tc = (Map<String, Object>) textConfigObj;
            collectProvenanceHints(tc, hints);
        }
        for (String hint : hints) {
            String matchedKey = matchSafeTensorsProvenance(hint);
            if (matchedKey != null) {
                SafeTensorsArchitecture builder = architectures.get(matchedKey);
                if (builder != null) {
                    return builder;
                }
            }
        }
        return null;
    }

    private static void collectProvenanceHints(Map<String, Object> map, List<String> out) {
        addStringHint(map.get("base_model_name_or_path"), out);
        addStringHint(map.get("_name_or_path"), out);
        Object autoMap = map.get("auto_map");
        if (autoMap instanceof Map) {
            for (Object v : ((Map<?, ?>) autoMap).values()) {
                addStringHint(v, out);
            }
        }
    }

    private static void addStringHint(Object value, List<String> out) {
        if (value instanceof String) {
            String s = ((String) value).trim();
            if (!s.isEmpty()) {
                out.add(s);
            }
        }
    }

    private static String matchSafeTensorsProvenance(String hint) {
        String h = hint.toLowerCase(Locale.ROOT);
        if (h.contains("muse_glimmer") || h.contains("muse-glimmer") || h.contains("museglimmer")) {
            return "muse_glimmer";
        }
        if (h.contains("qwen3_5") || h.contains("qwen3.5") || h.contains("qwen35")
                || h.contains("qwen-3.5") || h.contains("qwen3_6") || h.contains("qwen3.6")
                || h.contains("qwen36") || h.contains("qwen-3.6")) {
            return "qwen3_5";
        }
        if (h.contains("qwen4") || h.contains("qwen-4") || h.contains("qwen_4")) {
            return "qwen4";
        }
        if (h.contains("qwen3_vl") || h.contains("qwen3-vl") || h.contains("qwen3vl")
                || h.contains("qwen2_vl") || h.contains("qwen2.5-vl") || h.contains("qwen2.5_vl")) {
            return "qwen3_vl";
        }
        if (h.contains("lfm3") || h.contains("lfm-3") || h.contains("lfm_3")) {
            return "lfm3";
        }
        if (h.contains("sensenova-loop") || h.contains("sensenova_loop")) {
            return "sensenova_loop";
        }
        if (h.contains("inkling-2") || h.contains("inkling2")) {
            return "inkling2_loop";
        }
        if (h.contains("glm-5.4") || h.contains("glm_loop") || h.contains("glm-loop")
                || h.contains("glm-dsa") || h.contains("glm_dsa") || h.contains("glm_moe_dsa")
                || h.contains("glm-5.1") || h.contains("glm-5.2")) {
            return "glm_loop";
        }
        if (h.contains("ouro-1.4b") || h.contains("ouro-2.6b") || h.contains("/ouro")) {
            return "ouro";
        }
        if (h.contains("hrm-text") || h.contains("hrm_text")) {
            return "hrm_text";
        }
        if (h.contains("smolvlm") || h.contains("idefics3")) {
            return "smolvlm2";
        }
        return null;
    }

    /**
     * Get an architecture by name.
     */
    public static SafeTensorsArchitecture get(String name) {
        return architectures.get(name.toLowerCase());
    }

    /**
     * Check if an architecture is registered.
     */
    public static boolean has(String name) {
        return architectures.containsKey(name.toLowerCase());
    }

    /**
     * Get all registered architecture names.
     */
    public static Set<String> getRegisteredNames() {
        return architectures.keySet();
    }
}
