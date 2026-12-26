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

import org.eclipse.deeplearning4j.pipeline.PipelineLoader;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.config.ND4JInferenceWeightDataType;
import org.nd4j.ggml.architecture.ArchitectureConfig;
import org.nd4j.ggml.architecture.SenseNovaLoopArchitecture;
import org.nd4j.ggml.architecture.SenseNovaLoopArchitecture.LoopContext;
import org.nd4j.ggml.architecture.SenseNovaLoopArchitecture.MhcSettings;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * SafeTensors architecture builder for {@code sensenova/SenseNova-Loop-9B}
 * ({@code sensenova_loop}, {@code SenseNovaLoopForConditionalGeneration}).
 *
 * <p>Reuses {@link Qwen35SafeTensorsBuilder} to translate the Qwen3.5 hybrid text backbone weights
 * (plus copies the FP32 {@code mhc_attn.{weight,bias}} and {@code mhc_ffn.{weight,bias}} router
 * parameters per layer) and delegates looped + mHC graph construction to
 * {@link SenseNovaLoopArchitecture}.</p>
 */
public class SenseNovaLoopSafeTensorsBuilder implements SafeTensorsArchitecture {

    private static final Set<String> SUPPORTED = Set.of(
            "sensenova_loop",
            "sensenova-loop",
            "SenseNovaLoopForConditionalGeneration",
            "SenseNovaLoopModel"
    );

    @Override
    public String getName() {
        return "sensenova_loop";
    }

    @Override
    public Set<String> getSupportedArchitectures() {
        return SUPPORTED;
    }

    @Override
    public boolean canHandle(Map<String, Object> config) {
        if (config == null) {
            return false;
        }
        Object archField = config.get("architectures");
        if (archField instanceof List) {
            for (Object a : (List<?>) archField) {
                if (a != null && a.toString().toLowerCase(Locale.ROOT).startsWith("sensenovaloop")) {
                    return true;
                }
            }
        }
        Object modelType = config.get("model_type");
        return modelType != null && ("sensenova_loop".equalsIgnoreCase(modelType.toString())
                || "sensenova-loop".equalsIgnoreCase(modelType.toString()));
    }

    @Override
    public boolean shouldLoadTensor(String tensorName, Map<String, Object> config) {
        if (tensorName == null) {
            return false;
        }
        return !tensorName.startsWith("model.visual.")
                && !tensorName.startsWith("visual.")
                && !tensorName.startsWith("vision_tower.")
                && !tensorName.startsWith("mtp.");
    }

    @Override
    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config) {
        return buildGraph(weights, config, (PipelineLoader.LoadConfig) null);
    }

    @Override
    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config,
                               PipelineLoader.LoadConfig loadConfig) {
        ConversionOptions options = ConversionOptions.forInference();
        options.setTargetDataType(resolveDataType(loadConfig, config));
        return buildGraph(weights, config, options);
    }

    @SuppressWarnings("unchecked")
    public SameDiff buildGraph(Map<String, INDArray> weights, Map<String, Object> config,
                               ConversionOptions options) {
        ConversionOptions effective = options != null ? options : ConversionOptions.forInference();
        ArchitectureConfig baseConfig = Qwen35SafeTensorsBuilder.parseArchitectureConfig(config);
        // Disable MTP during trunk loop expansion; SenseNova-Loop ignores mtp.* on the trunk path.
        baseConfig.setNumMtpLayers(0);

        Map<String, Object> textCfg = config.get("text_config") instanceof Map
                ? (Map<String, Object>) config.get("text_config")
                : config;
        int gdnKeyHeads = getInt(textCfg, "linear_num_key_heads", baseConfig.getSsmGroupCount());

        Map<String, INDArray> canonical = Qwen35SafeTensorsBuilder.translateWeights(
                weights, baseConfig, null, effective.getTargetDataType(), null,
                effective.isReleaseConsumedWeights());

        // Copy mHC FP32 router weights per physical layer
        String lmPrefix = detectLanguageModelPrefix(weights);
        for (int i = 0; i < baseConfig.getNumLayers(); i++) {
            String srcPrefix = lmPrefix + "layers." + i + ".";
            String dstPrefix = "blk." + i + ".";
            copyIfPresentFp32(weights, canonical, srcPrefix + "mhc_attn.weight", dstPrefix + "mhc_attn.weight");
            copyIfPresentFp32(weights, canonical, srcPrefix + "mhc_attn.bias", dstPrefix + "mhc_attn.bias");
            copyIfPresentFp32(weights, canonical, srcPrefix + "mhc_ffn.weight", dstPrefix + "mhc_ffn.weight");
            copyIfPresentFp32(weights, canonical, srcPrefix + "mhc_ffn.bias", dstPrefix + "mhc_ffn.bias");
        }

        LoopContext ctx = parseLoopContext(config, baseConfig.getNumLayers(), gdnKeyHeads);
        return new SenseNovaLoopArchitecture().buildLoopedGraph(baseConfig, ctx, canonical, effective);
    }

    @SuppressWarnings("unchecked")
    public static LoopContext parseLoopContext(Map<String, Object> config, int numPhysLayers, int gdnKeyHeads) {
        Map<String, Object> loop = config.get("loop_settings") instanceof Map
                ? (Map<String, Object>) config.get("loop_settings")
                : null;
        if (loop == null) {
            throw new IllegalArgumentException("SenseNova-Loop config requires explicit loop_settings");
        }
        int start = getInt(loop, "start", -1);
        int end = getInt(loop, "end", -1);
        int evalCount = getInt(loop, "eval_count", -1);
        Object countsObj = loop.get("counts");
        if (countsObj instanceof List) {
            List<?> counts = (List<?>) countsObj;
            if (counts.size() != 1 || !(counts.get(0) instanceof Number)
                    || ((Number) counts.get(0)).intValue() != evalCount) {
                throw new IllegalArgumentException("Only fixed-count SenseNova-Loop checkpoints are supported");
            }
        }

        MhcSettings mhc = null;
        if (config.get("mhc") instanceof Map) {
            Map<String, Object> mhcMap = (Map<String, Object>) config.get("mhc");
            int mhcStart = getInt(mhcMap, "start", start);
            int mhcEnd = getInt(mhcMap, "end", end);
            int streams = getInt(mhcMap, "streams", 2);
            int iterations = getInt(mhcMap, "iterations", 20);
            boolean fixedId = mhcMap.get("fixed_identity") instanceof Boolean
                    && (Boolean) mhcMap.get("fixed_identity");
            double preScale = mhcMap.get("pre_scale") instanceof Number
                    ? ((Number) mhcMap.get("pre_scale")).doubleValue()
                    : 1.0;
            mhc = new MhcSettings(mhcStart, mhcEnd, streams, iterations, fixedId, preScale);
        }
        return new LoopContext(numPhysLayers, start, end, evalCount, mhc, gdnKeyHeads);
    }

    private static void copyIfPresentFp32(Map<String, INDArray> src, Map<String, INDArray> dst,
                                          String srcKey, String dstKey) {
        INDArray arr = src.get(srcKey);
        if (arr != null) {
            dst.put(dstKey, arr.dataType() == DataType.FLOAT ? arr : arr.castTo(DataType.FLOAT));
        }
    }

    private static String detectLanguageModelPrefix(Map<String, INDArray> weights) {
        for (String key : weights.keySet()) {
            if (key.startsWith("model.language_model.layers.") || key.equals("model.language_model.embed_tokens.weight")) {
                return "model.language_model.";
            }
            if (key.startsWith("language_model.model.layers.") || key.equals("language_model.model.embed_tokens.weight")) {
                return "language_model.model.";
            }
        }
        return "model.";
    }

    @Override
    public Map<String, String> getWeightNameMappings() {
        Map<String, String> m = new LinkedHashMap<>(new Qwen35SafeTensorsBuilder().getWeightNameMappings());
        m.put("model.language_model.layers.{layer}.mhc_attn.weight", "blk.{layer}.mhc_attn.weight");
        m.put("model.language_model.layers.{layer}.mhc_attn.bias", "blk.{layer}.mhc_attn.bias");
        m.put("model.language_model.layers.{layer}.mhc_ffn.weight", "blk.{layer}.mhc_ffn.weight");
        m.put("model.language_model.layers.{layer}.mhc_ffn.bias", "blk.{layer}.mhc_ffn.bias");
        return m;
    }

    private static DataType resolveDataType(PipelineLoader.LoadConfig loadConfig, Map<String, Object> config) {
        if (loadConfig != null) {
            if (loadConfig.convertToFloat32()) {
                return DataType.FLOAT;
            }
            String req = loadConfig.getDataType();
            if (req != null && !req.isBlank() && !"auto".equalsIgnoreCase(req.trim())) {
                ND4JInferenceWeightDataType parsed = ND4JInferenceWeightDataType.fromString(req);
                switch (parsed) {
                    case FLOAT32: return DataType.FLOAT;
                    case FLOAT16: return DataType.HALF;
                    case BFLOAT16: return DataType.BFLOAT16;
                    default: break;
                }
            }
        }
        Object dtype = config != null ? config.get("dtype") : null;
        if (dtype == null && config != null) {
            dtype = config.get("torch_dtype");
        }
        if (dtype != null) {
            String s = dtype.toString().toLowerCase(Locale.ROOT);
            if (s.contains("bfloat16") || s.equals("bf16")) {
                return DataType.BFLOAT16;
            }
            if (s.contains("float16") || s.equals("fp16") || s.equals("half")) {
                return DataType.HALF;
            }
        }
        return DataType.FLOAT;
    }

    private static int getInt(Map<String, Object> cfg, String key, int def) {
        Object v = cfg != null ? cfg.get(key) : null;
        return v instanceof Number ? ((Number) v).intValue() : def;
    }
}
