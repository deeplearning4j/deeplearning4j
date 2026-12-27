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
import com.google.gson.GsonBuilder;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;
import org.nd4j.ggml.architecture.MtpSpec;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * JSON-serializable declarative specification for mapping a HuggingFace SafeTensors model (and
 * optional NextN/MTP predictor layers) onto any registered GGML {@code ModelArchitecture}.
 *
 * <p>Allows newly released SafeTensors models that reuse an existing GGML trunk (e.g. LLaMA,
 * Qwen2/3, Qwen3-Next, Qwen3.5, DeepSeek-V2/V3, GLM-4.5, MiMo, EXAONE, or a custom SPI
 * {@code ModelArchitecture}) to be registered via JSON without writing a bespoke Java builder.</p>
 */
@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
public class SafeTensorsMappingSpec {

    private static final Gson GSON = new GsonBuilder().setPrettyPrinting().create();

    /** Primary architecture name registered in {@link SafeTensorsArchitectureRegistry}. */
    private String name;

    /** HF {@code architectures} and/or {@code model_type} strings handled by this spec. */
    @Builder.Default
    private List<String> supportedArchitectures = new ArrayList<>();

    /** Target {@code ModelArchitecture} name in {@code ArchitectureRegistry} (e.g. {@code "llama"}, {@code "deepseek2"}). */
    private String targetGgmlArchitecture;

    /** When {@code true}, RMSNorm weights are shifted by {@code +1.0} (Qwen3.5 / Gemma convention). */
    @Builder.Default
    private boolean rmsNormPlusOne = false;

    /** Default RoPE pairing type ({@code 0} = NEOX/split-half, {@code 1} = NORM/adjacent). */
    @Builder.Default
    private int defaultRopeType = 0;

    /** Default RoPE theta when omitted from {@code config.json}. */
    @Builder.Default
    private float defaultRopeTheta = 10000.0f;

    /** Default RMSNorm epsilon when omitted from {@code config.json}. */
    @Builder.Default
    private float defaultRmsNormEps = 1e-5f;

    /** Stack per-expert {@code mlp.experts.{e}.{gate,up,down}_proj.weight} into 3-D GGUF expert tensors. */
    @Builder.Default
    private boolean stackRoutedExperts = true;

    /**
     * Extra raw GGUF metadata overrides (unprefixed keys, e.g. {@code "expert_gating_func": 2},
     * written as {@code "<targetGgmlArchitecture>.<key>"}).
     */
    @Builder.Default
    private Map<String, Object> configOverrides = new LinkedHashMap<>();

    /** Optional custom HF→GGUF tensor rename rules applied after standard decoder translation. */
    @Builder.Default
    private List<WeightRule> weightRules = new ArrayList<>();

    /** Declarative NextN/MTP configuration. */
    @Builder.Default
    private MtpConfig mtp = new MtpConfig();

    /** Weight transformation kind for custom {@link WeightRule} entries. */
    public enum WeightKind {
        LINEAR,
        NORM,
        NORM_PLUS_ONE,
        BIAS,
        EMBED,
        CONV1D,
        RAW
    }

    /** Regex-based HF → canonical GGUF tensor mapping rule. */
    @Data
    @Builder
    @NoArgsConstructor
    @AllArgsConstructor
    public static class WeightRule {
        /** Java regex matching the HF tensor key (for {@code LINEAR}, matches the key without {@code .weight}). */
        private String pattern;
        /** Replacement producing the canonical GGUF tensor key (supports {@code $1}, {@code $2}, ...). */
        private String replacement;
        /** Conversion kind applied when copying the matched tensor. */
        @Builder.Default
        private WeightKind kind = WeightKind.RAW;
    }

    /** Declarative NextN/MTP options embedded in a {@link SafeTensorsMappingSpec}. */
    @Data
    @Builder
    @NoArgsConstructor
    @AllArgsConstructor
    public static class MtpConfig {
        @Builder.Default
        private boolean enabled = true;

        /** {@code "EMBED_FIRST"} (DeepSeek/Qwen/GLM) or {@code "HIDDEN_FIRST"} (MiMo/Inkling). */
        @Builder.Default
        private String concatOrder = "EMBED_FIRST";

        /** {@code "AUTO"}, {@code "FUSED_EH"}, or {@code "SPLIT_E_H"}. */
        @Builder.Default
        private String projectionMode = "AUTO";

        @Builder.Default
        private boolean maskPositionZero = false;

        @Builder.Default
        private boolean usesNextnEmbedding = true;

        @Builder.Default
        private boolean usesNextnSharedHead = true;

        @Builder.Default
        private boolean requireSharedHeadNorm = false;

        public MtpSpec toMtpSpec() {
            MtpSpec.ConcatOrder order = "HIDDEN_FIRST".equalsIgnoreCase(concatOrder)
                    ? MtpSpec.ConcatOrder.HIDDEN_FIRST
                    : MtpSpec.ConcatOrder.EMBED_FIRST;
            MtpSpec.ProjectionMode mode = MtpSpec.ProjectionMode.AUTO;
            if (projectionMode != null && !projectionMode.isBlank()) {
                mode = MtpSpec.ProjectionMode.valueOf(projectionMode.trim().toUpperCase(Locale.ROOT));
            }
            return MtpSpec.builder()
                    .concatOrder(order)
                    .projectionMode(mode)
                    .maskPositionZero(maskPositionZero)
                    .usesNextnEmbedding(usesNextnEmbedding)
                    .usesNextnSharedHead(usesNextnSharedHead)
                    .requireSharedHeadNorm(requireSharedHeadNorm)
                    .build();
        }
    }

    public static SafeTensorsMappingSpec fromJson(String json) {
        SafeTensorsMappingSpec spec = GSON.fromJson(json, SafeTensorsMappingSpec.class);
        validate(spec);
        return spec;
    }

    public static SafeTensorsMappingSpec fromFile(File file) throws IOException {
        try (InputStream is = new FileInputStream(file)) {
            return fromStream(is);
        }
    }

    public static SafeTensorsMappingSpec fromStream(InputStream stream) throws IOException {
        try (Reader reader = new InputStreamReader(stream, StandardCharsets.UTF_8)) {
            SafeTensorsMappingSpec spec = GSON.fromJson(reader, SafeTensorsMappingSpec.class);
            validate(spec);
            return spec;
        }
    }

    public String toJson() {
        return GSON.toJson(this);
    }

    private static void validate(SafeTensorsMappingSpec spec) {
        if (spec == null) {
            throw new IllegalArgumentException("SafeTensorsMappingSpec JSON parsed to null");
        }
        if (spec.getName() == null || spec.getName().isBlank()) {
            throw new IllegalArgumentException("SafeTensorsMappingSpec requires a non-blank 'name'");
        }
        if (spec.getTargetGgmlArchitecture() == null || spec.getTargetGgmlArchitecture().isBlank()) {
            throw new IllegalArgumentException(
                    "SafeTensorsMappingSpec '" + spec.getName() + "' requires 'targetGgmlArchitecture'");
        }
        if (spec.getSupportedArchitectures() == null) {
            spec.setSupportedArchitectures(new ArrayList<>());
        }
        if (spec.getConfigOverrides() == null) {
            spec.setConfigOverrides(new LinkedHashMap<>());
        }
        if (spec.getWeightRules() == null) {
            spec.setWeightRules(new ArrayList<>());
        }
        if (spec.getMtp() == null) {
            spec.setMtp(new MtpConfig());
        }
    }
}
