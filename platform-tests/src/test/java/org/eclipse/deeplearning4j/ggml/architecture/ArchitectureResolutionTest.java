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

package org.eclipse.deeplearning4j.ggml.architecture;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.serde.ModelLoadingContext;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.ggml.GGMLImportException;
import org.nd4j.ggml.architecture.ArchitectureRegistry;
import org.nd4j.ggml.architecture.DeepSeek2Architecture;
import org.nd4j.ggml.architecture.GLMArchitecture;
import org.nd4j.ggml.architecture.GlmLoopArchitecture;
import org.nd4j.ggml.architecture.GemmaArchitecture;
import org.nd4j.ggml.architecture.GenericArchitecture;
import org.nd4j.ggml.architecture.GptOssArchitecture;
import org.nd4j.ggml.architecture.GraniteArchitecture;
import org.nd4j.ggml.architecture.HrmTextArchitecture;
import org.nd4j.ggml.architecture.Inkling2Architecture;
import org.nd4j.ggml.architecture.LFM2Architecture;
import org.nd4j.ggml.architecture.LFM3Architecture;
import org.nd4j.ggml.architecture.LLaMAArchitecture;
import org.nd4j.ggml.architecture.Llama4Architecture;
import org.nd4j.ggml.architecture.MiniCPMVArchitecture;
import org.nd4j.ggml.architecture.MistralArchitecture;
import org.nd4j.ggml.architecture.ModelArchitecture;
import org.nd4j.ggml.architecture.MuseGlimmerArchitecture;
import org.nd4j.ggml.architecture.MuseGlimmerVisionArchitecture;
import org.nd4j.ggml.architecture.NemoChonkArchitecture;
import org.nd4j.ggml.architecture.NemotronArchitecture;
import org.nd4j.ggml.architecture.OLMoArchitecture;
import org.nd4j.ggml.architecture.OpenELMArchitecture;
import org.nd4j.ggml.architecture.OuroArchitecture;
import org.nd4j.ggml.architecture.PhiArchitecture;
import org.nd4j.ggml.architecture.Qwen35MoeArchitecture;
import org.nd4j.ggml.architecture.Qwen3NextArchitecture;
import org.nd4j.ggml.architecture.Qwen3VLArchitecture;
import org.nd4j.ggml.architecture.Qwen4Architecture;
import org.nd4j.ggml.architecture.SenseNovaLoopArchitecture;
import org.nd4j.ggml.architecture.SmolVLM2Architecture;
import org.nd4j.ggml.architecture.UnsupportedArchitectureException;
import org.nd4j.ggml.architecture.WhisperArchitecture;
import org.eclipse.deeplearning4j.safetensors.architecture.MuseGlimmerSafeTensorsBuilder;
import org.eclipse.deeplearning4j.safetensors.architecture.Qwen35SafeTensorsBuilder;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitecture;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitectureRegistry;
import org.nd4j.ggml.convert.GGMLToSameDiffConverter;
import org.nd4j.ggml.format.GGMLDataType;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.ggml.format.GGMLTensorInfo;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeSet;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Resolution of a GGUF {@code general.architecture} to its handler is by exact registered name. Synthetic
 * metadata drives every case; the converter case writes a header-only GGUF file. No case loads an ND4J
 * backend, hence {@code TagNames.BACKEND_FREE}.
 */
@DisplayName("GGUF architecture resolution")
@Tag(TagNames.BACKEND_FREE)
class ArchitectureResolutionTest {

    @TempDir
    Path tempDir;

    /**
     * GGUF architecture names that belong to a registered family but have no trunk: the llama.cpp names
     * whose graph needs routed/shared-expert-gated MoE, Mamba-2 hybrid, vision, or another feature no
     * class builds (each refusal lists its own pieces), plus two synthetic names of the same families.
     * (qwen3next and qwen35moe have trunks now: Qwen3NextArchitecture / Qwen35MoeArchitecture.)
     */
    private static final List<String> UNIMPLEMENTED = List.of(
            "qwen2moe", "qwen3moe", "qwen2vl", "qwen3vlmoe",
            "olmoe", "phimoe",
            "granitemoe", "granitemoeshared", "granitehybrid", "graniteswitch", "granite_swa",
            "mistral3", "gemma3n",
            "qwen-custom", "llama-custom");

    /** Every registered name with the handler class that must resolve it. */
    private static Map<String, Class<? extends ModelArchitecture>> resolutionTable() {
        Map<String, Class<? extends ModelArchitecture>> table = new LinkedHashMap<>();
        add(table, LLaMAArchitecture.class,
                "llama", "llama2", "llama3", "codellama", "yi", "deepseek",
                "qwen", "qwen2", "qwen3", "qwen3.5", "qwen35", "internlm", "internlm2", "exaone",
                "mimo", "mimo2");
        add(table, DeepSeek2Architecture.class,
                "deepseek2", "deepseek_v2", "deepseek-v2", "deepseekv2",
                "deepseek3", "deepseek_v3", "deepseek-v3", "deepseekv3");
        add(table, Qwen3VLArchitecture.class,
                "qwen3vl", "qwen3_vl", "qwen2_vl", "qwen2.5_vl", "qwen25_vl", "qwen2.5-vl", "qwen3-vl");
        add(table, Qwen3NextArchitecture.class, "qwen3next");
        add(table, Qwen35MoeArchitecture.class, "qwen35moe");
        add(table, Qwen4Architecture.class, "qwen4", "qwen4_exp", "qwen4_moe", "qwen4exp", "qwen4moe");
        add(table, MuseGlimmerArchitecture.class,
                "muse-glimmer", "muse_glimmer", "museglimmer", "muse_glimmer_text", "muse-glimmer-text");
        add(table, MuseGlimmerVisionArchitecture.class,
                "muse-glimmer-vision", "muse_glimmer_vision", "muse-glimmer-1.5-vision",
                "muse_glimmer_1_5_vision", "museglimmer-vision");
        add(table, GraniteArchitecture.class, "granite");
        add(table, MistralArchitecture.class, "mistral", "mixtral", "codestral", "pixtral", "mistral_nemo");
        add(table, GemmaArchitecture.class, "gemma", "gemma2", "gemma3", "gemma4");
        add(table, NemotronArchitecture.class, "nemotron", "nemotron_h", "nemotron_h_moe");
        add(table, LFM2Architecture.class, "lfm2", "lfm2moe");
        add(table, LFM3Architecture.class, "lfm3");
        add(table, OuroArchitecture.class, "ouro");
        add(table, HrmTextArchitecture.class, "hrm_text", "hrm-text", "hrm");
        add(table, SenseNovaLoopArchitecture.class, "sensenova_loop", "sensenova-loop");
        add(table, Inkling2Architecture.class, "inkling2", "inkling2_loop", "inkling2-loop");
        add(table, GlmLoopArchitecture.class, "glm-loop", "glm_loop", "glm-dsa", "glm_dsa", "glm_moe_dsa");
        add(table, OLMoArchitecture.class, "olmo", "olmo2");
        add(table, PhiArchitecture.class, "phi", "phi2", "phi3", "phi3.5", "phi4");
        add(table, OpenELMArchitecture.class, "openelm");
        add(table, GptOssArchitecture.class, "gpt-oss", "gptoss");
        add(table, WhisperArchitecture.class, "whisper", "whisper.encoder", "whisper.decoder");
        add(table, GLMArchitecture.class,
                "glm", "glm4", "chatglm", "chatglm3", "chatglm4", "glm-4", "codegeex", "glm4moe", "glm4_moe");
        add(table, Llama4Architecture.class, "llama4", "llama-4", "llama4-scout", "llama4-maverick");
        add(table, SmolVLM2Architecture.class, "smolvlm", "smolvlm2", "smolvlm2-video", "idefics3");
        add(table, MiniCPMVArchitecture.class,
                "minicpmv", "minicpm-v", "minicpm_v", "minicpm_v_4_5", "minicpmv45");
        add(table, NemoChonkArchitecture.class,
                "nemochonk", "nemo_chonk", "nemo-chonk", "mistral5", "mistral_5", "mistral-5");
        add(table, GenericArchitecture.class, "generic", "unknown");
        return table;
    }

    private static void add(Map<String, Class<? extends ModelArchitecture>> table,
                            Class<? extends ModelArchitecture> handler, String... names) {
        for (String name : names) {
            assertNull(table.put(name, handler), "duplicate table row " + name);
        }
    }

    private static GGMLMetadata metadata(String architecture) {
        return GGMLMetadata.builder().architecture(architecture).build();
    }

    private static Class<?> resolvedClass(String architecture) {
        return ArchitectureRegistry.detectArchitecture(metadata(architecture)).getClass();
    }

    @Test
    @DisplayName("Every implemented name resolves to its own registered handler")
    void everyImplementedNameResolvesToItsHandler() {
        List<String> failures = new ArrayList<>();
        for (Map.Entry<String, Class<? extends ModelArchitecture>> row : resolutionTable().entrySet()) {
            String name = row.getKey();
            ModelArchitecture detected = ArchitectureRegistry.detectArchitecture(metadata(name));
            if (detected.getClass() != row.getValue()) {
                failures.add(name + " resolved to " + detected.getClass().getSimpleName()
                        + ", expected " + row.getValue().getSimpleName());
            }
            if (detected != ArchitectureRegistry.getArchitecture(name)) {
                failures.add(name + " resolved to an instance other than the registered handler");
            }
        }
        assertTrue(failures.isEmpty(), String.join("\n", failures));
    }

    @Test
    @DisplayName("The table lists exactly the registered names")
    void tableListsExactlyTheRegisteredNames() {
        assertEquals(new TreeSet<>(ArchitectureRegistry.getRegisteredArchitectures()),
                new TreeSet<>(resolutionTable().keySet()));
    }

    @Test
    @DisplayName("Resolution does not depend on the case of the architecture string")
    void resolutionIgnoresCase() {
        assertEquals(LLaMAArchitecture.class, resolvedClass("Qwen2"));
        assertEquals(LLaMAArchitecture.class, resolvedClass("LLAMA3"));
        assertEquals(LLaMAArchitecture.class, resolvedClass("QWEN35"));
        assertEquals(Qwen3VLArchitecture.class, resolvedClass("Qwen3VL"));
        assertEquals(Qwen3NextArchitecture.class, resolvedClass("Qwen3Next"));
        assertEquals(DeepSeek2Architecture.class, resolvedClass("DeepSeek2"));
        assertThrows(UnsupportedArchitectureException.class, () -> resolvedClass("QWEN3NEXTMOE"));
    }

    @Test
    @DisplayName("CLIP mmproj metadata with Muse Glimmer projector_type resolves to MuseGlimmerVisionArchitecture")
    void clipMmprojResolvesMuseGlimmerVision() {
        for (String projectorType : new String[]{"muse_glimmer", "muse_glimmer_1_5"}) {
            Map<String, Object> raw = new LinkedHashMap<>();
            raw.put("clip.has_vision_encoder", Boolean.TRUE);
            raw.put("clip.projector_type", projectorType);
            GGMLMetadata meta = GGMLMetadata.builder()
                    .architecture("clip")
                    .rawMetadata(raw)
                    .build();
            assertEquals(MuseGlimmerVisionArchitecture.class,
                    ArchitectureRegistry.detectArchitecture(meta).getClass(),
                    "clip.projector_type=" + projectorType);
        }
    }

    @Test
    @DisplayName("A family name without a registered trunk is refused with the missing trunk pieces")
    void unimplementedNamesAreRefused() {
        for (String name : UNIMPLEMENTED) {
            assertFalse(ArchitectureRegistry.hasArchitecture(name), name + " must not be registered");
            assertNull(ArchitectureRegistry.getArchitecture(name), name);
            UnsupportedArchitectureException refused = assertThrows(UnsupportedArchitectureException.class,
                    () -> ArchitectureRegistry.detectArchitecture(metadata(name)), name);
            assertEquals(name, refused.getArchitecture());
            assertFalse(refused.getMissingTrunkPieces().isEmpty(), name + " must list its missing trunk pieces");
            assertTrue(refused.getMessage().contains("'" + name + "'"), refused.getMessage());
            assertTrue(refused.getMessage().contains("Missing trunk pieces"), refused.getMessage());
        }
    }

    @Test
    @DisplayName("The MoE/hybrid refusals name their own pieces, case-insensitively")
    void moeHybridRefusalsNameTheirPieces() {
        assertTrue(refusalPiecesOf("olmoe").contains("ffn_gate_exps"), "olmoe");
        assertTrue(refusalPiecesOf("phimoe").contains("ffn_gate_exps"), "phimoe");
        assertTrue(refusalPiecesOf("granitemoe").contains("ffn_gate_exps"), "granitemoe");
        assertTrue(refusalPiecesOf("granitemoeshared").contains("ffn_gate_inp_shexp"), "granitemoeshared");
        String hybrid = refusalPiecesOf("granitehybrid");
        assertTrue(hybrid.contains("ffn_gate_inp_shexp"), hybrid);
        assertTrue(hybrid.contains("Mamba-2"), hybrid);
        assertTrue(refusalPiecesOf("GRANITE_SWA").contains("sliding-window"), "granite_swa case");
        assertTrue(refusalPiecesOf("mistral3").contains("temperature_scale"), "mistral3");
        assertTrue(refusalPiecesOf("gemma3n").contains("AltUp"), "gemma3n");
    }

    /** The missing-pieces text of the refusal for one unimplemented family name. */
    private static String refusalPiecesOf(String name) {
        return assertThrows(UnsupportedArchitectureException.class,
                () -> ArchitectureRegistry.detectArchitecture(metadata(name))).getMissingTrunkPieces().toString();
    }

    @Test
    @DisplayName("qwen3next resolves to its own trunk (the routed-experts refusal moved to qwen3nextmoe-style names)")
    void qwen3NextResolvesToItsOwnTrunk() {
        assertEquals(Qwen3NextArchitecture.class, resolvedClass("qwen3next"));
        assertEquals(Qwen3NextArchitecture.class, ArchitectureRegistry.getArchitecture("qwen3next").getClass());
        // A name fragment no handler registers is still refused with the family's registered names.
        String qwen = registeredNamesListed("qwen3nextmoe");
        assertTrue(qwen.contains("qwen3next,"), qwen);
    }

    @Test
    @DisplayName("qwen35moe resolves to its own trunk (the routed-experts refusal moved to qwen2moe/qwen3moe)")
    void qwen35MoeResolvesToItsOwnTrunk() {
        assertEquals(Qwen35MoeArchitecture.class, resolvedClass("qwen35moe"));
        assertEquals(Qwen35MoeArchitecture.class, ArchitectureRegistry.getArchitecture("qwen35moe").getClass());
        // A name fragment no handler registers is still refused with the family's registered names.
        String qwen = registeredNamesListed("qwen35custom");
        assertTrue(qwen.contains("qwen35moe,"), qwen);
    }

    @Test
    @DisplayName("The refusal lists the registered names of the family")
    void refusalListsTheRegisteredNamesOfTheFamily() {
        String qwen = registeredNamesListed("qwen3nextmoe");
        for (String registered : List.of("qwen2,", "qwen35,", "qwen3next,", "qwen3vl,", "qwen4moe]", "qwen2_vl,")) {
            assertTrue(qwen.contains(registered), registered + " missing from " + qwen);
        }
        assertFalse(qwen.contains("llama"), qwen);
        String llama = registeredNamesListed("llama-custom");
        for (String registered : List.of("llama3,", "llama4,", "codellama,")) {
            assertTrue(llama.contains(registered), registered + " missing from " + llama);
        }
        assertFalse(llama.contains("qwen"), llama);
    }

    /** The registered-names tail of the refusal message for a name no handler registers. */
    private static String registeredNamesListed(String architecture) {
        String message = assertThrows(UnsupportedArchitectureException.class,
                () -> ArchitectureRegistry.detectArchitecture(metadata(architecture))).getMessage();
        int tail = message.lastIndexOf("registered names of this family:");
        assertTrue(tail >= 0, message);
        return message.substring(tail);
    }

    @Test
    @DisplayName("The LLaMA trunk claims only its registered names")
    void llamaTrunkClaimsOnlyItsRegisteredNames() {
        LLaMAArchitecture trunk = new LLaMAArchitecture();
        for (String name : trunk.getSupportedVariants()) {
            assertTrue(trunk.canHandle(metadata(name)), name);
            assertTrue(trunk.canHandle(metadata(name.toUpperCase(Locale.ROOT))), name.toUpperCase(Locale.ROOT));
        }
        for (String name : UNIMPLEMENTED) {
            assertFalse(trunk.canHandle(metadata(name)), name);
        }
        assertFalse(trunk.canHandle(metadata("llama-embed")));
        assertFalse(trunk.canHandle(metadata("mistral")));
        assertFalse(trunk.canHandle(metadata(null)));
    }

    @Test
    @DisplayName("The Qwen3-VL trunk claims only its registered names, whatever vision keys the file carries")
    void qwenVisionTrunkClaimsOnlyItsRegisteredNames() {
        Qwen3VLArchitecture trunk = new Qwen3VLArchitecture();
        for (String name : trunk.getSupportedVariants()) {
            assertTrue(trunk.canHandle(metadata(name)), name);
        }
        Map<String, Object> visionKeys = Map.<String, Object>of("vision.block_count", 27L);
        for (String name : List.of("qwen2vl", "qwen3vlmoe", "qwen3next", "qwen-vl-custom")) {
            GGMLMetadata withVision = GGMLMetadata.builder().architecture(name).rawMetadata(visionKeys).build();
            assertFalse(trunk.canHandle(withVision), name);
        }
        assertFalse(trunk.canHandle(metadata(null)));
    }

    @Test
    @DisplayName("A name outside the llama and qwen families that no handler claims falls back to generic")
    void unclaimedNamesFallBackToGeneric() {
        assertEquals(GenericArchitecture.class, resolvedClass("bert"));
        assertEquals(GenericArchitecture.class, resolvedClass("some_unknown_architecture"));
        assertEquals(GenericArchitecture.class, resolvedClass(null));
    }

    @Test
    @DisplayName("Unregistered fine-tuned architectures map via base-model provenance and inherit RoPE pairing")
    void fineTunedArchitecturesMapViaBaseModelProvenance() {
        Map<String, Object> mistralProv = Map.of(
                "general.base_model.0.name", "Mistral-7B-v0.3",
                "general.base_model.0.repo_url", "https://huggingface.co/mistralai/Mistral-7B-v0.3");
        GGMLMetadata solar = GGMLMetadata.builder()
                .architecture("solar")
                .rawMetadata(mistralProv)
                .tensors(denseLlamaTensors())
                .numLayers(32).hiddenSize(4096).numAttentionHeads(32)
                .build();
        assertEquals(MistralArchitecture.class, ArchitectureRegistry.detectArchitecture(solar).getClass());
        assertEquals(1, GGMLMetadata.inferRopeType("solar", mistralProv));

        Map<String, Object> exaoneProv = Map.of(
                "general.base_model.0.repo_url", "https://huggingface.co/LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct");
        GGMLMetadata exaoneFt = GGMLMetadata.builder()
                .architecture("exaone4")
                .rawMetadata(exaoneProv)
                .tensors(denseLlamaTensors())
                .numLayers(32).hiddenSize(4096).numAttentionHeads(32)
                .build();
        assertEquals(LLaMAArchitecture.class, ArchitectureRegistry.detectArchitecture(exaoneFt).getClass());
        assertEquals(0, GGMLMetadata.inferRopeType("exaone4", exaoneProv));

        Map<String, Object> llamaProv = Map.of("general.base_model.0.name", "meta-llama/Llama-3.1-8B-Instruct");
        assertEquals(1, GGMLMetadata.inferRopeType("hermes_custom", llamaProv));
        assertEquals(0, GGMLMetadata.inferRopeType("custom_q2", Map.of("general.base_model.0.name", "Qwen/Qwen2.5-7B-Instruct")));

        GGMLMetadata phiFt = GGMLMetadata.builder()
                .architecture("orca_mini_custom")
                .rawMetadata(Map.of("general.base_model.0.name", "microsoft/Phi-3.5-mini-instruct"))
                .tensors(fusedPhiTensors())
                .numLayers(32).hiddenSize(3072).numAttentionHeads(32)
                .build();
        assertEquals(PhiArchitecture.class, ArchitectureRegistry.detectArchitecture(phiFt).getClass());
    }

    @Test
    @DisplayName("Unregistered dense checkpoints without provenance map via structural tensor signature")
    void denseCheckpointsMapViaTensorSignature() {
        GGMLMetadata smol = GGMLMetadata.builder()
                .architecture("smollm2")
                .numLayers(24).hiddenSize(2048).numAttentionHeads(32)
                .tensors(denseLlamaTensors())
                .build();
        assertEquals(LLaMAArchitecture.class, ArchitectureRegistry.detectArchitecture(smol).getClass());

        GGMLMetadata fused = GGMLMetadata.builder()
                .architecture("custom_fused_decoder")
                .numLayers(24).hiddenSize(2048).numAttentionHeads(32)
                .tensors(fusedPhiTensors())
                .build();
        assertEquals(PhiArchitecture.class, ArchitectureRegistry.detectArchitecture(fused).getClass());
    }

    @Test
    @DisplayName("Provenance and tensor-signature fallback fail closed on MoE, SSM, AltUp, vision, and refused families")
    void provenanceAndStructuralFallbackFailClosed() {
        // MoE checkpoint claiming Llama base model must NOT route to dense LLaMAArchitecture
        List<GGMLTensorInfo> moeTensors = new ArrayList<>(denseLlamaTensors());
        moeTensors.add(tensor("blk.0.ffn_gate_exps.weight"));
        GGMLMetadata customMoe = GGMLMetadata.builder()
                .architecture("custom_moe")
                .expertCount(8).expertUsedCount(2)
                .numLayers(32).hiddenSize(4096).numAttentionHeads(32)
                .rawMetadata(Map.of("general.base_model.0.name", "meta-llama/Llama-3.1-8B"))
                .tensors(moeTensors)
                .build();
        assertEquals(GenericArchitecture.class, ArchitectureRegistry.detectArchitecture(customMoe).getClass());

        // Sandwich-norm or AltUp tensors must NOT blindly fall back to LLaMAArchitecture
        List<GGMLTensorInfo> sandwichTensors = new ArrayList<>(denseLlamaTensors());
        sandwichTensors.add(tensor("blk.0.post_ffw_norm.weight"));
        GGMLMetadata customSandwich = GGMLMetadata.builder()
                .architecture("custom_sandwich")
                .numLayers(32).hiddenSize(4096).numAttentionHeads(32)
                .tensors(sandwichTensors)
                .build();
        assertEquals(GenericArchitecture.class, ArchitectureRegistry.detectArchitecture(customSandwich).getClass());

        // Refused family names MUST still throw UnsupportedArchitectureException even with provenance + tensors
        GGMLMetadata refusedWithProv = GGMLMetadata.builder()
                .architecture("llama-custom")
                .numLayers(32).hiddenSize(4096).numAttentionHeads(32)
                .rawMetadata(Map.of("general.base_model.0.name", "meta-llama/Llama-3.1-8B"))
                .tensors(denseLlamaTensors())
                .build();
        assertThrows(UnsupportedArchitectureException.class,
                () -> ArchitectureRegistry.detectArchitecture(refusedWithProv));
    }

    @Test
    @DisplayName("SafeTensors registry resolves fine-tunes via nested text_config and base-model provenance")
    void safeTensorsRegistryResolvesFinetuneProvenance() {
        Map<String, Object> qwenFt = Map.of(
                "model_type", "custom_reasoning_ft",
                "architectures", List.of("CustomReasoningForCausalLM"),
                "base_model_name_or_path", "nvidia/Qwen3.6-27B-NVFP4",
                "num_hidden_layers", 64,
                "hidden_size", 5120);
        SafeTensorsArchitecture resolvedQwen = SafeTensorsArchitectureRegistry.detect(qwenFt);
        assertNotNull(resolvedQwen);
        assertEquals(Qwen35SafeTensorsBuilder.class, resolvedQwen.getClass());

        Map<String, Object> museFt = Map.of(
                "model_type", "custom_muse_wrapper",
                "_name_or_path", "meta-models/Muse-Glimmer-1.5-30B",
                "text_config", Map.of("num_hidden_layers", 48, "hidden_size", 5120));
        SafeTensorsArchitecture resolvedMuse = SafeTensorsArchitectureRegistry.detect(museFt);
        assertNotNull(resolvedMuse);
        assertEquals(MuseGlimmerSafeTensorsBuilder.class, resolvedMuse.getClass());

        Map<String, Object> nestedText = Map.of(
                "model_type", "custom_multimodal_wrapper",
                "text_config", Map.of("model_type", "muse_glimmer_text"));
        SafeTensorsArchitecture resolvedNested = SafeTensorsArchitectureRegistry.detect(nestedText);
        assertNotNull(resolvedNested);
        assertEquals(MuseGlimmerSafeTensorsBuilder.class, resolvedNested.getClass());

        // Missing transformer structure must fail closed (return null)
        Map<String, Object> noStructure = Map.of(
                "model_type", "unknown_non_transformer",
                "_name_or_path", "nvidia/Qwen3.6-27B-NVFP4");
        assertNull(SafeTensorsArchitectureRegistry.detect(noStructure));
    }

    private static GGMLTensorInfo tensor(String name) {
        return GGMLTensorInfo.builder()
                .name(name)
                .numDimensions(2)
                .shape(new long[]{64, 64})
                .dataType(GGMLDataType.GGML_TYPE_F16)
                .dataOffset(0L)
                .build();
    }

    private static List<GGMLTensorInfo> denseLlamaTensors() {
        return List.of(
                tensor("token_embd.weight"),
                tensor("output_norm.weight"),
                tensor("blk.0.attn_norm.weight"),
                tensor("blk.0.attn_q.weight"),
                tensor("blk.0.attn_k.weight"),
                tensor("blk.0.attn_v.weight"),
                tensor("blk.0.attn_output.weight"),
                tensor("blk.0.ffn_norm.weight"),
                tensor("blk.0.ffn_gate.weight"),
                tensor("blk.0.ffn_up.weight"),
                tensor("blk.0.ffn_down.weight"));
    }

    private static List<GGMLTensorInfo> fusedPhiTensors() {
        return List.of(
                tensor("token_embd.weight"),
                tensor("output_norm.weight"),
                tensor("blk.0.attn_norm.weight"),
                tensor("blk.0.attn_qkv.weight"),
                tensor("blk.0.attn_output.weight"),
                tensor("blk.0.ffn_norm.weight"),
                tensor("blk.0.ffn_gate_up.weight"),
                tensor("blk.0.ffn_down.weight"));
    }

    @Test
    @DisplayName("The converter refuses a model without a trunk before it builds any graph")
    void converterRefusesBeforeBuildingAnyGraph() throws IOException {
        for (String name : List.of("qwen2moe", "qwen3moe")) {
            File gguf = writeHeaderOnlyGguf(name);
            GGMLImportException refused = assertThrows(GGMLImportException.class,
                    () -> new GGMLToSameDiffConverter().convert(gguf, (ModelLoadingContext) null), name);
            assertTrue(refused.getCause() instanceof UnsupportedArchitectureException,
                    name + " cause: " + refused.getCause());
            assertTrue(refused.getMessage().contains("'" + name + "'"), refused.getMessage());
            assertTrue(refused.getMessage().contains("Missing trunk pieces"), refused.getMessage());
            assertFalse(refused.getMessage().contains("Could not build"), refused.getMessage());
        }
    }

    /** A GGUF file with no tensors and a single {@code general.architecture} entry. */
    private File writeHeaderOnlyGguf(String architecture) throws IOException {
        File file = tempDir.resolve(architecture + ".gguf").toFile();
        byte[] key = "general.architecture".getBytes(StandardCharsets.UTF_8);
        byte[] value = architecture.getBytes(StandardCharsets.UTF_8);
        ByteBuffer buffer = ByteBuffer.allocate(24 + Long.BYTES + key.length + Integer.BYTES + Long.BYTES
                + value.length).order(ByteOrder.LITTLE_ENDIAN);
        buffer.putInt(0x46554747);
        buffer.putInt(3);
        buffer.putLong(0);
        buffer.putLong(1);
        buffer.putLong(key.length);
        buffer.put(key);
        buffer.putInt(8);
        buffer.putLong(value.length);
        buffer.put(value);
        try (FileOutputStream out = new FileOutputStream(file)) {
            out.write(buffer.array());
        }
        return file;
    }
}
