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

import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.Map;
import java.util.Set;

/**
 * Interface for model architecture handlers.
 * Each implementation handles a specific model architecture (LLaMA, BERT, etc.)
 * and knows how to build the corresponding SameDiff graph.
 */
public interface ModelArchitecture {

    /**
     * Get the primary name of this architecture (e.g., "llama", "bert")
     */
    String getName();

    /**
     * Get all supported variant names for this architecture.
     * For example, LLaMA architecture might support: ["llama", "llama2", "llama3", "codellama", "mistral"]
     */
    Set<String> getSupportedVariants();

    /**
     * Check if this architecture can handle the given model metadata.
     *
     * @param metadata the model metadata
     * @return true if this architecture can handle the model
     */
    boolean canHandle(GGMLMetadata metadata);

    /**
     * Build the SameDiff graph for this architecture.
     *
     * @param metadata the model metadata
     * @param weights  map of tensor names to weight arrays
     * @param options  conversion options
     * @return the constructed SameDiff graph
     */
    SameDiff buildGraph(GGMLMetadata metadata, Map<String, INDArray> weights, ConversionOptions options);

    /**
     * Whether this architecture can build a batched paged-KV decode graph compatible with
     * {@code ContinuousBatchEngine.PagedSameDiffStepBackend}.
     */
    default boolean supportsPagedDecodeGraph(GGMLMetadata metadata) {
        return false;
    }

    /**
     * Build a batched paged-KV decode graph sharing {@code weights} for continuous batching.
     */
    default SameDiff buildPagedDecodeGraph(GGMLMetadata metadata, Map<String, INDArray> weights,
                                           ConversionOptions options) {
        throw new UnsupportedOperationException(
                "Architecture " + getName() + " does not implement buildPagedDecodeGraph");
    }

    /** Number of KV heads per layer stored in paged KV block pools (differs from GQA head count for MLA). */
    default int pagedKvHeads(GGMLMetadata metadata) {
        ArchitectureConfig cfg = getConfig(metadata);
        return cfg != null ? cfg.getNumKVHeads() : 0;
    }

    /** Per-head width stored in paged KV block pools (latent + rope width for MLA). */
    default int pagedKvHeadDim(GGMLMetadata metadata) {
        ArchitectureConfig cfg = getConfig(metadata);
        if (cfg == null) {
            return 0;
        }
        return cfg.getHeadDim() > 0
                ? cfg.getHeadDim()
                : (cfg.getNumAttentionHeads() > 0 ? cfg.getHiddenSize() / cfg.getNumAttentionHeads() : 0);
    }

    /**
     * Get the expected tensor name patterns for this architecture.
     * Used for mapping GGML tensor names to SameDiff variable names.
     *
     * The map keys are GGML-style names (with {layer} placeholder),
     * and values are the corresponding SameDiff names.
     *
     * Example:
     * "blk.{layer}.attn_q.weight" -&gt; "model.layers.{layer}.self_attn.q_proj.weight"
     */
    Map<String, String> getTensorNamePatterns();

    /**
     * Get the default chat template type for this architecture.
     * Used by tests and generation pipelines to format prompts correctly.
     *
     * @return one of: "chatml", "llama2", "vicuna", "alpaca", "gemma", "phi", "plain", "none"
     */
    default String getDefaultChatTemplateType() {
        return "chatml";
    }

    /**
     * Get the system property name for the GGUF model path in tests.
     * Tests are gated on this property: {@code -D<name>=<path-to.gguf>}
     *
     * @return the system property name (e.g. "llama.gguf.path")
     */
    default String getModelSystemProperty() {
        return getName() + ".gguf.path";
    }

    /**
     * Get a reference test prompt appropriate for this architecture.
     * Returns a prompt that should produce a factual, verifiable answer.
     *
     * @return a simple test prompt
     */
    default String getReferencePrompt() {
        return "What is the capital of France?";
    }

    /**
     * Get expected substrings in the reference prompt's answer.
     * Used by degeneracy tests to verify the model produces coherent output.
     *
     * @return expected substrings (case-insensitive)
     */
    default String[] getReferenceExpected() {
        return new String[]{"Paris"};
    }

    /**
     * Get architecture-specific configuration from metadata.
     */
    default ArchitectureConfig getConfig(GGMLMetadata metadata) {
        // Prefer explicit attention.key_length from GGUF metadata for headDim.
        // This handles models where head_dim != hidden_size / num_attention_heads (e.g. Qwen3.5).
        int headDim = metadata.getAttentionKeyLength();
        int numMtpLayers = metadata.getNumMtpLayers();
        int numTargetLayers = metadata.getNumLayers() - numMtpLayers;
        if (numTargetLayers <= 0) {
            throw new IllegalArgumentException("GGUF block_count " + metadata.getNumLayers()
                    + " does not contain a target trunk after subtracting " + numMtpLayers
                    + " MTP predictor layer(s)");
        }
        MtpSpec mtpSpec = null;
        if (numMtpLayers > 0 && metadata.getRawMetadata() != null && metadata.getArchitecture() != null) {
            String archPrefix = metadata.getArchitecture();
            boolean hasHiddenFirst = metadata.getRawMetadata().containsKey(archPrefix + ".mtp.hidden_states_first");
            boolean hasMaskPos0 = metadata.getRawMetadata().containsKey(archPrefix + ".mtp.mask_position_zero");
            boolean hasProjMode = metadata.getRawMetadata().containsKey(archPrefix + ".mtp.projection_mode");
            if (hasHiddenFirst || hasMaskPos0 || hasProjMode) {
                MtpSpec.MtpSpecBuilder specBuilder = MtpSpec.builder();
                if (metadata.getArchBoolean("mtp.hidden_states_first", false)) {
                    specBuilder.concatOrder(MtpSpec.ConcatOrder.HIDDEN_FIRST);
                }
                if (metadata.getArchBoolean("mtp.mask_position_zero", false)) {
                    specBuilder.maskPositionZero(true);
                }
                String projMode = metadata.getArchString("mtp.projection_mode");
                if (projMode != null && !projMode.isBlank()) {
                    specBuilder.projectionMode(MtpSpec.ProjectionMode.valueOf(projMode.trim().toUpperCase()));
                }
                mtpSpec = specBuilder.build();
            }
        }
        return ArchitectureConfig.builder()
                .architectureName(metadata.getArchitecture())
                .numLayers(numTargetLayers)
                .numMtpLayers(numMtpLayers)
                .mtpSpec(mtpSpec)
                .hiddenSize(metadata.getHiddenSize())
                .intermediateSize(metadata.getIntermediateSize())
                .numAttentionHeads(metadata.getNumAttentionHeads())
                .numKVHeads(metadata.getNumKVHeads())
                .vocabSize(metadata.getVocabSize())
                .contextLength(metadata.getContextLength())
                .layerNormEpsilon(metadata.getLayerNormEpsilon())
                .ropeFreqBase(metadata.getRopeFreqBase())
                .ropeDimensionCount(metadata.getRopeDimensionCount())
                .headDim(headDim)
                .layerTypes(metadata.getLayerTypes())
                .fullAttentionInterval(metadata.getFullAttentionInterval())
                .ropeType(metadata.getRopeType())
                .ssmGroupCount(metadata.getSsmGroupCount())
                .exportRecurrentStatePrefixes(recurrentStatePrefixesRequested())
                .inPlaceRecurrentStateCommit(inPlaceRecurrentStateCommitRequested())
                .build();
    }

    /** Placeholder carrying the in-place recurrent state commit flag (INT32 scalar). */
    public static final String RECURRENT_STATE_COMMIT_NAME = "recurrent_state_commit";

    /**
     * In-place recurrent state commit (see {@code ArchitectureConfig#isInPlaceRecurrentStateCommit()}):
     * on unless {@code -Dnd4j.decode.inPlaceRecurrentCommit=false}.
     */
    public static boolean inPlaceRecurrentStateCommitRequested() {
        String value = System.getProperty("nd4j.decode.inPlaceRecurrentCommit");
        return value == null || !"false".equalsIgnoreCase(value.trim());
    }

    /**
     * Accepted-prefix checkpoint export adds one time-leading output per recurrent
     * (GDN/conv) layer to the built graph, letting an MTP step commit the accepted
     * prefix by selecting a checkpoint instead of re-running the target. On by
     * default ({@code nd4j.mtp.prefixSelect} unset or {@code auto|shadow|select});
     * {@code -Dnd4j.mtp.prefixSelect=off} builds the graph without the outputs.
     */
    public static boolean recurrentStatePrefixesRequested() {
        String mode = System.getProperty("nd4j.mtp.prefixSelect");
        return mode == null || !"off".equalsIgnoreCase(mode.trim());
    }

    /**
     * Opt-in MTP draft-head vocabulary subset: when {@code nd4j.mtp.draftVocabSubset=N}
     * is positive, the predictor's lm_head scores only token ids {@code [0, N)}.
     * Lossless (the target verifies with the full vocabulary); it trades draft
     * coverage of high ids for a cheaper per-draft output projection. 0/unset = off.
     */
    public static int mtpDraftVocabSubset() {
        String value = System.getProperty("nd4j.mtp.draftVocabSubset");
        if (value == null || value.trim().isEmpty()) {
            return 0;
        }
        int parsed = Integer.parseInt(value.trim());
        if (parsed < 0) {
            throw new IllegalArgumentException("nd4j.mtp.draftVocabSubset must be >= 0: " + value);
        }
        return parsed;
    }
}
