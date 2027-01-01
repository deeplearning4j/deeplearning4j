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

package org.eclipse.deeplearning4j.llm.editing;

import lombok.Builder;
import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.llm.tokenizer.ChatTemplate;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.curation.TokenizedTextDataIterator;
import org.nd4j.linalg.dataset.curation.io.ContrastivePromptSet;
import org.nd4j.linalg.dataset.curation.io.FineTuneDatasetLoader;
import org.nd4j.linalg.factory.Nd4j;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * High-level orchestrator for the abliteration workflow.
 *
 * <p>Abliteration ("ablation + obliteration") is a training-free technique for
 * removing refusal behavior from language models. Based on the NeurIPS 2024 paper
 * "Refusal in Language Models Is Mediated by a Single Direction" (Arditi et al.).</p>
 *
 * <p>The workflow:</p>
 * <ol>
 *   <li>Collect activations from the model on harmful and harmless prompts</li>
 *   <li>Identify the refusal direction in the residual stream</li>
 *   <li>Orthogonalize target weight matrices against the refusal direction</li>
 * </ol>
 *
 * <p>Example usage:</p>
 * <pre>{@code
 * AbliterationResult result = AbliterationWorkflow.builder()
 *     .model(sameDiffModel)
 *     .config(AbliterationConfig.builder().method(Method.PROJECTED).build())
 *     .harmfulActivations(harmfulActMap)
 *     .harmlessActivations(harmlessActMap)
 *     .build()
 *     .execute();
 * }</pre>
 *
 * <p>For end-to-end usage with prompt-based activation collection:</p>
 * <pre>{@code
 * AbliterationResult result = AbliterationWorkflow.builder()
 *     .model(sameDiffModel)
 *     .config(AbliterationConfig.defaults())
 *     .harmfulPrompts(DefaultPromptSets.getDefaultHarmfulPrompts())
 *     .harmlessPrompts(DefaultPromptSets.getDefaultHarmlessPrompts())
 *     .modelInputs(inputMap)
 *     .build()
 *     .execute();
 * }</pre>
 */
@Slf4j
@Builder
public class AbliterationWorkflow {

    /** The SameDiff model to modify. */
    private final SameDiff model;

    /** Abliteration configuration. */
    @Builder.Default
    private final AbliterationConfig config = AbliterationConfig.defaults();

    /**
     * Pre-computed activations from harmful prompts.
     * Map from variable name to INDArray of shape [numSamples, hiddenDim].
     * If provided, harmfulPrompts is ignored.
     */
    private final Map<String, INDArray> harmfulActivations;

    /**
     * Pre-computed activations from harmless prompts.
     * Map from variable name to INDArray of shape [numSamples, hiddenDim].
     * If provided, harmlessPrompts is ignored.
     */
    private final Map<String, INDArray> harmlessActivations;

    /**
     * Harmful prompts for activation collection (used when harmfulActivations is null).
     */
    private final List<String> harmfulPrompts;

    /**
     * Harmless prompts for activation collection (used when harmlessActivations is null).
     */
    private final List<String> harmlessPrompts;

    /**
     * Legacy model inputs for forward pass (used only when no separate harmful/harmless
     * model inputs or tokenizer are provided).
     */
    private final Map<String, INDArray> modelInputs;

    /**
     * Pre-built forward inputs for harmful prompts (alternative to tokenizer-based prompt encoding).
     */
    private final Map<String, INDArray> harmfulModelInputs;

    /**
     * Pre-built forward inputs for harmless prompts (alternative to tokenizer-based prompt encoding).
     */
    private final Map<String, INDArray> harmlessModelInputs;

    /**
     * Optional LLM tokenizer used to encode harmfulPrompts and harmlessPrompts into distinct
     * model forward inputs (applies the tokenizer's chat template when configured).
     */
    private final Tokenizer tokenizer;

    /**
     * Optional lightweight tokenizer function (alternative to full {@link Tokenizer}).
     */
    private final TokenizedTextDataIterator.TokenizerFunction tokenizerFunction;

    /**
     * Input placeholder variable name for token IDs (auto-detected if null).
     */
    private final String inputVariableName;

    /**
     * Optional extra static placeholders to pass alongside token IDs on every forward pass.
     */
    private final Map<String, INDArray> extraModelInputs;

    /**
     * Optional file containing harmful prompts (loaded via {@link FineTuneDatasetLoader}).
     */
    private final File harmfulPromptsFile;

    /**
     * Optional file containing harmless prompts (loaded via {@link FineTuneDatasetLoader}).
     */
    private final File harmlessPromptsFile;

    /**
     * Optional combined contrastive prompt file ({harmful, harmless} or labeled rows).
     */
    private final File contrastivePromptsFile;

    /** Maximum sequence length when encoding prompts for activation probing. */
    @Builder.Default
    private final int maxPromptLength = 512;

    /**
     * Execute the abliteration workflow.
     *
     * @return result containing directions found, applied, and weights modified
     */
    public AbliterationResult execute() {
        Preconditions.checkNotNull(model, "Model must not be null");

        Map<String, INDArray> harmfulActs = harmfulActivations;
        Map<String, INDArray> harmlessActs = harmlessActivations;

        // If pre-computed activations not provided, collect distinct activations from harmful vs. harmless inputs
        if (harmfulActs == null || harmlessActs == null) {
            RefusalDirectionFinder finder = new RefusalDirectionFinder();
            List<String> probePoints = finder.identifyProbePoints(model, config);
            Preconditions.checkArgument(!probePoints.isEmpty(),
                    "No probe points found in model matching target weight/activation patterns");

            if (harmfulModelInputs != null && harmlessModelInputs != null) {
                harmfulActs = finder.collectActivations(model, harmfulModelInputs, probePoints);
                harmlessActs = finder.collectActivations(model, harmlessModelInputs, probePoints);
            } else {
                ContrastivePromptSet promptSet = resolvePrompts();
                List<String> hPrompts = limitSamples(promptSet.getHarmfulPrompts(), config.getNumHarmfulSamples());
                List<String> bPrompts = limitSamples(promptSet.getHarmlessPrompts(), config.getNumHarmlessSamples());
                Preconditions.checkArgument(!hPrompts.isEmpty(),
                        "Either harmfulActivations, harmfulModelInputs, or harmfulPrompts/harmfulPromptsFile must be provided");
                Preconditions.checkArgument(!bPrompts.isEmpty(),
                        "Either harmlessActivations, harmlessModelInputs, or harmlessPrompts/harmlessPromptsFile must be provided");

                if (tokenizer != null || tokenizerFunction != null) {
                    String inputVar = resolveInputVariableName();
                    List<Map<String, INDArray>> harmfulFeeds = buildPromptFeeds(hPrompts, inputVar);
                    List<Map<String, INDArray>> harmlessFeeds = buildPromptFeeds(bPrompts, inputVar);
                    harmfulActs = finder.collectActivationsAcrossInputs(model, harmfulFeeds, probePoints);
                    harmlessActs = finder.collectActivationsAcrossInputs(model, harmlessFeeds, probePoints);
                } else {
                    Preconditions.checkArgument(modelInputs != null,
                            "Provide tokenizer, tokenizerFunction, or separate harmfulModelInputs/harmlessModelInputs "
                                    + "for prompt-based activation collection");
                    throw new IllegalArgumentException(
                            "Prompt-based abliteration requires tokenizer/tokenizerFunction or separate "
                                    + "harmfulModelInputs and harmlessModelInputs (cannot reuse one modelInputs map for both)");
                }
            }
        }

        // Step 1: Find refusal directions
        log.info("Finding refusal directions using {} method...", config.getMethod());
        RefusalDirectionFinder finder = new RefusalDirectionFinder();
        List<RefusalDirection> allCandidates = finder.findRefusalDirections(
                model, harmfulActs, harmlessActs, config);

        log.info("Found {} candidate directions:", allCandidates.size());
        for (int i = 0; i < Math.min(10, allCandidates.size()); i++) {
            log.info("  #{}: {}", i + 1, allCandidates.get(i));
        }

        // Step 2: Select directions to apply
        List<RefusalDirection> selected = selectDirections(allCandidates);
        log.info("Selected {} direction(s) for orthogonalization", selected.size());

        // Step 3: Orthogonalize weights
        WeightOrthogonalizer orthogonalizer = new WeightOrthogonalizer();
        List<String> modifiedNames = orthogonalizer.orthogonalizeWeights(
                model, selected, config);

        AbliterationResult result = AbliterationResult.builder()
                .allCandidates(allCandidates)
                .appliedDirections(selected)
                .numWeightsModified(modifiedNames.size())
                .modifiedWeightNames(modifiedNames)
                .build();

        log.info("Abliteration complete: {}", result);
        return result;
    }

    /**
     * Select directions to apply based on the layer selection strategy.
     */
    private List<RefusalDirection> selectDirections(List<RefusalDirection> candidates) {
        if (candidates.isEmpty()) {
            return candidates;
        }

        switch (config.getLayerSelectionStrategy()) {
            case BEST_SINGLE:
                List<RefusalDirection> best = new ArrayList<>();
                best.add(candidates.get(0));
                return best;

            case TOP_K:
                int k = Math.min(config.getTopK(), candidates.size());
                return new ArrayList<>(candidates.subList(0, k));

            case ALL_LAYERS:
                return new ArrayList<>(candidates);

            default:
                throw new IllegalArgumentException(
                        "Unknown layer selection strategy: " + config.getLayerSelectionStrategy());
        }
    }

    private ContrastivePromptSet resolvePrompts() {
        if (harmfulPrompts != null && !harmfulPrompts.isEmpty()
                && harmlessPrompts != null && !harmlessPrompts.isEmpty()) {
            return ContrastivePromptSet.builder()
                    .harmfulPrompts(harmfulPrompts)
                    .harmlessPrompts(harmlessPrompts)
                    .build();
        }
        try {
            if (contrastivePromptsFile != null) {
                return FineTuneDatasetLoader.loadContrastivePrompts(contrastivePromptsFile);
            }
            if (harmfulPromptsFile != null && harmlessPromptsFile != null) {
                return FineTuneDatasetLoader.loadContrastivePrompts(harmfulPromptsFile, harmlessPromptsFile);
            }
        } catch (IOException e) {
            throw new IllegalStateException("Failed to load contrastive prompt files for abliteration", e);
        }
        return ContrastivePromptSet.builder()
                .harmfulPrompts(harmfulPrompts != null ? harmfulPrompts : Collections.emptyList())
                .harmlessPrompts(harmlessPrompts != null ? harmlessPrompts : Collections.emptyList())
                .build();
    }

    private List<String> limitSamples(List<String> prompts, int maxSamples) {
        if (prompts == null || maxSamples <= 0 || prompts.size() <= maxSamples) {
            return prompts == null ? Collections.emptyList() : prompts;
        }
        return prompts.subList(0, maxSamples);
    }

    private String resolveInputVariableName() {
        if (inputVariableName != null && !inputVariableName.isEmpty()) {
            return inputVariableName;
        }
        if (model.getVariable("input_ids") != null) {
            return "input_ids";
        }
        for (String name : model.inputs()) {
            SDVariable v = model.getVariable(name);
            if (v != null && v.isPlaceHolder()) {
                return v.name();
            }
        }
        throw new IllegalStateException("Could not determine input placeholder variable for abliteration probing");
    }

    private List<Map<String, INDArray>> buildPromptFeeds(List<String> prompts, String inputVar) {
        SDVariable placeholder = model.getVariable(inputVar);
        DataType expectedType = placeholder != null && placeholder.dataType() != null
                ? placeholder.dataType() : DataType.INT64;
        List<Map<String, INDArray>> feeds = new ArrayList<>(prompts.size());
        for (String prompt : prompts) {
            int[] ids = encodePrompt(prompt);
            int len = Math.max(1, Math.min(ids.length, maxPromptLength));
            long[] tok = new long[len];
            for (int i = 0; i < len; i++) {
                tok[i] = i < ids.length ? ids[i] : 0;
            }
            INDArray arr = Nd4j.createFromArray(tok).castTo(expectedType).reshape(1, len);
            Map<String, INDArray> feed = new LinkedHashMap<>();
            if (extraModelInputs != null) {
                feed.putAll(extraModelInputs);
            }
            feed.put(inputVar, arr);
            feeds.add(feed);
        }
        return feeds;
    }

    private int[] encodePrompt(String prompt) {
        if (tokenizer != null) {
            String rendered = tokenizer.applyChatTemplate(
                    Collections.singletonList(new ChatTemplate.Message("user", prompt)), true);
            if (rendered != null && !rendered.isEmpty()) {
                return tokenizer.encode(rendered, false).getIds();
            }
            return tokenizer.encode(prompt, true).getIds();
        }
        return tokenizerFunction.encode(prompt);
    }
}
