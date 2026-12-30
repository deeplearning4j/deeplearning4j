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

package org.eclipse.deeplearning4j.llm.generation;

import lombok.Builder;
import lombok.Getter;
import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.llm.generation.speculative.DraftModelSpeculator;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.functions.DifferentialFunction;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.HashSet;

/**
 * Configuration for decoder model input/output variable names.
 *
 * <p>Eliminates hardcoded variable name assumptions throughout the decode pipeline.
 * All components (GenerationPipeline, DraftModelSpeculator, FrozenDecodeStep)
 * use this config instead of comparing against string literals like
 * "inputs_embeds", "attention_mask", etc.</p>
 *
 * <p>Provides a {@link #discover(SameDiff)} factory that auto-discovers names from
 * the SameDiff graph, and a builder for explicit configuration.</p>
 *
 * @see DraftModelSpeculator
 * @see FrozenDecodeStep
 * @see GenerationPipeline
 */
@Slf4j
@Getter
@Builder
public class ModelIOConfig {

    /**
     * Placeholder of the in-place recurrent state commit flag (INT32 scalar) that GGUF /
     * ModelOpt Qwen graphs give their gated-delta-rule layers; the same name as
     * {@code org.nd4j.ggml.architecture.ModelArchitecture#RECURRENT_STATE_COMMIT_NAME}
     * (samediff-llm does not depend on nd4j-ggml at compile scope).
     */
    public static final String RECURRENT_STATE_COMMIT_NAME = "recurrent_state_commit";

    /**
     * Adds the in-place recurrent commit flag input, 0 (commit through the state outputs),
     * to an input map for a graph that declares it and does not already have it. Callers
     * that execute such a graph directly (outside GenerationPipeline) use this so the
     * flag, a required placeholder, is always fed.
     */
    public static Map<String, INDArray> withRecurrentCommitFlag(SameDiff sd, Map<String, INDArray> inputs) {
        if (sd.hasVariable(RECURRENT_STATE_COMMIT_NAME) && !inputs.containsKey(RECURRENT_STATE_COMMIT_NAME)) {
            inputs.put(RECURRENT_STATE_COMMIT_NAME, Nd4j.scalar(DataType.INT, 0));
        }
        return inputs;
    }

    /** Mask fill value — use -65504 (torch.finfo(torch.float16).min) to avoid
     *  float16 overflow in SDPA kernels. The old value (-3.4e38, float32 min) overflowed
     *  to -inf in float16 and caused numerical instability with large padded sequences. */
    public static final float MASK_FILL = -65504.0f;

    /**
     * Holds lists of present key and value output names from a decoder model.
     */
    public static class KVCacheNames {
        public final List<String> keyNames;
        public final List<String> valueNames;

        public KVCacheNames(List<String> keyNames, List<String> valueNames) {
            this.keyNames = keyNames;
            this.valueNames = valueNames;
        }
    }

    /**
     * A recurrent state input→output pair discovered from the graph.
     * The input is a placeholder that feeds into an op; the output is the
     * corresponding state output produced by that op.
     */
    public static class RecurrentStatePair {
        public final String inputName;
        public final String outputName;
        /** The opName() of the consuming op, e.g. "gated_delta_rule", "causal_conv1d" */
        public final String opType;

        public RecurrentStatePair(String inputName, String outputName, String opType) {
            this.inputName = inputName;
            this.outputName = outputName;
            this.opType = opType;
        }

        /** True if this is a GDN (gated delta rule) state, including the prefix-capture companion. */
        public boolean isGdn() { return "gated_delta_rule".equals(opType) || "gated_delta_rule_with_prefix".equals(opType); }

        /** True if this is a conv (causal conv1d) state, including the prefix-capture companion. */
        public boolean isConv() { return "causal_conv1d".equals(opType) || "causal_conv1d_with_prefix".equals(opType); }

        /** True if this is a QSA sparse-attention compressed-key cache ({@code past_qsa_k_cache.*}). */
        public boolean isQsaKeyCache() {
            return inputName != null && inputName.startsWith("past_qsa_k_cache.");
        }

        /** True if the consuming op also emits accepted-prefix checkpoints (3-output companion). */
        public boolean hasPrefixCapture() {
            return "gated_delta_rule_with_prefix".equals(opType)
                || "causal_conv1d_with_prefix".equals(opType);
        }

        /** The name of the companion prefix output for this state, or null if not capturing. */
        public String prefixOutputName() {
            if (!hasPrefixCapture()) return null;
            if (isGdn()) {
                return outputName.startsWith("gdn_state_out_")
                    ? "gdn_state_prefix_" + outputName.substring("gdn_state_out_".length())
                    : null;
            }
            if (outputName.startsWith("ple_conv_state_out_")) {
                return "ple_conv_state_prefix_" + outputName.substring("ple_conv_state_out_".length());
            }
            return outputName.startsWith("conv_state_out_")
                ? "conv_state_prefix_" + outputName.substring("conv_state_out_".length())
                : null;
        }

        @Override
        public String toString() {
            return inputName + " →[" + opType + "]→ " + outputName;
        }
    }

    /**
     * Discover recurrent state input→output pairs by walking the graph.
     *
     * <p>For each PLACEHOLDER input that represents recurrent state, find which
     * ops consume it and check if any of those ops produce a state variable that
     * is registered as a graph output. If so, that's a recurrent state pair
     * (e.g., past_gdn_state.0 → gdn_state_out_0).</p>
     *
     * <p>Recurrent import ops can also consume scalar control placeholders such as
     * actual_sequence_length. Those placeholders are not feedback buffers and must
     * not be allocated or copied as recurrent state.</p>
     */
    public static List<RecurrentStatePair> findRecurrentStatePairs(SameDiff sd, ModelIOConfig ioConfig) {
        List<RecurrentStatePair> pairs = new ArrayList<>();
        Set<String> graphOutputs = new HashSet<>(sd.outputs());
        Set<String> knownInputs = new HashSet<>();

        // Collect all "known" (non-state) input names so we can skip them
        if (ioConfig.getInputIdsName() != null) knownInputs.add(ioConfig.getInputIdsName());
        if (ioConfig.getInputEmbeddingsName() != null) knownInputs.add(ioConfig.getInputEmbeddingsName());
        if (ioConfig.getAttentionMaskName() != null) knownInputs.add(ioConfig.getAttentionMaskName());
        if (ioConfig.getCausalMaskName() != null) knownInputs.add(ioConfig.getCausalMaskName());
        if (ioConfig.getPositionIdsName() != null) knownInputs.add(ioConfig.getPositionIdsName());
        if (ioConfig.getPositionOffsetName() != null) knownInputs.add(ioConfig.getPositionOffsetName());
        if (ioConfig.getCachePositionName() != null) knownInputs.add(ioConfig.getCachePositionName());
        if (ioConfig.getActualSequenceLengthName() != null) {
            knownInputs.add(ioConfig.getActualSequenceLengthName());
        }
        // The in-place commit flag is a control input shared by every GDN layer, not a
        // recurrent state (its name contains "state").
        knownInputs.add(RECURRENT_STATE_COMMIT_NAME);
        // Qwen4 Per-Layer Embedding n-gram hash indices are per-step token-derived inputs, not recurrent state.
        knownInputs.add("ple_ngram_ids");

        for (String inputName : sd.inputs()) {
            if (knownInputs.contains(inputName)) continue;
            if (ioConfig.isKvCacheInput(inputName)) continue;
            if (!isRecurrentStateName(inputName)) continue;

            SDVariable inputVar = sd.getVariable(inputName);
            if (inputVar == null || inputVar.getVariableType() != VariableType.PLACEHOLDER) continue;

            // Walk ops consuming this input, find which ones produce a graph output
            Variable varMeta = sd.getVariables().get(inputName);
            if (varMeta == null || varMeta.getInputsForOp() == null) continue;

            for (String opName : varMeta.getInputsForOp()) {
                DifferentialFunction op;
                try {
                    op = sd.getOpById(opName);
                } catch (Exception e) {
                    continue;
                }
                String[] opOutputs = sd.getOutputsForOp(op);
                if (opOutputs == null) continue;

                for (String outVar : opOutputs) {
                    if (!graphOutputs.contains(outVar) || !isRecurrentStateName(outVar)) continue;
                    // Accepted-prefix capture outputs are graph outputs too, and their names
                    // contain "state" (gdn_state_prefix_N / conv_state_prefix_N), but they
                    // are per-timestep CHECKPOINTS of the same op - not the co-produced
                    // state handoff that replaces the input next step. Pairing them would
                    // emit two pairs per layer, registering a [W,B,...] checkpoint tensor
                    // as if it were a state input/output of state rank.
                    if (isPrefixCaptureOutput(op, outVar)) continue;
                    pairs.add(new RecurrentStatePair(inputName, outVar, op.opName()));
                }
            }
        }

        return pairs;
    }

    /**
     * Discover QSA sparse-attention compressed-key cache pairs ({@code past_qsa_k_cache.<L>}
     * {@code ->} {@code qsa_k_cache_out_<L>}), kept separate from {@link #findRecurrentStatePairs}
     * because their sequence dimension scales with {@code maxKvLen} rather than fixed recurrent weights.
     */
    public static List<RecurrentStatePair> findQsaKeyCachePairs(SameDiff sd) {
        List<RecurrentStatePair> pairs = new ArrayList<>();
        if (sd == null) return pairs;
        Set<String> graphOutputs = new HashSet<>(sd.outputs());
        for (String inputName : sd.inputs()) {
            if (inputName == null || !inputName.startsWith("past_qsa_k_cache.")) continue;
            String suffix = inputName.substring("past_qsa_k_cache.".length());
            String outName = "qsa_k_cache_out_" + suffix;
            if (graphOutputs.contains(outName)) {
                pairs.add(new RecurrentStatePair(inputName, outName, "where"));
            }
        }
        return pairs;
    }

    private static boolean isRecurrentStateName(String name) {
        return name != null && name.contains("state");
    }

    /**
     * True when {@code outVar} is the accepted-prefix checkpoint of a companion
     * capture op. Both signals are required: the consuming op must be a
     * {@code *_with_prefix} companion AND the output must be the checkpoint tensor,
     * so a state handoff that happens to be named "prefix" elsewhere is unaffected.
     */
    private static boolean isPrefixCaptureOutput(DifferentialFunction op, String outVar) {
        if (op == null || outVar == null) return false;
        String opType = op.opName();
        return opType != null && opType.endsWith("_with_prefix")
                && outVar.contains("prefix");
    }

    /**
     * Find the logits output variable name from a decoder model.
     */
    public static String findLogitsOutputName(SameDiff decoder) {
        for (String outputName : decoder.outputs()) {
            if (outputName.contains("logit") || outputName.equals("logits")) {
                return outputName;
            }
        }
        if (!decoder.outputs().isEmpty()) {
            return decoder.outputs().get(0);
        }
        // Fallback: outputs list is empty, search graph variables directly
        if (decoder.getVariable("logits") != null) {
            return "logits";
        }
        if (decoder.getVariable("lm_logits") != null) {
            return "lm_logits";
        }
        return null;
    }

    /**
     * Find the KV cache output names (present key/value) from a decoder model.
     */
    public static KVCacheNames findKVCacheOutputNames(SameDiff decoder) {
        List<String> presentKeyNames = new ArrayList<>();
        List<String> presentValueNames = new ArrayList<>();

        for (String outputName : decoder.outputs()) {
            if (outputName.contains("present") && outputName.contains("key")) {
                presentKeyNames.add(outputName);
            } else if (outputName.contains("present") && outputName.contains("value")) {
                presentValueNames.add(outputName);
            }
        }

        Collections.sort(presentKeyNames);
        Collections.sort(presentValueNames);

        return new KVCacheNames(presentKeyNames, presentValueNames);
    }

    /**
     * Find KV cache INPUT names from a decoder model.
     *
     * <p>GGUF models with in-graph KV cache have inputs like:
     * {@code past_key_values.0.key}, {@code past_key_values.0.value}, etc.
     * These are static buffers that the attention op writes to in-place.</p>
     *
     * @param decoder the SameDiff decoder model
     * @return KVCacheNames with input key/value names, or null if none found
     */
    public static KVCacheNames findKVCacheInputNames(SameDiff decoder) {
        List<String> keyInputNames = new ArrayList<>();
        List<String> valueInputNames = new ArrayList<>();

        for (String inputName : decoder.inputs()) {
            // Only the canonical target-decoder namespace belongs in this list. Branch-local
            // caches such as mtp_past_key_values.* are managed by their own executor/state.
            if (!inputName.startsWith("past_key_values.")) continue;
            // Match suffix: ".key" or ".value" — not substring, since "past_key_values" itself contains "key"
            if (inputName.endsWith(".key")) {
                keyInputNames.add(inputName);
            } else if (inputName.endsWith(".value")) {
                valueInputNames.add(inputName);
            }
        }

        Collections.sort(keyInputNames);
        Collections.sort(valueInputNames);

        if (keyInputNames.isEmpty() && valueInputNames.isEmpty()) {
            return null;
        }
        return new KVCacheNames(keyInputNames, valueInputNames);
    }

    /**
     * Check whether a decoder uses in-graph KV cache (GGUF pattern).
     *
     * <p>In-graph KV cache means the model has KV cache INPUTS (past_key_values.*.key/value)
     * but NO present KV outputs. The attention op updates the cache buffers in-place
     * during execution. This differs from ONNX models which have present_* outputs
     * that must be scattered back externally.</p>
     *
     * @param decoder the SameDiff decoder model
     * @return true if the model uses in-graph KV cache
     */
    public static boolean isInGraphKvCache(SameDiff decoder) {
        KVCacheNames inputKv = findKVCacheInputNames(decoder);
        if (inputKv == null || inputKv.keyNames.isEmpty()) {
            return false;
        }
        // In-graph KV cache: has KV cache inputs but no present outputs
        KVCacheNames outputKv = findKVCacheOutputNames(decoder);
        return outputKv.keyNames.isEmpty();
    }

    /**
     * Check for the ONNX MHA fixed-cache contract: canonical past-key/value inputs, no present
     * outputs, and every MHA receives the shared cache-position control as its seventh input.
     * This is distinct from the GGUF in-graph contract because ONNX MHA caches are contiguous
     * BHSD buffers rather than the BSHD/k_rope prefill layout used by GGUF decoders.
     */
    public static boolean isOnnxMhaInPlaceKvCache(SameDiff decoder) {
        KVCacheNames inputKv = findKVCacheInputNames(decoder);
        SDVariable cachePosition = decoder.getVariable("cache_position");
        KVCacheNames outputKv = findKVCacheOutputNames(decoder);
        if (inputKv == null || inputKv.keyNames.isEmpty()
                || inputKv.keyNames.size() != inputKv.valueNames.size()
                || cachePosition == null
                || cachePosition.getVariableType() != VariableType.PLACEHOLDER
                || cachePosition.dataType() != DataType.INT64
                || cachePosition.getShape() == null || cachePosition.getShape().length != 1
                || cachePosition.getShape()[0] != 1
                || !outputKv.keyNames.isEmpty() || !outputKv.valueNames.isEmpty()) {
            return false;
        }
        int mhaCount = 0;
        Set<String> mappedKeys = new HashSet<>();
        Set<String> mappedValues = new HashSet<>();
        for (SameDiffOp op : decoder.getOps().values()) {
            if (op.getOp() == null || !"onnx_multi_head_attention".equals(op.getOp().opName())) {
                continue;
            }
            mhaCount++;
            List<String> inputs = op.getInputsToOp();
            if (inputs == null || inputs.size() < 7 || !"cache_position".equals(inputs.get(6))
                    || !inputKv.keyNames.contains(inputs.get(4))
                    || !inputKv.valueNames.contains(inputs.get(5))
                    || !mappedKeys.add(inputs.get(4))
                    || !mappedValues.add(inputs.get(5))) {
                return false;
            }
        }
        return mhaCount > 0 && mhaCount == inputKv.keyNames.size()
                && mappedKeys.size() == inputKv.keyNames.size()
                && mappedValues.size() == inputKv.valueNames.size();
    }

    /**
     * Check whether a decoder has any form of KV cache support.
     *
     * <p>Returns true for either:</p>
     * <ul>
     *   <li>ONNX models with present_* outputs (external KV scatter)</li>
     *   <li>GGUF models with past_key_values.* inputs (in-graph KV cache)</li>
     * </ul>
     */
    public static boolean hasKvCache(SameDiff decoder) {
        KVCacheNames outputKv = findKVCacheOutputNames(decoder);
        if (outputKv != null && !outputKv.keyNames.isEmpty()) {
            return true;
        }
        return isInGraphKvCache(decoder);
    }

    /**
     * Build a causal attention mask for the decoder (FLOAT dtype).
     *
     * For prefill (currentSeqLen &gt; 1): upper-triangular mask filled with MASK_FILL
     *   mask[q][k] = 0 if k &lt;= (pastSeqLen + q), else MASK_FILL
     *
     * For decode (currentSeqLen == 1): all zeros (single token attends to all past)
     *
     * @param currentSeqLen number of query tokens in this step
     * @param totalSeqLen total KV length (past + current)
     * @return INDArray of shape [1, 1, currentSeqLen, totalSeqLen] with FLOAT dtype
     */
    public static INDArray buildCausalMask(long currentSeqLen, long totalSeqLen) {
        return buildCausalMask(1, currentSeqLen, totalSeqLen);
    }

    /**
     * Build a batched causal attention mask for the decoder (FLOAT dtype).
     *
     * @param batchSize number of sequences in the batch
     * @param currentSeqLen number of query tokens in this step
     * @param totalSeqLen total KV length (past + current)
     * @return INDArray of shape [batchSize, 1, currentSeqLen, totalSeqLen] with FLOAT dtype
     */
    public static INDArray buildCausalMask(long batchSize, long currentSeqLen, long totalSeqLen) {
        if (currentSeqLen == 1) {
            return Nd4j.zeros(DataType.FLOAT, batchSize, 1, 1, totalSeqLen);
        }

        long pastSeqLen = totalSeqLen - currentSeqLen;
        int Q = (int) currentSeqLen;
        int K = (int) totalSeqLen;
        float[] data = new float[Q * K];

        for (int q = 0; q < Q; q++) {
            int lastVisibleK = (int) pastSeqLen + q;
            int rowOffset = q * K;
            for (int k = lastVisibleK + 1; k < K; k++) {
                data[rowOffset + k] = MASK_FILL;
            }
        }

        INDArray singleMask = Nd4j.create(data, new long[]{1, 1, currentSeqLen, totalSeqLen}, 'c');

        if (batchSize == 1) {
            return singleMask;
        }

        INDArray mask = Nd4j.tile(singleMask, (int) batchSize, 1, 1, 1);
        singleMask.close();
        return mask;
    }

    /**
     * Create an empty KV cache tensor for the first decoder step.
     * Shape is [batchSize, numHeads, 0, headDim].
     *
     * Infers numHeads and headDim from the decoder graph's variable shapes.
     *
     * @param decoder the SameDiff decoder model
     * @param inputName the past_key_values input name
     * @param batchSize batch size
     * @param hiddenSize model hidden size (used for fallback inference)
     * @return empty KV cache INDArray
     */
    public static INDArray createEmptyKvCache(SameDiff decoder, String inputName, long batchSize, long hiddenSize) {
        long numHeads = -1;
        long headDim = -1;
        DataType kvType = DataType.FLOAT;

        SDVariable inputVar = decoder.getVariable(inputName);
        if (inputVar != null && inputVar.getShape() != null && inputVar.getShape().length >= 4) {
            long[] shape = inputVar.getShape();
            if (inputVar.dataType() != null) {
                kvType = inputVar.dataType();
            }
            if (shape[1] > 0) {
                numHeads = shape[1];
            }
            if (shape[3] > 0) {
                headDim = shape[3];
            }
        }

        if (numHeads <= 0 || headDim <= 0) {
            ModelIOConfig defaultConfig = ModelIOConfig.builder().build();
            String presentName = defaultConfig.inputToPresentName(inputName);
            SDVariable presentVar = decoder.getVariable(presentName);
            if (presentVar != null && presentVar.getShape() != null && presentVar.getShape().length >= 4) {
                long[] shape = presentVar.getShape();
                if (numHeads <= 0 && shape[1] > 0) {
                    numHeads = shape[1];
                }
                if (headDim <= 0 && shape[3] > 0) {
                    headDim = shape[3];
                }
            }
        }

        if (headDim <= 0 && numHeads > 0 && hiddenSize > 0) {
            headDim = Math.max(1, hiddenSize / numHeads);
        }
        if (numHeads <= 0 && headDim > 0 && hiddenSize > 0) {
            numHeads = Math.max(1, hiddenSize / headDim);
        }
        if (headDim <= 0) {
            headDim = 64;
        }
        if (numHeads <= 0) {
            numHeads = Math.max(1, hiddenSize / headDim);
        }

        return Nd4j.zeros(kvType, batchSize, numHeads, 0, headDim);
    }

    // ========== Input Names ==========

    /** Name of the input embeddings placeholder (e.g., "inputs_embeds"). */
    @Builder.Default
    private final String inputEmbeddingsName = "inputs_embeds";

    /** Name of the input IDs placeholder (e.g., "input_ids"). May be null if model uses embeddings only. */
    @Builder.Default
    private final String inputIdsName = "input_ids";

    /** Name of the attention mask placeholder (e.g., "attention_mask"). May be null if not used. */
    @Builder.Default
    private final String attentionMaskName = "attention_mask";

    /** Name of the causal mask placeholder (e.g., "_causal_mask"). May be null if not used. */
    @Builder.Default
    private final String causalMaskName = "_causal_mask";

    /** Name of the position IDs placeholder (e.g., "position_ids"). May be null if not used. */
    @Builder.Default
    private final String positionIdsName = "position_ids";

    /** Name of the position offset placeholder (e.g., "position_offset"). GGUF in-graph KV cache models only. */
    @Builder.Default
    private final String positionOffsetName = "position_offset";

    /** Name of the cache position placeholder (e.g., "cache_position"). GGUF in-graph KV cache models only. */
    @Builder.Default
    private final String cachePositionName = "cache_position";

    /**
     * Name of the real, unpadded current-sequence-length placeholder.
     * Hybrid recurrent models use this scalar to ignore fixed-buffer padding when
     * updating recurrent state and selecting the final-token logits.
     */
    @Builder.Default
    private final String actualSequenceLengthName = "actual_sequence_length";

    /**
     * Name of the merged-decoder branch selector (optimum "decoder_model_merged"
     * exports, e.g. Whisper): a BOOL scalar choosing the no-past prefill branch
     * (false) vs the with-past decode branch (true) of the exported If.
     */
    @Builder.Default
    private final String useCacheBranchName = "use_cache_branch";

    /**
     * Prefix for KV cache input variables (e.g., "past_key_values.").
     * Used to identify which inputs are KV cache entries vs. regular inputs.
     */
    @Builder.Default
    private final String kvCachePrefix = "past_key_values.";

    /**
     * String replacement pair for mapping present KV output names to past KV input names.
     * Element 0 is the source substring (in the output name), element 1 is the replacement.
     * Default: {"present", "past_key_values"} — e.g., "present.0.key" maps to "past_key_values.0.key".
     */
    @Builder.Default
    private final String[] kvPresentToInputReplace = new String[]{"present", "past_key_values"};

    // ========== Output Names ==========

    /** Name of the logits output variable (e.g., "lm_logits"). */
    @Builder.Default
    private final String logitsOutputName = "lm_logits";

    /**
     * KV cache output names (present key/value pairs).
     * Discovered via {@link #findKVCacheOutputNames(SameDiff)}.
     */
    private final KVCacheNames kvCacheNames;

    // ========== Encoder-Decoder ==========

    /** Name of the encoder hidden states input (for encoder-decoder models like Whisper). */
    @Builder.Default
    private final String encoderHiddenStatesName = "encoder_hidden_states";

    /** Name of the encoder attention mask input (for encoder-decoder models). May be null. */
    @Builder.Default
    private final String encoderAttentionMaskName = "encoder_attention_mask";

    /** Whether this model is an encoder-decoder architecture (e.g., Whisper, T5). */
    @Builder.Default
    private final boolean encoderDecoder = false;

    // ========== Special Nodes ==========

    /**
     * Name of the attn_mask_reformat output node that can be overridden with a placeholder
     * to bypass the subgraph (e.g., for multi-token decode with FrozenDecodeStep).
     * May be null if the model doesn't have this subgraph.
     */
    @Builder.Default
    private final String attnMaskReformatOutput = "/model/attn_mask_reformat/Tile/output_0";

    // ========== Query Methods ==========

    /**
     * Check whether a given input name is the input embeddings variable.
     */
    public boolean isInputEmbeddings(String name) {
        return inputEmbeddingsName != null && inputEmbeddingsName.equals(name);
    }

    /**
     * Check whether a given input name is the input IDs variable.
     */
    public boolean isInputIds(String name) {
        return inputIdsName != null && inputIdsName.equals(name);
    }

    /**
     * Check whether a given input name is the attention mask variable.
     */
    public boolean isAttentionMask(String name) {
        return attentionMaskName != null && attentionMaskName.equals(name);
    }

    /**
     * Check whether a given input name is the causal mask variable.
     */
    public boolean isCausalMask(String name) {
        return causalMaskName != null && causalMaskName.equals(name);
    }

    /**
     * Check whether a given input name is the position IDs variable.
     */
    public boolean isPositionIds(String name) {
        return positionIdsName != null && positionIdsName.equals(name);
    }

    /**
     * Check whether a given input name is the position offset variable (GGUF in-graph KV).
     */
    public boolean isPositionOffset(String name) {
        return positionOffsetName != null && positionOffsetName.equals(name);
    }

    /**
     * Check whether a given input name is the cache position variable (GGUF in-graph KV).
     */
    public boolean isCachePosition(String name) {
        return cachePositionName != null && cachePositionName.equals(name);
    }

    /**
     * Check whether a given input name is the real, unpadded current sequence length.
     */
    public boolean isActualSequenceLength(String name) {
        return actualSequenceLengthName != null && actualSequenceLengthName.equals(name);
    }

    /**
     * Check whether a given input name is the merged-decoder branch selector
     * (optimum decoder_model_merged exports).
     */
    public boolean isUseCacheBranch(String name) {
        return useCacheBranchName != null && useCacheBranchName.equals(name);
    }

    /**
     * Check whether a given input name is a KV cache input.
     */
    public boolean isKvCacheInput(String name) {
        return kvCachePrefix != null && name.startsWith(kvCachePrefix);
    }

    /**
     * Check whether a given input name is a non-KV-cache input that should be cleaned up per step
     * (i.e., not embeddings, input_ids, or KV cache entries).
     */
    public boolean isPerStepDisposableInput(String name) {
        return !isInputEmbeddings(name) && !isInputIds(name) && !isKvCacheInput(name)
                && !isEncoderHiddenStates(name) && !isEncoderAttentionMask(name);
    }

    /**
     * Check whether a given input name is the encoder hidden states variable.
     */
    public boolean isEncoderHiddenStates(String name) {
        return encoderHiddenStatesName != null && encoderHiddenStatesName.equals(name);
    }

    /**
     * Check whether a given input name is the encoder attention mask variable.
     */
    public boolean isEncoderAttentionMask(String name) {
        return encoderAttentionMaskName != null && encoderAttentionMaskName.equals(name);
    }

    /**
     * Check whether a given input name is an encoder-related input.
     */
    public boolean isEncoderInput(String name) {
        return isEncoderHiddenStates(name) || isEncoderAttentionMask(name);
    }

    /**
     * Map a present KV output name to the corresponding past KV input name.
     * E.g., "present.0.key" to "past_key_values.0.key".
     */
    public String presentToInputName(String presentName) {
        if (kvPresentToInputReplace != null && kvPresentToInputReplace.length == 2) {
            return presentName.replace(kvPresentToInputReplace[0], kvPresentToInputReplace[1]);
        }
        return presentName;
    }

    /**
     * Map a past KV input name to the corresponding present KV output name.
     * E.g., "past_key_values.0.key" to "present.0.key".
     * This is the reverse of {@link #presentToInputName(String)}.
     */
    public String inputToPresentName(String inputName) {
        if (kvPresentToInputReplace != null && kvPresentToInputReplace.length == 2) {
            return inputName.replace(kvPresentToInputReplace[1], kvPresentToInputReplace[0]);
        }
        return inputName;
    }

    /**
     * Check whether the model uses input_ids (vs. only inputs_embeds).
     * Determined by whether input_ids is in the decoder's input list.
     */
    public boolean hasInputIds(List<String> decoderInputNames) {
        return inputIdsName != null && decoderInputNames.contains(inputIdsName);
    }

    // ========== Auto-Discovery ==========

    /**
     * Auto-discover a ModelIOConfig from a SameDiff model graph.
     *
     * <p>Inspects the model's input and output variable names to find:</p>
     * <ul>
     *   <li>Input embeddings: first input containing "embed"</li>
     *   <li>Input IDs: first input containing "input_id"</li>
     *   <li>Attention mask: first input containing "attention_mask"</li>
     *   <li>Causal mask: first input containing "causal_mask"</li>
     *   <li>Position IDs: first input containing "position_id"</li>
     *   <li>KV cache prefix: detected from first input starting with common KV prefixes</li>
     *   <li>Logits output: via {@link #findLogitsOutputName(SameDiff)}</li>
     *   <li>KV cache outputs: via {@link #findKVCacheOutputNames(SameDiff)}</li>
     * </ul>
     *
     * @param model the SameDiff model to inspect
     * @return a ModelIOConfig with discovered names (with sensible defaults for any not found)
     */
    public static ModelIOConfig discover(SameDiff model) {
        List<String> inputs = model.inputs();

        String embedName = null;
        String idsName = null;
        String maskName = null;
        String causalName = null;
        String posName = null;
        String posOffsetName = null;
        String cachePosName = null;
        String actualSeqLenName = null;
        String kvPrefix = null;
        String attnReformat = null;
        String encoderHiddenName = null;
        String encoderMaskName = null;

        for (String input : inputs) {
            // ModelIOConfig describes the target decoder. Auxiliary predictor branches own their
            // inputs independently; allowing an mtp_* or dflash_* placeholder to win this first-match
            // scan can silently route target prefill/decode controls to the predictor namespace.
            if (input.startsWith("mtp_") || input.startsWith("dflash_")) {
                continue;
            }

            // Encoder inputs must be checked first (they also contain "attention_mask" etc.)
            if (encoderHiddenName == null && (input.contains("encoder_hidden") || input.contains("encoder_output"))) {
                encoderHiddenName = input;
            } else if (encoderMaskName == null && input.contains("encoder") && input.contains("attention_mask")) {
                encoderMaskName = input;
            } else if (embedName == null && input.contains("embed")) {
                embedName = input;
            } else if (idsName == null && input.contains("input_id")) {
                idsName = input;
            } else if (maskName == null && input.contains("attention_mask")) {
                maskName = input;
            } else if (causalName == null && input.contains("causal_mask")) {
                causalName = input;
            } else if (posName == null && input.contains("position_id")) {
                posName = input;
            } else if (posOffsetName == null && input.contains("position_offset")) {
                posOffsetName = input;
            } else if (cachePosName == null && (input.contains("cache_position") || input.contains("seqlens_k"))) {
                cachePosName = input;
            } else if (actualSeqLenName == null) {
                String normalizedInput = input.toLowerCase(java.util.Locale.ROOT);
                if (normalizedInput.contains("actual_sequence_length")
                        || normalizedInput.contains("actual_seq_len")
                        || normalizedInput.equals("sequence_length")
                        || normalizedInput.equals("seq_len")) {
                    actualSeqLenName = input;
                }
            }

            // Detect KV cache prefix
            if (kvPrefix == null) {
                if (input.startsWith("past_key_values.")) {
                    kvPrefix = "past_key_values.";
                } else if (input.startsWith("past_key_value.")) {
                    kvPrefix = "past_key_value.";
                } else if (input.startsWith("pkv.")) {
                    kvPrefix = "pkv.";
                }
            }
        }

        // If input_ids exists as a variable but wasn't found in inputs(),
        // record it so callers can associate correct values before each execution.
        // No graph topology change (no addPlaceholderOverride) — just track the name.
        if (idsName == null && model.hasVariable("input_ids")) {
            idsName = "input_ids";
            log.info("ModelIOConfig.discover(): found 'input_ids' as internal variable (not placeholder). "
                    + "Will associate correct values via associateArrayWithVariable before each step.");
        }

        // Detect attn_mask_reformat output node
        String defaultAttnReformat = "/model/attn_mask_reformat/Tile/output_0";
        if (model.hasVariable(defaultAttnReformat)) {
            attnReformat = defaultAttnReformat;
        } else {
            attnReformat = findAttnMaskReformatOutput(model);
        }

        // Determine present-to-past replacement
        String[] replacement = new String[]{"present", "past_key_values"};
        if (kvPrefix != null && !kvPrefix.equals("past_key_values.")) {
            // For non-standard KV prefixes, try to infer the replacement
            String kvBase = kvPrefix.substring(0, kvPrefix.length() - 1); // Remove trailing dot
            replacement = new String[]{"present", kvBase};
        }

        // Discover outputs
        String logitsName = findLogitsOutputName(model);
        KVCacheNames kvNames = findKVCacheOutputNames(model);

        boolean isEncoderDecoder = encoderHiddenName != null;

        boolean inGraphKv = isInGraphKvCache(model);

        ModelIOConfig config = ModelIOConfig.builder()
                .inputEmbeddingsName(embedName != null ? embedName : "inputs_embeds")
                .inputIdsName(idsName)
                .attentionMaskName(maskName)
                .causalMaskName(causalName)
                .positionIdsName(posName)
                .positionOffsetName(posOffsetName)
                .cachePositionName(cachePosName)
                .actualSequenceLengthName(actualSeqLenName)
                .kvCachePrefix(kvPrefix != null ? kvPrefix : "past_key_values.")
                .kvPresentToInputReplace(replacement)
                .logitsOutputName(logitsName != null ? logitsName : "lm_logits")
                .kvCacheNames(kvNames)
                .encoderHiddenStatesName(encoderHiddenName != null ? encoderHiddenName : "encoder_hidden_states")
                .encoderAttentionMaskName(encoderMaskName)
                .encoderDecoder(isEncoderDecoder)
                .attnMaskReformatOutput(attnReformat)
                .build();

        log.info("ModelIOConfig.discover(): embeddings={}, inputIds={}, attentionMask={}, causalMask={}, " +
                        "positionIds={}, positionOffset={}, cachePosition={}, actualSequenceLength={}, " +
                        "kvPrefix={}, logits={}, kvLayers={}, inGraphKv={}, attnReformat={}, " +
                        "encoderDecoder={}, encoderHidden={}, encoderMask={}",
                config.inputEmbeddingsName, config.inputIdsName, config.attentionMaskName,
                config.causalMaskName, config.positionIdsName, config.positionOffsetName,
                config.cachePositionName, config.actualSequenceLengthName, config.kvCachePrefix,
                config.logitsOutputName, kvNames != null ? kvNames.keyNames.size() : 0,
                inGraphKv, config.attnMaskReformatOutput,
                config.encoderDecoder, config.encoderHiddenStatesName, config.encoderAttentionMaskName);

        return config;
    }

    /**
     * The attention bias the attn_mask_reformat subgraph hands to the layers, for models without
     * the canonical Tile output: a floating-point tensor named in the subgraph and read by an op
     * outside it. The subgraph's internal tensors also carry its name and an "output" suffix (a
     * constant-folded ConstantOfShape shape vector, for one); taking one of those for the mask
     * lets prefill override it and the native decode loop write mask values into it.
     *
     * @return the output's name, or null when the model has no such tensor
     */
    private static String findAttnMaskReformatOutput(SameDiff model) {
        List<String> outputs = new ArrayList<>();
        for (SDVariable variable : model.variables()) {
            String name = variable.name();
            if (!name.contains("attn_mask_reformat") || variable.dataType() == null
                    || !variable.dataType().isFPType()) {
                continue;
            }
            Variable meta = model.getVariables().get(name);
            if (meta == null || meta.getInputsForOp() == null) continue;
            for (String opName : meta.getInputsForOp()) {
                if (!opName.contains("attn_mask_reformat")) {
                    outputs.add(name);
                    break;
                }
            }
        }
        if (outputs.isEmpty()) return null;
        Collections.sort(outputs);
        if (outputs.size() > 1) {
            log.warn("ModelIOConfig.discover(): {} attn_mask_reformat outputs {}; using {}",
                    outputs.size(), outputs, outputs.get(0));
        }
        return outputs.get(0);
    }
}
