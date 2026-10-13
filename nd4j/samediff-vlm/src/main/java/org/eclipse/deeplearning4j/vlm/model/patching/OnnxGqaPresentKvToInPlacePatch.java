/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  ******************************************************************************
 */

package org.eclipse.deeplearning4j.vlm.model.patching;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.llm.generation.ModelIOConfig;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Rewrites decoders whose attention was imported from ONNX GroupQueryAttention to the
 * {@code onnx_multi_head_attention} in-place cache contract.
 *
 * <p>GroupQueryAttention imports as causal attention over past ++ current that returns the
 * concatenation as {@code present.N.key/value} graph outputs. That is ORT's result only while no
 * sequence is padded. The generation pipeline decodes with fixed buffers and right-pads the
 * prefill, so in that form every decode step would also attend to the padded positions. The
 * in-place form instead gives every attention op the shared {@code causal_mask} and
 * {@code cache_position} placeholders: the op writes the current K/V into the fixed-capacity past
 * buffer at {@code cache_position}, and the pipeline's mask hides the padding and the unwritten
 * capacity. It is the contract {@link SmolDoclingExternalKvToInPlacePatch} produces.</p>
 *
 * <p>The match is structural and all-or-nothing: every attention op must be causal, read distinct
 * {@code past_key_values.N.key/value} placeholders, carry no attention bias, and return present
 * K/V that only the graph outputs read. Anything else leaves the graph untouched.</p>
 */
@Slf4j
public final class OnnxGqaPresentKvToInPlacePatch implements SameDiffGraphPatch {

    public static final String CACHE_POSITION = "cache_position";
    public static final String CAUSAL_MASK = "causal_mask";
    public static final String SCHEMA_VERSION = "onnx-gqa-inplace-kv-v1";

    private static final String ATTENTION_OP = "onnx_multi_head_attention";

    @Override
    public String name() {
        return "onnx-gqa-present-kv-to-inplace";
    }

    @Override
    public String description() {
        return "Replace imported GroupQueryAttention past/present KV with fixed-capacity caches, causal_mask and cache_position";
    }

    /**
     * Rewrite the graph when it is a decoder imported from ONNX GroupQueryAttention.
     *
     * @return whether the graph was rewritten
     */
    public static boolean applyIfApplicable(SameDiff graph) {
        Discovery discovery = discover(graph);
        if (discovery.rewrites == null) {
            if (discovery.candidates > 0) {
                log.warn("Not rewriting {} attention op(s) that read past_key_values and return present K/V "
                                + "to the in-place KV cache: {}. They keep past ++ current attention, which sees "
                                + "a right-padded prefill under fixed-buffer decoding unless the graph masks it.",
                        discovery.candidates, discovery.mismatch);
            }
            return false;
        }
        rewrite(graph, discovery.rewrites);
        return true;
    }

    @Override
    public boolean appliesTo(SameDiff graph) {
        return discover(graph).rewrites != null;
    }

    @Override
    public boolean apply(SameDiff graph) {
        Discovery discovery = discover(graph);
        require(discovery.rewrites != null,
                "GroupQueryAttention in-place KV rewrite does not apply: " + discovery.mismatch);
        rewrite(graph, discovery.rewrites);
        return true;
    }

    private static void rewrite(SameDiff graph, List<LayerRewrite> rewrites) {
        SDVariable cachePosition = graph.getVariable(CACHE_POSITION);
        if (cachePosition == null) cachePosition = graph.placeHolder(CACHE_POSITION, DataType.INT64, 1);
        SDVariable causalMask = graph.getVariable(CAUSAL_MASK);
        if (causalMask == null) causalMask = graph.placeHolder(CAUSAL_MASK, DataType.FLOAT, 1, 1, -1, -1);

        Set<String> presents = new HashSet<>();
        for (LayerRewrite rewrite : rewrites) {
            DifferentialFunction function = rewrite.op.getOp();
            graph.replaceArgsFor(function,
                    rewrite.query, rewrite.currentKey, rewrite.currentValue, causalMask,
                    rewrite.pastKey, rewrite.pastValue, cachePosition);

            // In place, the op writes the current K/V into the past buffers and returns attention only.
            rewrite.op.setOutputsOfOp(new ArrayList<>(rewrite.op.getOutputsOfOp().subList(0, 1)));
            Map<String, Object> properties = new LinkedHashMap<>(function.propertiesForFunction());
            properties.put("numOutputs", 1);
            function.setPropertiesForFunction(properties);
            // Drop the cached three-variable output array; it is rebuilt from the op's outputs.
            ((DynamicCustomOp) function).setOutputVariables(null);
            presents.add(rewrite.presentKey);
            presents.add(rewrite.presentValue);
        }

        List<String> outputs = new ArrayList<>(graph.outputs());
        outputs.removeAll(presents);
        graph.setOutputs(outputs);
        for (String present : presents) {
            graph.getVariables().remove(present);
        }
        graph.invalidateAllPlanCaches();

        require(ModelIOConfig.isOnnxMhaInPlaceKvCache(graph),
                "GroupQueryAttention in-place KV rewrite did not produce the in-place cache contract");
        log.info("Applied {} to {} attention ops; fixed cache buffers now advance through shared {}",
                SCHEMA_VERSION, rewrites.size(), CACHE_POSITION);
    }

    private static Discovery discover(SameDiff graph) {
        if (graph == null) {
            return Discovery.mismatch(0, "no graph");
        }
        List<SameDiffOp> attention = new ArrayList<>();
        int candidates = 0;
        for (SameDiffOp op : graph.getOps().values()) {
            if (op.getOp() != null && ATTENTION_OP.equals(op.getOp().opName())) {
                attention.add(op);
                if (readsPastReturnsPresent(graph, op)) {
                    candidates++;
                }
            }
        }
        if (candidates == 0) {
            return Discovery.mismatch(0, "no attention op reads a past cache and returns present K/V");
        }
        if (candidates != attention.size()) {
            return Discovery.mismatch(candidates, (attention.size() - candidates)
                    + " other attention op(s) would keep a different cache form");
        }

        ModelIOConfig.KVCacheNames past = ModelIOConfig.findKVCacheInputNames(graph);
        if (past == null || past.keyNames.size() != past.valueNames.size()) {
            return Discovery.mismatch(candidates, "past_key_values.N.key/value placeholders are missing or unpaired");
        }
        if (past.keyNames.size() != attention.size()) {
            return Discovery.mismatch(candidates, attention.size() + " attention ops for "
                    + past.keyNames.size() + " past key/value pairs");
        }

        SDVariable cachePosition = graph.getVariable(CACHE_POSITION);
        if (cachePosition != null && !(cachePosition.getVariableType() == VariableType.PLACEHOLDER
                && cachePosition.dataType() == DataType.INT64
                && cachePosition.getShape() != null && cachePosition.getShape().length == 1
                && cachePosition.getShape()[0] == 1)) {
            return Discovery.mismatch(candidates, CACHE_POSITION + " exists but is not an INT64 [1] placeholder");
        }
        SDVariable causalMask = graph.getVariable(CAUSAL_MASK);
        if (causalMask != null && !(causalMask.getVariableType() == VariableType.PLACEHOLDER
                && causalMask.dataType().isFPType()
                && causalMask.getShape() != null && causalMask.getShape().length == 4)) {
            return Discovery.mismatch(candidates, CAUSAL_MASK + " exists but is not a floating-point rank-4 placeholder");
        }

        Set<String> boundPast = new HashSet<>();
        Set<String> outputs = new HashSet<>(graph.outputs());
        List<LayerRewrite> rewrites = new ArrayList<>(attention.size());
        for (SameDiffOp op : attention) {
            String rejection = match(graph, op, past, boundPast, outputs, rewrites);
            if (rejection != null) {
                return Discovery.mismatch(candidates, op.getName() + " " + rejection);
            }
        }
        return new Discovery(rewrites, candidates, null);
    }

    /** Validates one attention op and records its rewrite; returns why it does not fit, or null. */
    private static String match(SameDiff graph, SameDiffOp op, ModelIOConfig.KVCacheNames past,
                                Set<String> boundPast, Set<String> outputs, List<LayerRewrite> rewrites) {
        List<String> inputs = op.getInputsToOp();
        List<String> opOutputs = op.getOutputsOfOp();
        if (inputs.size() != 6) {
            return "has " + inputs.size() + " inputs, not query, key, value, bias, past key, past value";
        }
        if (opOutputs.size() != 3) {
            return "has " + opOutputs.size() + " outputs, not attention, present key, present value";
        }
        if (!(op.getOp() instanceof DynamicCustomOp)) {
            return "is not a custom op";
        }
        long[] iArgs = ((DynamicCustomOp) op.getOp()).iArgs();
        if (iArgs == null || iArgs.length < 2 || iArgs[1] != 1) {
            return "is not causal";
        }
        SDVariable bias = graph.getVariable(inputs.get(3));
        INDArray biasArray = bias == null || bias.getVariableType() != VariableType.CONSTANT ? null : bias.getArr();
        if (biasArray == null || !biasArray.isEmpty()) {
            return "has an attention bias " + inputs.get(3) + ", where the in-place form takes " + CAUSAL_MASK;
        }

        String pastKeyName = inputs.get(4);
        String pastValueName = inputs.get(5);
        if (!past.keyNames.contains(pastKeyName) || !past.valueNames.contains(pastValueName)) {
            return "reads " + pastKeyName + " and " + pastValueName
                    + ", not a past_key_values.N.key/value pair";
        }
        if (!boundPast.add(pastKeyName) || !boundPast.add(pastValueName)) {
            return "shares its past cache with another attention op";
        }

        String presentKey = opOutputs.get(1);
        String presentValue = opOutputs.get(2);
        for (String present : new String[]{presentKey, presentValue}) {
            if (!outputs.contains(present)) {
                return "returns " + present + ", which is not a graph output";
            }
            if (hasReaders(graph.getVariables().get(present))) {
                return "returns " + present + ", which ops inside the graph read";
            }
        }

        SDVariable currentKey = graph.getVariable(inputs.get(1));
        SDVariable currentValue = graph.getVariable(inputs.get(2));
        SDVariable pastKey = graph.getVariable(pastKeyName);
        SDVariable pastValue = graph.getVariable(pastValueName);
        if (currentKey.dataType() != pastKey.dataType() || currentValue.dataType() != pastValue.dataType()) {
            return "writes " + currentKey.dataType() + "/" + currentValue.dataType() + " K/V into "
                    + pastKey.dataType() + "/" + pastValue.dataType() + " caches";
        }
        rewrites.add(new LayerRewrite(op, graph.getVariable(inputs.get(0)), currentKey, currentValue,
                pastKey, pastValue, presentKey, presentValue));
        return null;
    }

    /** An attention op that reads an external past cache and returns the present cache itself. */
    private static boolean readsPastReturnsPresent(SameDiff graph, SameDiffOp op) {
        List<String> inputs = op.getInputsToOp();
        List<String> outputs = op.getOutputsOfOp();
        if (inputs == null || inputs.size() < 6 || outputs == null || outputs.size() < 2) {
            return false;
        }
        SDVariable pastKey = graph.getVariable(inputs.get(4));
        return pastKey != null && pastKey.getVariableType() == VariableType.PLACEHOLDER;
    }

    private static boolean hasReaders(Variable variable) {
        return variable == null
                || (variable.getInputsForOp() != null && !variable.getInputsForOp().isEmpty())
                || (variable.getControlDepsForOp() != null && !variable.getControlDepsForOp().isEmpty())
                || (variable.getControlDepsForVar() != null && !variable.getControlDepsForVar().isEmpty());
    }

    private static void require(boolean condition, String message) {
        if (!condition) {
            throw new IllegalStateException(message);
        }
    }

    private static final class Discovery {
        /** Null when the graph does not fit the in-place form. */
        private final List<LayerRewrite> rewrites;
        /** Attention ops that read a past cache and return present K/V. */
        private final int candidates;
        private final String mismatch;

        private Discovery(List<LayerRewrite> rewrites, int candidates, String mismatch) {
            this.rewrites = rewrites;
            this.candidates = candidates;
            this.mismatch = mismatch;
        }

        private static Discovery mismatch(int candidates, String reason) {
            return new Discovery(null, candidates, reason);
        }
    }

    private static final class LayerRewrite {
        private final SameDiffOp op;
        private final SDVariable query;
        private final SDVariable currentKey;
        private final SDVariable currentValue;
        private final SDVariable pastKey;
        private final SDVariable pastValue;
        private final String presentKey;
        private final String presentValue;

        private LayerRewrite(SameDiffOp op, SDVariable query, SDVariable currentKey, SDVariable currentValue,
                             SDVariable pastKey, SDVariable pastValue, String presentKey, String presentValue) {
            this.op = op;
            this.query = query;
            this.currentKey = currentKey;
            this.currentValue = currentValue;
            this.pastKey = pastKey;
            this.pastValue = pastValue;
            this.presentKey = presentKey;
            this.presentValue = presentValue;
        }
    }
}
