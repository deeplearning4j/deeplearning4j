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

import onnx.Onnx;
import org.eclipse.deeplearning4j.vlm.model.loading.SameDiffOptimizationCache;
import org.eclipse.deeplearning4j.vlm.model.patching.OnnxGqaPresentKvToInPlacePatch;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.serde.SDZSerializer;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.onnx.OnnxTensorUtils;
import org.nd4j.onnxruntime.runner.OnnxRuntimeRunner;
import org.nd4j.samediff.frameworkimport.onnx.importer.OnnxFrameworkImporter;
import org.nd4j.shade.protobuf.ByteString;

import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;

import static org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.floatAttr;
import static org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.intAttr;
import static org.junit.jupiter.api.Assertions.*;

/**
 * GroupQueryAttention decoders (SmolVLM) generate with fixed-capacity KV caches that the attention
 * op writes in place at cache_position. The import keeps ONNX's present-K/V form; samediff-vlm's
 * model cache rewrites it to the cache_position / causal_mask form the generation pipeline drives.
 * These tests build a small decoder the way the SmolVLM export is built, and check the rewrite, its
 * SDZ round trips, padded prefill plus DSP-replayed decode against ONNX Runtime, and that graphs
 * outside the rewrite's contract are left alone.
 */
@Tag(TagNames.ONNX)
public class OnnxGqaInPlaceKvDecodeTest {

    private static final int HIDDEN = 32;
    private static final int NUM_HEADS = 4;
    private static final int KV_HEADS = 2;
    private static final int HEAD_DIM = 8;
    private static final int KV_HIDDEN = KV_HEADS * HEAD_DIM;
    private static final int VOCAB = 16;
    private static final int MAX_POSITIONS = 16;
    private static final int PROMPT = 3;
    private static final int PADDED_PROMPT = 5;
    private static final int DECODE_STEPS = 10;
    private static final int CAPACITY = PADDED_PROMPT + DECODE_STEPS;
    private static final String ATTENTION_OP = "onnx_multi_head_attention";

    @TempDir
    Path tempDir;

    @Test
    public void testImportedDecoderIsRewrittenToInPlaceKv() throws Exception {
        try (SameDiff sd = importDecoder(write(decoderModel(2)))) {
            List<SameDiffOp> attention = attentionOps(sd);
            assertEquals(2, attention.size(), "attention ops in the imported decoder");
            for (SameDiffOp op : attention) {
                assertEquals(6, op.getInputsToOp().size(), "imported attention inputs of " + op.getName());
                assertEquals(3, op.getOutputsOfOp().size(), "imported attention outputs of " + op.getName());
            }
            assertTrue(sd.outputs().contains("present.0.key"), "the import keeps present K/V as graph outputs");
            assertFalse(ModelIOConfig.isOnnxMhaInPlaceKvCache(sd), "the import is not in-place yet");
            assertTrue(new OnnxGqaPresentKvToInPlacePatch().appliesTo(sd));

            assertTrue(OnnxGqaPresentKvToInPlacePatch.applyIfApplicable(sd));
            assertInPlaceContract(sd, 2);

            assertFalse(OnnxGqaPresentKvToInPlacePatch.applyIfApplicable(sd), "the rewrite applies once");
            assertInPlaceContract(sd, 2);
        }
    }

    /**
     * The model cache patches the raw import after an SDZ reload, and the patched graph is saved and
     * reloaded again as the optimized cache entry. Both reloads must keep the rewrite and compute the same.
     */
    @Test
    public void testRewriteSurvivesSdzRoundTrips() throws Exception {
        File modelFile = write(decoderModel(2));
        File rawSdz = tempDir.resolve("raw.sdz").toFile();
        File patchedSdz = tempDir.resolve("patched.sdz").toFile();
        try (SameDiff raw = importDecoder(modelFile)) {
            SDZSerializer.save(raw, rawSdz, false, Map.of());
        }

        try (SameDiff patched = SDZSerializer.load(rawSdz, false)) {
            for (SameDiffOp op : attentionOps(patched)) {
                assertEquals(6, op.getInputsToOp().size(), "reloaded raw attention inputs of " + op.getName());
                assertEquals(3, op.getOutputsOfOp().size(), "reloaded raw attention outputs of " + op.getName());
            }
            assertTrue(patched.outputs().contains("present.1.value"), "the raw SDZ keeps present K/V as graph outputs");

            assertTrue(OnnxGqaPresentKvToInPlacePatch.applyIfApplicable(patched));
            assertInPlaceContract(patched, 2);
            SDZSerializer.save(patched, patchedSdz, false, Map.of());

            try (SameDiff reloaded = SDZSerializer.load(patchedSdz, false)) {
                assertInPlaceContract(reloaded, 2);

                Nd4j.getRandom().setSeed(7);
                Map<String, INDArray> prefill = paddedPrefillInputs(Nd4j.randn(DataType.FLOAT, 1, PADDED_PROMPT, HIDDEN));
                Map<String, INDArray> initial = caches(2);
                Map<String, INDArray> patchedCaches = copies(initial);
                Map<String, INDArray> reloadedCaches = copies(initial);

                INDArray patchedLogits = runPrefill(patched, prefill, patchedCaches);
                INDArray reloadedLogits = runPrefill(reloaded, prefill, reloadedCaches);
                assertClose(patchedLogits, reloadedLogits, 1e-5, "logits of the reloaded rewrite");
                for (String name : initial.keySet()) {
                    assertClose(patchedCaches.get(name), reloadedCaches.get(name), 1e-5,
                            name + " written by the reloaded rewrite");
                    assertTrue(maxAbsDiff(rows(initial.get(name), 0, PADDED_PROMPT),
                                    rows(patchedCaches.get(name), 0, PADDED_PROMPT)) > 0,
                            "prefill writes " + name + " rows [0, " + PADDED_PROMPT + ") in place");
                    assertEquals(0.0, maxAbsDiff(rows(initial.get(name), PADDED_PROMPT, CAPACITY),
                                    rows(patchedCaches.get(name), PADDED_PROMPT, CAPACITY)),
                            "prefill leaves " + name + " rows from " + PADDED_PROMPT + " on untouched");
                }
            }
        }
    }

    /**
     * Loads the decoder the way the model cache does, then generates the way the pipeline does: a
     * padded prefill into fixed-capacity caches, then decode steps fed one set of input arrays that
     * are updated in place, with DSP capture and replay enabled. Every step's logits and every cache
     * row written so far must match ONNX Runtime running the unpadded present-K/V model.
     */
    @Test
    public void testPaddedPrefillAndDspDecodeMatchOrt() throws Exception {
        int layers = 2;
        File modelFile = write(decoderModel(layers));
        Nd4j.getRandom().setSeed(11);
        INDArray prompt = Nd4j.randn(DataType.FLOAT, 1, PROMPT, HIDDEN);
        List<INDArray> steps = new ArrayList<>();
        for (int i = 0; i < DECODE_STEPS; i++) {
            steps.add(Nd4j.randn(DataType.FLOAT, 1, 1, HIDDEN));
        }
        List<Map<String, INDArray>> expected = runOrt(modelFile, layers, prompt, steps);

        try (SameDiff sd = loadLikeProduction(modelFile)) {
            assertInPlaceContract(sd, layers);
            // The pipeline's DSP setup: every runtime input, caches included, changes between steps.
            sd.markDynamicShapePlanInputsMutable(sd.inputs());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> caches = caches(layers);

            // Padded prefill: the prompt rows, then padding rows that only the causal mask keeps out.
            INDArray paddedEmbeds = Nd4j.randn(DataType.FLOAT, 1, PADDED_PROMPT, HIDDEN).muli(3);
            paddedEmbeds.get(NDArrayIndex.all(), NDArrayIndex.interval(0, PROMPT), NDArrayIndex.all()).assign(prompt);
            INDArray prefillLogits = runPrefill(sd, paddedPrefillInputs(paddedEmbeds), caches);
            Map<String, INDArray> ortPrefill = expected.get(0);
            assertClose(ortPrefill.get("logits"),
                    prefillLogits.get(NDArrayIndex.all(), NDArrayIndex.interval(0, PROMPT), NDArrayIndex.all()),
                    "prefill logits");
            assertCachesMatch(ortPrefill, caches, layers, PROMPT, "prefill");

            // Decode: the first step overwrites the padding rows before the mask exposes them.
            INDArray stepEmbeds = Nd4j.zeros(DataType.FLOAT, 1, 1, HIDDEN);
            INDArray causalMask = Nd4j.zeros(DataType.FLOAT, 1, 1, 1, CAPACITY).assign(ModelIOConfig.MASK_FILL);
            causalMask.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(),
                    NDArrayIndex.interval(0, PROMPT)).assign(0);
            INDArray attentionMask = Nd4j.zeros(DataType.LONG, 1, CAPACITY);
            attentionMask.get(NDArrayIndex.all(), NDArrayIndex.interval(0, PROMPT)).assign(1);
            INDArray positionIds = Nd4j.zeros(DataType.LONG, 1, 1);
            INDArray cachePosition = Nd4j.scalar(DataType.INT64, (long) PROMPT);
            Map<String, INDArray> decode = new LinkedHashMap<>(caches);
            decode.put("inputs_embeds", stepEmbeds);
            decode.put("attention_mask", attentionMask);
            decode.put("position_ids", positionIds);
            decode.put(OnnxGqaPresentKvToInPlacePatch.CAUSAL_MASK, causalMask);
            decode.put(OnnxGqaPresentKvToInPlacePatch.CACHE_POSITION, cachePosition);
            Map<String, INDArray> decodeFeed = feed(sd, decode);

            for (int step = 0; step < DECODE_STEPS; step++) {
                int pos = PROMPT + step;
                stepEmbeds.assign(steps.get(step));
                causalMask.putScalar(new long[]{0, 0, 0, pos}, 0.0f);
                attentionMask.putScalar(new long[]{0, pos}, 1);
                positionIds.putScalar(new long[]{0, 0}, pos);
                cachePosition.putScalar(new long[]{}, (long) pos);

                INDArray logits = sd.output(decodeFeed, "logits").get("logits").dup();
                Map<String, INDArray> ort = expected.get(step + 1);
                assertClose(ort.get("logits"), logits, "decode step " + step + " logits");
                assertCachesMatch(ort, caches, layers, pos + 1, "decode step " + step);
            }

            String context = "GroupQueryAttention decoder with in-place KV after " + DECODE_STEPS + " decode steps";
            DspPlanAssertions.assertOpPresentInPlan(sd, ATTENTION_OP, context);
            DspPlanAssertions.assertNoCaptureFailures(sd, context);
            DspPlanAssertions.assertFullyReplaying(sd, context);
        }
    }

    /**
     * Only the exact import shape is rewritten: causal attention ops, all of them, whose present K/V
     * are graph outputs nothing else reads. Anything else keeps the graph exactly as it was.
     */
    @Test
    public void testGraphsOutsideTheContractAreLeftUntouched() {
        try (SameDiff control = attentionGraph(new boolean[]{true, true}, 3, false)) {
            assertTrue(OnnxGqaPresentKvToInPlacePatch.applyIfApplicable(control), "the contract graph is rewritten");
            assertTrue(ModelIOConfig.isOnnxMhaInPlaceKvCache(control));
        }

        try (SameDiff nonCausal = attentionGraph(new boolean[]{false, false}, 3, false)) {
            String before = snapshot(nonCausal);
            OnnxGqaPresentKvToInPlacePatch patch = new OnnxGqaPresentKvToInPlacePatch();
            assertFalse(patch.appliesTo(nonCausal));
            assertThrows(IllegalStateException.class, () -> patch.apply(nonCausal));
            assertEquals(before, snapshot(nonCausal), "a refused apply must not change the graph");
        }

        assertLeftUntouched(attentionGraph(new boolean[]{false, false}, 3, false), "non-causal attention");
        assertLeftUntouched(attentionGraph(new boolean[]{true, true}, 1, false), "attention without present outputs");
        assertLeftUntouched(attentionGraph(new boolean[]{true, true}, 3, true), "present K/V read inside the graph");
        assertLeftUntouched(attentionGraph(new boolean[]{true, false}, 3, false), "mixed causal and non-causal layers");
    }

    /**
     * SmolDocling's external-KV patch claims any decoder with 30 attention ops, inputs_embeds,
     * past_key_values.0.key and present.0.key, and fails the load when the graph is not SmolDocling's.
     * A 30-layer GroupQueryAttention decoder must load because the GQA rewrite runs first.
     */
    @Test
    public void testThirtyLayerDecoderLoadsThroughTheOptimizationCache() throws Exception {
        try (SameDiff sd = loadLikeProduction(write(decoderModel(30)))) {
            assertInPlaceContract(sd, 30);
        }
    }

    private static SameDiff importDecoder(File modelFile) {
        return new OnnxFrameworkImporter().runImport(modelFile.getAbsolutePath(), Map.of(), false, false);
    }

    /**
     * Loads the way OnnxModelCache does: the raw import, then the optimization cache's graph patches
     * and optimizer. Weights stay float32 so the comparison with ONNX Runtime measures the rewrite,
     * not float16 rounding.
     */
    private static SameDiff loadLikeProduction(File modelFile) {
        String previous = System.getProperty(ND4JSystemProperties.OPTIMIZER_WEIGHT_DTYPE);
        System.setProperty(ND4JSystemProperties.OPTIMIZER_WEIGHT_DTYPE, "float32");
        try {
            return SameDiffOptimizationCache.optimizeWithCache(importDecoder(modelFile), modelFile, true);
        } finally {
            if (previous == null) {
                System.clearProperty(ND4JSystemProperties.OPTIMIZER_WEIGHT_DTYPE);
            } else {
                System.setProperty(ND4JSystemProperties.OPTIMIZER_WEIGHT_DTYPE, previous);
            }
        }
    }

    /**
     * ONNX Runtime reference: the unpadded prompt from an empty past, then one call per decode step
     * fed the previous call's present K/V. Element 0 is the prompt, element s + 1 decode step s.
     */
    private static List<Map<String, INDArray>> runOrt(File modelFile, int layers, INDArray prompt,
                                                      List<INDArray> steps) throws Exception {
        List<Map<String, INDArray>> results = new ArrayList<>();
        Map<String, INDArray> past = new LinkedHashMap<>();
        for (int i = 0; i < layers; i++) {
            past.put(pastKey(i), Nd4j.create(DataType.FLOAT, 1, KV_HEADS, 0, HEAD_DIM));
            past.put(pastValue(i), Nd4j.create(DataType.FLOAT, 1, KV_HEADS, 0, HEAD_DIM));
        }
        Nd4j.getExecutioner().commit();
        try (OnnxRuntimeRunner runner = OnnxRuntimeRunner.builder()
                .modelUri(modelFile.getAbsolutePath())
                .build()) {
            for (int call = 0; call <= steps.size(); call++) {
                INDArray embeds = call == 0 ? prompt : steps.get(call - 1);
                int position = call == 0 ? 0 : PROMPT + call - 1;
                int length = (int) embeds.size(1);
                Map<String, INDArray> inputs = new LinkedHashMap<>(past);
                inputs.put("inputs_embeds", embeds);
                inputs.put("attention_mask", Nd4j.ones(DataType.LONG, 1, position + length));
                inputs.put("position_ids", positions(position, length));
                Map<String, INDArray> kept = new LinkedHashMap<>();
                for (Map.Entry<String, INDArray> output : runner.exec(inputs).entrySet()) {
                    kept.put(output.getKey(), output.getValue().dup());
                }
                results.add(kept);
                for (int i = 0; i < layers; i++) {
                    past.put(pastKey(i), kept.get("present." + i + ".key"));
                    past.put(pastValue(i), kept.get("present." + i + ".value"));
                }
            }
        }
        return results;
    }

    /** The padded prefill feed the pipeline builds: PROMPT real rows, the rest padding. */
    private static Map<String, INDArray> paddedPrefillInputs(INDArray paddedEmbeds) {
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("inputs_embeds", paddedEmbeds);
        INDArray attentionMask = Nd4j.zeros(DataType.LONG, 1, PADDED_PROMPT);
        attentionMask.get(NDArrayIndex.all(), NDArrayIndex.interval(0, PROMPT)).assign(1);
        inputs.put("attention_mask", attentionMask);
        inputs.put("position_ids", positions(0, PADDED_PROMPT));
        inputs.put(OnnxGqaPresentKvToInPlacePatch.CAUSAL_MASK,
                GenerationPipeline.buildPaddedPrefillCausalMask(PROMPT, PADDED_PROMPT, CAPACITY, DataType.FLOAT));
        inputs.put(OnnxGqaPresentKvToInPlacePatch.CACHE_POSITION, Nd4j.scalar(DataType.INT64, 0L));
        return inputs;
    }

    private static INDArray runPrefill(SameDiff sd, Map<String, INDArray> prefill, Map<String, INDArray> caches) {
        Map<String, INDArray> available = new LinkedHashMap<>(prefill);
        available.putAll(caches);
        return sd.output(feed(sd, available), "logits").get("logits").dup();
    }

    /** The feed for every input the decoder declares; a declared input the loop lacks fails the test. */
    private static Map<String, INDArray> feed(SameDiff sd, Map<String, INDArray> available) {
        Map<String, INDArray> feed = new LinkedHashMap<>();
        for (String input : sd.inputs()) {
            INDArray array = available.get(input);
            assertNotNull(array, "the decoder declares input " + input + ", which the decode loop does not feed");
            feed.put(input, array);
        }
        return feed;
    }

    private static List<SameDiffOp> attentionOps(SameDiff sd) {
        List<SameDiffOp> ops = new ArrayList<>();
        for (SameDiffOp op : sd.getOps().values()) {
            if (ATTENTION_OP.equals(op.getOp().opName())) {
                ops.add(op);
            }
        }
        return ops;
    }

    /** The form the generation pipeline drives: causal single-output attention over in-place caches. */
    private static void assertInPlaceContract(SameDiff sd, int layers) {
        List<SameDiffOp> attention = attentionOps(sd);
        assertEquals(layers, attention.size(), "attention ops");
        Set<String> keyCaches = new HashSet<>();
        for (SameDiffOp op : attention) {
            List<String> inputs = op.getInputsToOp();
            String where = op.getName() + " " + inputs;
            assertTrue(inputs.size() == 7 || inputs.size() == 9,
                    "in-place attention inputs (7 unfused or 9 with fused RoPE cos/sin) of " + where);
            assertEquals(OnnxGqaPresentKvToInPlacePatch.CAUSAL_MASK, inputs.get(3), "attention mask of " + where);
            assertTrue(inputs.get(4).matches("past_key_values\\.\\d+\\.key"), "key cache of " + where);
            assertEquals(inputs.get(4).replace(".key", ".value"), inputs.get(5), "value cache of " + where);
            assertEquals(OnnxGqaPresentKvToInPlacePatch.CACHE_POSITION, inputs.get(6), "cache position of " + where);
            assertTrue(keyCaches.add(inputs.get(4)), "each layer owns its caches: " + where);
            assertEquals(1, op.getOutputsOfOp().size(), "in-place attention outputs of " + where);
            assertEquals(1L, ((DynamicCustomOp) op.getOp()).iArgs()[1], "causal attention: " + where);
            if (op.getOp() instanceof OnnxMultiHeadAttention) {
                assertEquals(1, ((OnnxMultiHeadAttention) op.getOp()).getNumOutputs(), "declared outputs of " + where);
            }
        }
        assertEquals(List.of("logits"), sd.outputs(), "graph outputs");
        for (String name : sd.getVariables().keySet()) {
            assertFalse(name.startsWith("present."), "present K/V variable left behind: " + name);
        }
        SDVariable cachePosition = sd.getVariable(OnnxGqaPresentKvToInPlacePatch.CACHE_POSITION);
        assertNotNull(cachePosition, "cache_position");
        assertEquals(VariableType.PLACEHOLDER, cachePosition.getVariableType(), "cache_position kind");
        assertEquals(DataType.INT64, cachePosition.dataType(), "cache_position type");
        assertTrue(ModelIOConfig.isOnnxMhaInPlaceKvCache(sd), "ModelIOConfig sees the in-place KV form");
    }

    /** The cache rows [0, length) the op wrote in place must equal ONNX Runtime's present K/V. */
    private static void assertCachesMatch(Map<String, INDArray> ort, Map<String, INDArray> caches, int layers,
                                          int length, String what) {
        for (int i = 0; i < layers; i++) {
            for (String kind : new String[]{"key", "value"}) {
                INDArray present = ort.get("present." + i + "." + kind);
                assertEquals(length, present.size(2), "ONNX Runtime present length at " + what);
                assertClose(present, rows(caches.get("past_key_values." + i + "." + kind), 0, length),
                        what + " cache " + i + "." + kind);
            }
        }
    }

    private static void assertLeftUntouched(SameDiff sd, String why) {
        try (SameDiff graph = sd) {
            String before = snapshot(graph);
            assertFalse(OnnxGqaPresentKvToInPlacePatch.applyIfApplicable(graph), why + " must not be rewritten");
            assertEquals(before, snapshot(graph), why + " must be left unchanged");
            assertFalse(graph.hasVariable(OnnxGqaPresentKvToInPlacePatch.CACHE_POSITION), why + " gained cache_position");
            assertFalse(graph.hasVariable(OnnxGqaPresentKvToInPlacePatch.CAUSAL_MASK), why + " gained causal_mask");
        }
    }

    /** Ops with their inputs, outputs and attention output count, the graph outputs, and the variable names. */
    private static String snapshot(SameDiff sd) {
        Map<String, String> ops = new TreeMap<>();
        for (SameDiffOp op : sd.getOps().values()) {
            String numOutputs = op.getOp() instanceof OnnxMultiHeadAttention
                    ? " numOutputs=" + ((OnnxMultiHeadAttention) op.getOp()).getNumOutputs() : "";
            ops.put(op.getName(), op.getInputsToOp() + " -> " + op.getOutputsOfOp() + numOutputs);
        }
        return ops + " outputs=" + sd.outputs() + " variables=" + new TreeSet<>(sd.getVariables().keySet());
    }

    /**
     * Two attention layers in the imported present-K/V form: past K/V placeholders and present K/V
     * graph outputs, optionally also read inside the graph.
     */
    private static SameDiff attentionGraph(boolean[] causal, int numOutputs, boolean readPresent) {
        SameDiff sd = SameDiff.create();
        SDVariable query = sd.placeHolder("query", DataType.FLOAT, -1, -1, HIDDEN);
        SDVariable key = sd.placeHolder("key", DataType.FLOAT, -1, -1, KV_HIDDEN);
        SDVariable value = sd.placeHolder("value", DataType.FLOAT, -1, -1, KV_HIDDEN);
        List<String> outputs = new ArrayList<>();
        for (int i = 0; i < causal.length; i++) {
            SDVariable pastK = sd.placeHolder(pastKey(i), DataType.FLOAT, -1, KV_HEADS, -1, HEAD_DIM);
            SDVariable pastV = sd.placeHolder(pastValue(i), DataType.FLOAT, -1, KV_HEADS, -1, HEAD_DIM);
            SDVariable[] out = new OnnxMultiHeadAttention(sd, query, key, value, null, pastK, pastV,
                    NUM_HEADS, 0.0, causal[i], numOutputs).outputVariables();
            out[0].rename("attn." + i);
            outputs.add("attn." + i);
            for (int o = 1; o < out.length; o++) {
                String present = "present." + i + (o == 1 ? ".key" : ".value");
                out[o].rename(present);
                outputs.add(present);
                if (readPresent) {
                    out[o].sum("read." + present);
                    outputs.add("read." + present);
                }
            }
        }
        sd.setOutputs(outputs);
        return sd;
    }

    /** Fixed-capacity caches holding stale values, as a reused pipeline buffer would. */
    private static Map<String, INDArray> caches(int layers) {
        Map<String, INDArray> caches = new LinkedHashMap<>();
        for (int i = 0; i < layers; i++) {
            caches.put(pastKey(i), Nd4j.randn(DataType.FLOAT, 1, KV_HEADS, CAPACITY, HEAD_DIM).muli(5));
            caches.put(pastValue(i), Nd4j.randn(DataType.FLOAT, 1, KV_HEADS, CAPACITY, HEAD_DIM).muli(5));
        }
        return caches;
    }

    private static Map<String, INDArray> copies(Map<String, INDArray> arrays) {
        Map<String, INDArray> copies = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> entry : arrays.entrySet()) {
            copies.put(entry.getKey(), entry.getValue().dup());
        }
        return copies;
    }

    private static INDArray rows(INDArray cache, int from, int to) {
        return cache.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(from, to), NDArrayIndex.all());
    }

    private static INDArray positions(int start, int length) {
        long[] values = new long[length];
        for (int i = 0; i < length; i++) {
            values[i] = start + i;
        }
        return Nd4j.createFromArray(values).reshape(1, length);
    }

    private static String pastKey(int layer) {
        return "past_key_values." + layer + ".key";
    }

    private static String pastValue(int layer) {
        return "past_key_values." + layer + ".value";
    }

    /** Within TF32 matmul error: 1e-2 of the reference's largest magnitude, and at least 1e-2. */
    private static void assertClose(INDArray want, INDArray got, String what) {
        double scale = Math.max(1.0, Transforms.abs(want, true).maxNumber().doubleValue());
        assertClose(want, got, 1e-2 * scale, what);
    }

    private static void assertClose(INDArray want, INDArray got, double tolerance, String what) {
        assertArrayEquals(want.shape(), got.shape(), "shape of " + what);
        double maxDiff = maxAbsDiff(want, got);
        assertTrue(maxDiff <= tolerance, what + ": max abs diff " + maxDiff + " > " + tolerance);
    }

    private static double maxAbsDiff(INDArray want, INDArray got) {
        return Transforms.abs(want.sub(got.castTo(want.dataType())), false).maxNumber().doubleValue();
    }

    /**
     * A decoder exported like SmolVLM's decoder_model_merged.onnx: per layer q/k/v projections,
     * com.microsoft RotaryEmbedding on q and k, com.microsoft GroupQueryAttention over past K/V with
     * seqlens_k and total_sequence_length derived from attention_mask, an output projection and a
     * residual; logits from a final projection.
     */
    private static Onnx.ModelProto decoderModel(int layers) {
        Nd4j.getRandom().setSeed(1234 + layers);
        Onnx.GraphProto.Builder graph = Onnx.GraphProto.newBuilder().setName("gqa_decoder");
        graph.addInput(valueInfo("inputs_embeds", Onnx.TensorProto.DataType.FLOAT,
                "batch_size", "sequence_length", HIDDEN));
        graph.addInput(valueInfo("attention_mask", Onnx.TensorProto.DataType.INT64,
                "batch_size", "total_sequence_length"));
        graph.addInput(valueInfo("position_ids", Onnx.TensorProto.DataType.INT64,
                "batch_size", "sequence_length"));
        graph.addOutput(valueInfo("logits", Onnx.TensorProto.DataType.FLOAT,
                "batch_size", "sequence_length", VOCAB));

        // seqlens_k = sum(attention_mask) - 1 and total_sequence_length = width of attention_mask, as exported.
        int int32 = Onnx.TensorProto.DataType.INT32.getNumber();
        graph.addNode(node("Constant", "", List.of(), List.of("one_1d"), tensorValue(int64One(true))));
        graph.addNode(node("Constant", "", List.of(), List.of("one_0d"), tensorValue(int64One(false))));
        graph.addNode(node("ReduceSum", "", List.of("attention_mask", "one_1d"), List.of("mask_sum"),
                intAttr("keepdims", 1)));
        graph.addNode(node("Sub", "", List.of("mask_sum", "one_1d"), List.of("mask_last")));
        graph.addNode(node("Cast", "", List.of("mask_last"), List.of("mask_lengths"), intAttr("to", int32)));
        graph.addNode(node("Shape", "", List.of("attention_mask"), List.of("mask_shape")));
        graph.addNode(node("Gather", "", List.of("mask_shape", "one_0d"), List.of("mask_total"), intAttr("axis", 0)));
        graph.addNode(node("Cast", "", List.of("mask_total"), List.of("mask_total_length"), intAttr("to", int32)));

        // Rotary caches [positions, head_dim / 2], theta 10000.
        INDArray cos = Nd4j.create(DataType.FLOAT, MAX_POSITIONS, HEAD_DIM / 2);
        INDArray sin = Nd4j.create(DataType.FLOAT, MAX_POSITIONS, HEAD_DIM / 2);
        for (int p = 0; p < MAX_POSITIONS; p++) {
            for (int i = 0; i < HEAD_DIM / 2; i++) {
                double angle = p * Math.pow(10000.0, -2.0 * i / HEAD_DIM);
                cos.putScalar(new long[]{p, i}, Math.cos(angle));
                sin.putScalar(new long[]{p, i}, Math.sin(angle));
            }
        }
        graph.addInitializer(OnnxTensorUtils.toTensorProto(cos, "cos_cache"));
        graph.addInitializer(OnnxTensorUtils.toTensorProto(sin, "sin_cache"));

        String hidden = "inputs_embeds";
        for (int i = 0; i < layers; i++) {
            String p = "layers." + i + ".";
            String presentKey = "present." + i + ".key";
            String presentValue = "present." + i + ".value";
            graph.addInput(valueInfo(pastKey(i), Onnx.TensorProto.DataType.FLOAT,
                    "batch_size", KV_HEADS, "past_sequence_length", HEAD_DIM));
            graph.addInput(valueInfo(pastValue(i), Onnx.TensorProto.DataType.FLOAT,
                    "batch_size", KV_HEADS, "past_sequence_length", HEAD_DIM));
            graph.addOutput(valueInfo(presentKey, Onnx.TensorProto.DataType.FLOAT,
                    "batch_size", KV_HEADS, "total_sequence_length", HEAD_DIM));
            graph.addOutput(valueInfo(presentValue, Onnx.TensorProto.DataType.FLOAT,
                    "batch_size", KV_HEADS, "total_sequence_length", HEAD_DIM));

            graph.addInitializer(weight(p + "q_proj", HIDDEN, HIDDEN));
            graph.addInitializer(weight(p + "k_proj", HIDDEN, KV_HIDDEN));
            graph.addInitializer(weight(p + "v_proj", HIDDEN, KV_HIDDEN));
            graph.addInitializer(weight(p + "o_proj", HIDDEN, HIDDEN));
            graph.addNode(node("MatMul", "", List.of(hidden, p + "q_proj"), List.of(p + "q")));
            graph.addNode(node("MatMul", "", List.of(hidden, p + "k_proj"), List.of(p + "k")));
            graph.addNode(node("MatMul", "", List.of(hidden, p + "v_proj"), List.of(p + "v")));
            for (String x : new String[]{"q", "k"}) {
                graph.addNode(node("RotaryEmbedding", "com.microsoft",
                        List.of(p + x, "position_ids", "cos_cache", "sin_cache"), List.of(p + x + "_rot"),
                        intAttr("interleaved", 0), intAttr("num_heads", 0), intAttr("rotary_embedding_dim", 0)));
            }
            graph.addNode(node("GroupQueryAttention", "com.microsoft",
                    List.of(p + "q_rot", p + "k_rot", p + "v", pastKey(i), pastValue(i),
                            "mask_lengths", "mask_total_length", "", ""),
                    List.of(p + "attn", presentKey, presentValue),
                    intAttr("num_heads", NUM_HEADS), intAttr("kv_num_heads", KV_HEADS), floatAttr("scale", 0.3f),
                    floatAttr("softcap", 0f), intAttr("do_rotary", 0), intAttr("rotary_interleaved", 0)));
            graph.addNode(node("MatMul", "", List.of(p + "attn", p + "o_proj"), List.of(p + "o")));
            graph.addNode(node("Add", "", List.of(hidden, p + "o"), List.of(p + "out")));
            hidden = p + "out";
        }
        graph.addInitializer(weight("lm_head", HIDDEN, VOCAB));
        graph.addNode(node("MatMul", "", List.of(hidden, "lm_head"), List.of("logits")));

        return Onnx.ModelProto.newBuilder()
                .setIrVersion(7)
                .setGraph(graph)
                .addOpsetImport(Onnx.OperatorSetIdProto.newBuilder().setDomain("").setVersion(14))
                .addOpsetImport(Onnx.OperatorSetIdProto.newBuilder().setDomain("com.microsoft").setVersion(1))
                .build();
    }

    private static Onnx.NodeProto node(String opType, String domain, List<String> inputs, List<String> outputs,
                                       Onnx.AttributeProto... attributes) {
        return Onnx.NodeProto.newBuilder()
                .setName(outputs.get(0) + "/" + opType)
                .setOpType(opType)
                .setDomain(domain)
                .addAllInput(inputs)
                .addAllOutput(outputs)
                .addAllAttribute(List.of(attributes))
                .build();
    }

    /** A tensor value info; String dims are symbolic (dim_param), numbers fixed (dim_value). */
    private static Onnx.ValueInfoProto valueInfo(String name, Onnx.TensorProto.DataType type, Object... dims) {
        Onnx.TensorShapeProto.Builder shape = Onnx.TensorShapeProto.newBuilder();
        for (Object dim : dims) {
            Onnx.TensorShapeProto.Dimension.Builder d = Onnx.TensorShapeProto.Dimension.newBuilder();
            if (dim instanceof String) {
                d.setDimParam((String) dim);
            } else {
                d.setDimValue(((Number) dim).longValue());
            }
            shape.addDim(d);
        }
        return Onnx.ValueInfoProto.newBuilder()
                .setName(name)
                .setType(Onnx.TypeProto.newBuilder().setTensorType(
                        Onnx.TypeProto.Tensor.newBuilder().setElemType(type.getNumber()).setShape(shape)))
                .build();
    }

    private static Onnx.AttributeProto tensorValue(Onnx.TensorProto value) {
        return Onnx.AttributeProto.newBuilder()
                .setName("value")
                .setType(Onnx.AttributeProto.AttributeType.TENSOR)
                .setT(value)
                .build();
    }

    /** INT64 1 as raw little-endian bytes, the way exporters write small constants. */
    private static Onnx.TensorProto int64One(boolean vector) {
        byte[] raw = ByteBuffer.allocate(Long.BYTES).order(ByteOrder.LITTLE_ENDIAN).putLong(1L).array();
        Onnx.TensorProto.Builder tensor = Onnx.TensorProto.newBuilder()
                .setDataType(Onnx.TensorProto.DataType.INT64.getNumber())
                .setRawData(ByteString.copyFrom(raw));
        if (vector) {
            tensor.addDims(1);
        }
        return tensor.build();
    }

    private static Onnx.TensorProto weight(String name, int rows, int cols) {
        return OnnxTensorUtils.toTensorProto(Nd4j.randn(DataType.FLOAT, rows, cols).divi(Math.sqrt(rows)), name);
    }

    private File write(Onnx.ModelProto model) throws Exception {
        File modelFile = Files.createTempFile(tempDir, "gqa-decoder", ".onnx").toFile();
        Files.write(modelFile.toPath(), model.toByteArray());
        return modelFile;
    }
}
