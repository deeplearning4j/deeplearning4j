/*
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.llm.generation;

import org.eclipse.deeplearning4j.llm.generation.sampling.SampledTokenContract;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.AutoregressiveDecode;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Sampled-token contract, native decode loops (CPU and CUDA; the Vulkan backend runs the same CPU
 * loop through {@code VulkanDecodeTokenSampler}, covered by
 * {@code org.eclipse.deeplearning4j.llm.sampling.VulkanNoCandidateTerminalTest}).
 *
 * <p>{@code token_sample} returns the vocabulary size {@code V} for a row with no unmasked column
 * ({@code tokenSampleIsMasked}: at or below {@code -infOrMax<T>}). Every native consumer treats
 * {@code V} as a TERMINAL no-candidate signal - the CUDA loop's explicit {@code REQUIRE_TRUE} -
 * before the id reaches a callback, stop check, output buffer, {@code input_ids} or an embedding
 * gather. It is never remapped to token 0 (the old greedy result for such a row).</p>
 *
 * <ul>
 *   <li>SCALAR loop, greedy and sampling: a fully masked row fails the decode with the
 *       no-candidate message, for FLOAT/HALF/BFLOAT16 sentinels.</li>
 *   <li>The realistic trigger: stop suppression below {@code minNewTokens} masks the ONLY
 *       unmasked columns (the stop ids).</li>
 *   <li>Dtype-exact predicate: a row holding one value just ABOVE the dtype sentinel selects it.</li>
 *   <li>SPECULATIVE verifier (MTP, K=1): a masked EMITTED verify row is terminal (the multi-row
 *       argmax validity code 2 on CUDA, {@code rowNoCandidateCpu} on CPU); a masked row past the
 *       committed prefix is NOT (it is conditioned on a rejected/unused draft).</li>
 *   <li>Multi-row commit (the default; Environment {@code mtpMultiRowCommit}, set
 *       programmatically and restored): the emitted BONUS row past an accepted draft is fully
 *       masked - terminal; the same fixture with multi-row commit switched off (a commit cap of
 *       one row) never emits it.</li>
 * </ul>
 *
 * <p>Plan harness: TestNativeArgmaxParity's TinyScalarPlan/TinyWindowPlan/TinyPredictorPlan, with
 * logits COMPUTED in the target dtype ({@code ids * 0 + constant}) so in-place policy stages never
 * write into a graph constant.</p>
 */
public class TestSampledTokenNoCandidateTerminal {
    private static final int BASE_TARGET_POSITION = 1;
    private static final int CACHE = 16;
    /** Text shared by every native no-candidate terminal (and SampledTokenContract). */
    private static final String NO_CANDIDATE = "Every logit in the row is masked";

    // ---------------------------------------------------------------------------------------
    // Scalar loop
    // ---------------------------------------------------------------------------------------

    @ParameterizedTest(name = "greedy, fully masked {0} row")
    @EnumSource(value = DataType.class, names = {"FLOAT", "HALF", "BFLOAT16"})
    public void greedyFullyMaskedRowIsTerminal(DataType dtype) {
        float[] row = new float[7];
        Arrays.fill(row, (float) SampledTokenContract.maskSentinel(dtype));
        row[3] = Float.NEGATIVE_INFINITY;  // a true -inf is masked in every dtype
        assertNoCandidateTerminal(row, dtype, DecodeSettings.greedy(),
                "greedy over a fully masked " + dtype + " row must fail with the no-candidate "
                        + "terminal, not emit token 0");
    }

    @ParameterizedTest(name = "sampling, fully masked {0} row")
    @EnumSource(value = DataType.class, names = {"FLOAT", "HALF", "BFLOAT16"})
    public void samplingFullyMaskedRowIsTerminal(DataType dtype) {
        float[] row = new float[300];  // spans more than one 256-wide reduction chunk
        Arrays.fill(row, (float) SampledTokenContract.maskSentinel(dtype));
        assertNoCandidateTerminal(row, dtype, DecodeSettings.sampling(),
                "sampling over a fully masked " + dtype + " row must fail with the no-candidate terminal");
    }

    /**
     * The production trigger: the only unmasked columns are stop ids, and stop suppression below
     * {@code minNewTokens} masks them - the step has no candidate at all.
     */
    @Test
    public void stopSuppressionLeavingNoCandidateIsTerminalGreedy() {
        float[] row = {Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, 5.0f, Float.NEGATIVE_INFINITY};
        DecodeSettings s = DecodeSettings.greedy();
        s.stopIds = Set.of(2);
        s.minNewTokens = 2;
        assertNoCandidateTerminal(row, DataType.FLOAT, s,
                "suppressing the only unmasked (stop) column must be the no-candidate terminal");
    }

    @Test
    public void stopSuppressionLeavingNoCandidateIsTerminalSampling() {
        float[] row = {Float.NEGATIVE_INFINITY, 4.0f, Float.NEGATIVE_INFINITY, 4.0f};
        DecodeSettings s = DecodeSettings.sampling();
        s.stopIds = Set.of(1, 3);
        s.minNewTokens = 3;
        assertNoCandidateTerminal(row, DataType.FLOAT, s,
                "suppressing every unmasked (stop) column must be the no-candidate terminal");
    }

    /**
     * Control for the predicate: the native mask test is dtype-exact. One value just above the
     * dtype sentinel is a real candidate and must be selected; every other column is masked.
     */
    @ParameterizedTest(name = "just above the {0} sentinel is a candidate")
    @EnumSource(value = DataType.class, names = {"FLOAT", "HALF", "BFLOAT16"})
    public void valueJustAboveSentinelIsSelected(DataType dtype) {
        float sentinel = (float) SampledTokenContract.maskSentinel(dtype);
        float justAbove;
        switch (dtype) {
            case HALF: justAbove = -65472.0f; break;                               // next fp16 above -65504
            case BFLOAT16: justAbove = Float.intBitsToFloat(0xFF7E0000); break;    // next bf16 above -max
            default: justAbove = -Float.MAX_VALUE; break;                          // FLOAT sentinel is -inf
        }
        assertFalse(SampledTokenContract.isMasked(justAbove, dtype), "fixture: value must be unmasked");
        float[] row = new float[5];
        Arrays.fill(row, sentinel);
        row[4] = justAbove;
        DecodeSettings s = DecodeSettings.greedy();
        s.maxNewTokens = 1;
        long[] tokens = runScalarDecode(row, dtype, s);
        assertEquals(1, tokens.length);
        assertEquals(4, tokens[0], "the only unmasked " + dtype + " column must be selected");
    }

    // ---------------------------------------------------------------------------------------
    // Speculative verifier (MTP, K=1)
    // ---------------------------------------------------------------------------------------

    /**
     * Verify row 0 is the EMITTED row (a no-candidate row accepts no draft, so the commit cap is
     * one row in either commit mode). Fully masked: the verifier's
     * argmax placeholder must never be committed; the step fails with the no-candidate terminal.
     */
    @Test
    public void speculativeMaskedEmittedVerifyRowIsTerminal() {
        float[] row0 = new float[512];
        Arrays.fill(row0, Float.NEGATIVE_INFINITY);
        float[] row1 = new float[512];
        row1[7] = 3.0f;
        RuntimeException thrown = assertThrows(RuntimeException.class,
                () -> runWindowStep(1, row0, row1, Collections.emptySet()),
                "a masked emitted verification row must fail the step");
        assertCauseChainContains(thrown, NO_CANDIDATE, "masked emitted verification row");
    }

    /**
     * Verify row 1 is fully masked but never emitted: row 0 accepts the draft, the draft is a stop
     * id, so the step terminates after row 0. A non-emitted row must not be treated as terminal.
     */
    @Test
    public void speculativeMaskedRowPastCommittedPrefixIsNotTerminal() {
        long draft = 1;
        float[] row0 = new float[512];
        row0[(int) draft] = 100.0f;
        float[] row1 = new float[512];
        Arrays.fill(row1, Float.NEGATIVE_INFINITY);
        long[] tokens = runWindowStep(draft, row0, row1, Set.of((int) draft));
        assertEquals(1, tokens.length, "the stop id ends generation after the first emitted token");
        assertEquals(draft, tokens[0]);
    }

    /**
     * Multi-row commit ON (sd::Environment {@code dsp().mtpMultiRowCommit()}, enabled here
     * programmatically - no SD_MTP_MULTI_ROW_COMMIT needed): row 0 accepts the draft (not a stop
     * id), so the commit cap is accepted + 1 = 2 and the BONUS row 1 is emitted. It is fully
     * masked, so the finalize gate must fail the step with the no-candidate terminal for row 1
     * instead of committing its argmax placeholder.
     */
    @Test
    public void multiRowCommitMaskedEmittedBonusRowIsTerminal() {
        long draft = 1;
        float[] row0 = new float[512];
        row0[(int) draft] = 100.0f;
        float[] row1 = new float[512];
        Arrays.fill(row1, Float.NEGATIVE_INFINITY);
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.mtpMultiRowCommit();
        try {
            env.setMtpMultiRowCommit(true);
            assertTrue(env.mtpMultiRowCommit(), "Environment must report the programmatic setting");
            assertTrue(Nd4j.getNativeOps().getMtpMultiRowCommit(),
                    "the NativeOps export must read the same sd::Environment setting");
            RuntimeException thrown = assertThrows(RuntimeException.class,
                    () -> runWindowStep(draft, row0, row1, Collections.emptySet()),
                    "a masked bonus row committed by multi-row commit must fail the step");
            assertCauseChainContains(thrown, NO_CANDIDATE, "masked emitted bonus row");
            assertCauseChainContains(thrown, "speculative verify row 1 of 2 emitted",
                    "the failing row must be the bonus row (row 1 of a 2-row commit)");
        } finally {
            env.setMtpMultiRowCommit(previous);
        }
        assertEquals(previous, env.mtpMultiRowCommit(), "the setting must be restored");
    }

    /**
     * Control for the test above, identical fixture with multi-row commit OFF (the explicit
     * off switch): the commit cap is one row, so the masked row 1 is never emitted and is not
     * terminal; the first emitted token is the accepted draft.
     */
    @Test
    public void singleRowCommitNeverEmitsMaskedBonusRow() {
        long draft = 1;
        float[] row0 = new float[512];
        row0[(int) draft] = 100.0f;
        float[] row1 = new float[512];
        Arrays.fill(row1, Float.NEGATIVE_INFINITY);
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.mtpMultiRowCommit();
        try {
            env.setMtpMultiRowCommit(false);
            assertFalse(Nd4j.getNativeOps().getMtpMultiRowCommit());
            long[] tokens = runWindowStep(draft, row0, row1, Collections.emptySet());
            assertTrue(tokens.length >= 1, "at least the first step must emit");
            assertEquals(draft, tokens[0], "row 0 accepted the draft");
        } finally {
            env.setMtpMultiRowCommit(previous);
        }
    }

    // ---------------------------------------------------------------------------------------
    // Harness
    // ---------------------------------------------------------------------------------------

    private static final class DecodeSettings {
        int maxNewTokens = 4;
        double temperature;
        int topK;
        double topP;
        int minNewTokens;
        long seed = 7L;
        Set<Integer> stopIds = Collections.emptySet();

        static DecodeSettings greedy() {
            return new DecodeSettings();
        }

        static DecodeSettings sampling() {
            DecodeSettings s = new DecodeSettings();
            s.temperature = 1.0;
            s.topK = 2;
            return s;
        }
    }

    private static void assertNoCandidateTerminal(float[] row, DataType dtype, DecodeSettings s, String message) {
        RuntimeException thrown = assertThrows(RuntimeException.class,
                () -> runScalarDecode(row, dtype, s), message);
        assertCauseChainContains(thrown, NO_CANDIDATE, message);
    }

    private static void assertCauseChainContains(Throwable thrown, String needle, String message) {
        StringBuilder text = new StringBuilder();
        for (Throwable cause = thrown; cause != null; cause = cause.getCause()) {
            text.append(cause.getMessage()).append(" | ");
        }
        assertTrue(text.toString().contains(needle), message + " - wrong failure: " + text);
    }

    private static long[] runScalarDecode(float[] row, DataType dtype, DecodeSettings s) {
        try (ScalarPlan plan = new ScalarPlan(row, dtype);
             INDArray embeddings = Nd4j.zeros(DataType.FLOAT, 1, 1, 1);
             INDArray table = Nd4j.ones(DataType.FLOAT, 2, 1);
             INDArray positions = Nd4j.valueArrayOf(new long[]{1, 1}, BASE_TARGET_POSITION, DataType.INT64)) {
            AutoregressiveDecode op = new AutoregressiveDecode(
                    embeddings, table, plan.input("ids"), plan.input("mask"), positions,
                    null, plan.executor.getNativePlanHandle(), plan.executor.getCachedOpContext(),
                    plan.executor.getCurrentPlan().getExternalInputKeys().length, plan.outputs.size(),
                    -1, -1, plan.ext("mask"), -1, plan.ext("ids"), plan.out("logits"),
                    -1, plan.ext("position"), plan.ext("cache_position"),
                    new int[0], new int[0], new int[0], new int[0], new int[0], new int[0],
                    s.maxNewTokens, -1, 0, BASE_TARGET_POSITION,
                    s.temperature, s.topK, s.topP, 1.0, s.stopIds);
            op.withSamplingPolicy(0.0, 0.0, 0.0, s.minNewTokens, 0, s.seed);
            return emitted(Nd4j.getExecutioner().exec(op));
        }
    }

    private static long[] runWindowStep(long draftToken, float[] row0, float[] row1, Set<Integer> stopIds) {
        try (WindowPlan window = new WindowPlan(row0, row1);
             PredictorPlan predictor = new PredictorPlan(draftToken);
             INDArray embeddings = Nd4j.zeros(DataType.FLOAT, 1, 1, 1);
             INDArray table = Nd4j.ones(DataType.FLOAT, 2, 1);
             INDArray positions = Nd4j.valueArrayOf(new long[]{1, 1}, BASE_TARGET_POSITION, DataType.INT64)) {
            DynamicShapePlanExecutor t = window.executor;
            DynamicShapePlanExecutor p = predictor.executor;
            AutoregressiveDecode op = new AutoregressiveDecode(
                    embeddings, table, window.input("ids"), window.input("mask"), positions,
                    null, t.getNativePlanHandle(), t.getCachedOpContext(),
                    t.getCurrentPlan().getExternalInputKeys().length, window.outputs.size(),
                    -1, -1, window.ext("mask"), -1, window.ext("ids"), window.out("logits"),
                    -1, window.ext("position"), window.ext("cache_position"),
                    new int[0], new int[0], new int[0], new int[0], new int[0], new int[0],
                    2, -1, 0, BASE_TARGET_POSITION, 0.0, 0, 0.0, 1.0, stopIds);
            op.withDecodePolicy(AutoregressiveDecode.DECODE_STRATEGY_SPECULATIVE,
                            1, window.width, 1, 1, -1, 1, 1.0, 0.0, 0)
                    .withActualSequenceLengthExtIdx(window.ext("actual_length"))
                    .withSpeculativeDecoding(1, AutoregressiveDecode.SPECULATOR_TYPE_MTP)
                    .withMtpPlan(predictor.input("ids"), predictor.input("carry"),
                            predictor.input("mask"), predictor.input("position"),
                            predictor.input("cache_position"),
                            new INDArray[]{predictor.input("key"), predictor.input("value")},
                            p.getNativePlanHandle(), p.getCachedOpContext(),
                            p.getCurrentPlan().getExternalInputKeys().length, predictor.outputs.size(),
                            predictor.ext("ids"), predictor.ext("carry"), predictor.ext("mask"),
                            predictor.ext("position"), predictor.ext("cache_position"),
                            new int[]{predictor.ext("key"), predictor.ext("value")},
                            predictor.out("logits"), predictor.out("hidden"), window.out("hidden"));
            return emitted(Nd4j.getExecutioner().exec(op));
        }
    }

    private static long[] emitted(INDArray[] result) {
        try {
            int count = (int) result[1].getLong(0);
            long[] tokens = new long[count];
            for (int i = 0; i < count; i++) tokens[i] = result[0].getLong(i);
            return tokens;
        } finally {
            for (INDArray array : result) array.close();
        }
    }

    /** Shared placeholder / index bookkeeping of the tiny plans. */
    private abstract static class TinyPlan implements AutoCloseable {
        final SameDiff graph = SameDiff.create();
        final Map<String, INDArray> inputs = new LinkedHashMap<>();
        final List<String> outputs = new ArrayList<>();
        DynamicShapePlanExecutor executor;

        SDVariable placeholder(String name, INDArray value) {
            inputs.put(name, value);
            return graph.placeHolder(name, value.dataType(), value.shape());
        }
        void output(SDVariable value) { outputs.add(value.name()); }
        INDArray input(String name) { return inputs.get(name); }
        int ext(String name) {
            int index = executor.findExternalInputIndex(name);
            assertTrue(index >= 0, "missing input " + name);
            return index;
        }
        int out(String name) {
            int index = executor.findOutputIndex(name);
            assertTrue(index >= 0, "missing output " + name);
            return index;
        }
        void compile() {
            graph.setDspAutoCompileEnabled(true);
            graph.setDspNativeAutoCompileEnabled(true);
            for (int i = 0; i < 8; i++) graph.output(inputs, outputs.toArray(new String[0]));
            executor = graph.getOrCreateSession().getDynamicShapePlanExecutor();
            assertNotNull(executor);
            assertNotNull(executor.getNativePlanHandle());
            assertFalse(executor.getNativePlanHandle().isNull());
        }
        @Override public void close() { graph.close(); }
    }

    /** W=1 scalar target whose [1,1,V] logits row is a constant in {@code dtype}. */
    private static final class ScalarPlan extends TinyPlan {
        ScalarPlan(float[] row, DataType dtype) {
            SDVariable ids = placeholder("ids", Nd4j.ones(DataType.INT64, 1, 1));
            output(ids.add("ids_echo", 1));
            INDArray mask = Nd4j.valueArrayOf(new long[]{1, 1, 1, CACHE}, -Float.MAX_VALUE, DataType.FLOAT);
            for (int k = 0; k < BASE_TARGET_POSITION; k++) mask.putScalar(new long[]{0, 0, 0, k}, 0);
            output(placeholder("mask", mask).add("mask_echo", 1));
            output(placeholder("position", Nd4j.valueArrayOf(new long[]{1}, BASE_TARGET_POSITION, DataType.INT64))
                    .add("position_echo", 1));
            output(placeholder("cache_position", Nd4j.valueArrayOf(new long[]{1}, BASE_TARGET_POSITION, DataType.INT64))
                    .add("cache_echo", 1));
            output(placeholder("actual_length", Nd4j.ones(DataType.INT64, 1)).add("len_echo", 1));
            SDVariable zero = ids.castTo(dtype).mul(0).reshape(1, 1, 1);
            SDVariable raw = zero.add(graph.constant(Nd4j.create(row.clone(), new long[]{1, 1, row.length}, dtype)));
            output(graph.reshape("logits", raw, 1, 1, row.length));
            compile();
        }
    }

    /** W=2 window target: verification rows 0 and 1 are the supplied constant vectors. */
    private static final class WindowPlan extends TinyPlan {
        final int width = 2;

        WindowPlan(float[] row0, float[] row1) {
            assertEquals(row0.length, row1.length, "fixture: rows must share the vocabulary");
            int vocab = row0.length;
            SDVariable ids = placeholder("ids", Nd4j.ones(DataType.INT64, 1, width));
            INDArray mask = Nd4j.valueArrayOf(new long[]{1, 1, width, CACHE}, -Float.MAX_VALUE, DataType.FLOAT);
            for (int row = 0; row < width; row++)
                for (int k = 0; k < BASE_TARGET_POSITION; k++) mask.putScalar(new long[]{0, 0, row, k}, 0);
            output(placeholder("mask", mask).add("mask_echo", 1));
            output(placeholder("position", Nd4j.valueArrayOf(new long[]{1}, BASE_TARGET_POSITION, DataType.INT64))
                    .add("position_echo", 1));
            output(placeholder("cache_position", Nd4j.valueArrayOf(new long[]{1}, BASE_TARGET_POSITION, DataType.INT64))
                    .add("cache_echo", 1));
            output(placeholder("actual_length", Nd4j.ones(DataType.INT64, 1)).add("len_echo", 1));
            float[] flat = new float[width * vocab];
            System.arraycopy(row0, 0, flat, 0, vocab);
            System.arraycopy(row1, 0, flat, vocab, vocab);
            SDVariable zero = ids.castTo(DataType.FLOAT).mul(0).sum(true, 1).reshape(1, 1, 1);
            SDVariable raw = zero.add(graph.constant(Nd4j.create(flat, new long[]{1, width, vocab}, DataType.FLOAT)));
            output(graph.reshape("logits", raw, 1, width, vocab));
            // Token-dependent hidden for the predictor carry publication.
            output(graph.reshape("hidden", ids.castTo(DataType.FLOAT).mul(11).reshape(1, width, 1), 1, width, 1));
            compile();
        }
    }

    /** Predictor proposing draftToken, BSHD KV layout (TestNativeArgmaxParity.TinyPredictorPlan). */
    private static final class PredictorPlan extends TinyPlan {
        PredictorPlan(long draftToken) {
            SDVariable ids = placeholder("ids", Nd4j.ones(DataType.INT64, 1, 1));
            SDVariable carry = placeholder("carry", Nd4j.valueArrayOf(new long[]{1, 1, 1}, 5, DataType.FLOAT));
            SDVariable mask = placeholder("mask",
                    Nd4j.valueArrayOf(new long[]{1, 1, 1, CACHE}, -Float.MAX_VALUE, DataType.FLOAT));
            output(placeholder("position", Nd4j.zeros(DataType.INT64, 1)).add("position_echo", 1));
            SDVariable position = placeholder("cache_position", Nd4j.zeros(DataType.INT64, 1));
            SDVariable key = placeholder("key", Nd4j.zeros(DataType.FLOAT, 1, CACHE, 1, 1));
            SDVariable value = placeholder("value", Nd4j.zeros(DataType.FLOAT, 1, CACHE, 1, 1));
            SDVariable tokenF = ids.reshape(1, 1, 1, 1).castTo(DataType.FLOAT);
            SDVariable k = carry.reshape(1, 1, 1, 1).mul(100).add(tokenF);
            SDVariable v = k.add(0.5);
            output(graph.nn().dotProductAttentionV2("attention", k, v, k, null, null,
                    key, value, position, mask, 0.0, 0.0, false, false));
            output(carry.add("hidden", 1));
            float[] bias = new float[2];
            bias[(int) draftToken] = 40.0f;
            SDVariable zero = ids.castTo(DataType.FLOAT).mul(0).reshape(1, 1, 1);
            SDVariable rawLogits = zero.add(graph.constant(Nd4j.createFromArray(bias).reshape(1, 1, 2)));
            output(graph.castTo("logits", rawLogits, DataType.FLOAT));
            compile();
        }
    }
}
