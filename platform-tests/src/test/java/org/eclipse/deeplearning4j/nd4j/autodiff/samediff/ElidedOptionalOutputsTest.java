/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0141 elided optional outputs on every lane. {@code dot_product_attention_v2}'s outputs 1 and 2 (the softmax
 * weights and the logits) are marked optional by {@code DynamicShapePlanCompiler} when nothing consumes or requests
 * them (inference, flash path, no dropout), and the plan elides them -- binds the payload-less
 * {@code ARRAY_ELIDED_OUTPUT} placeholder, which no lane writes and no compiled boundary exposes -- exactly when
 * {@code kernelspec::planOutputElided} holds: the mask AND the operands' shapes (a non-empty query or value mask, or
 * an active KV-cache write, keeps them live).
 *
 * <p>Each case holds the lane to native on every output it returns, including the aux outputs that
 * {@code KernelSpecLaneRowParityTest} never fetches, under the declared parity contract: bit-exact when the lane's
 * contraction order owes native its bits ({@link ContractionUlp#oweBits}) and its {@code exp} is native's (declared
 * share 0), otherwise the shared bounds with the lane's declared {@code exp} share: {@link
 * MatmulContractionBound#attentionBound} for the output, {@link MatmulContractionBound#attentionWeightsBound} (scaled
 * by native's stored weights, with its MIN_NORMAL floor) for the weights, and the logits' own contraction bound
 * ({@link MatmulContractionBound#bound}, {@code alpha Q K^T} over {@code K = headDim}) for the logits. It reads the aux slots back through the plan handle: an
 * elided slot reads as nothing ({@link DspHandle#getSlotOutput(int)} returns {@code null} for its zero-length
 * placeholder), a live one as the values native computes.
 * <ul>
 *   <li>requested later: call 1 requests only the attention output (aux elided), call 2 requests all three; the
 *       requested output set keys the plan, so call 2 reaches a plan whose aux outputs are live and match native;</li>
 *   <li>non-empty masks: the aux outputs stay live, and every requested output matches;</li>
 *   <li>mask flip: the same plan run with empty masks, then non-empty masks, then empty again lands each time on the
 *       variant its operands decide -- elided, live (its aux slots match native's masked aux), elided.</li>
 * </ul>
 */
class ElidedOptionalOutputsTest {
    private static final String ROW = "dot_product_attention_v2";
    private static final DataType[] FLOATS = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
    private static final long BATCH = 2;
    private static final long SEQ_Q = 4;
    private static final long SEQ_K = 6;
    private static final long DIM = 8;
    private static final double SCALE = 1.0 / Math.sqrt(DIM);

    static Stream<Arguments> cases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType dtype : FLOATS) cases.add(Arguments.of(lane, dtype));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/requested-later/{1}")
    @MethodSource("cases")
    void auxRequestedAfterAnElidedCallMatchesNative(LaneUnderTest lane, DataType dtype) {
        assumeLaneRuns(lane, dtype);
        final Operands operands = Operands.of(dtype, false);
        final INDArray[] expected = nativeOutputs(operands);
        final String context = lane + "/requested-later/" + dtype;
        inLane(lane, dtype, (graph) -> {
            final Map<String, INDArray> first =
                    lane.executeInLane(graph.sd, graph.run(operands, graph.out), context + " call 1");
            assertOutputMatches(lane, dtype, operands, 0, context + " call 1 output 0", expected[0],
                    first.get(graph.out));
            assertAuxElided(graph, context + " call 1");

            final Map<String, INDArray> second = lane.executeInLane(graph.sd,
                    graph.run(operands, graph.out, graph.weights, graph.logits), context + " call 2");
            final String[] names = {graph.out, graph.weights, graph.logits};
            for (int i = 0; i < names.length; ++i)
                assertOutputMatches(lane, dtype, operands, i, context + " call 2 output " + i, expected[i],
                        second.get(names[i]));
            lane.assertEmittedInLane(graph.sd.dsp(), ROW, DspDiagnostics.getJsonReport(), context);
        });
    }

    @ParameterizedTest(name = "{0}/non-empty-mask/{1}")
    @MethodSource("cases")
    void nonEmptyMaskKeepsAuxLiveAndMatchesNative(LaneUnderTest lane, DataType dtype) {
        assumeLaneRuns(lane, dtype);
        final Operands operands = Operands.of(dtype, true);
        final INDArray[] expected = nativeOutputs(operands);
        final String context = lane + "/non-empty-mask/" + dtype;
        inLane(lane, dtype, (graph) -> {
            final Map<String, INDArray> outputs = lane.executeInLane(graph.sd,
                    graph.run(operands, graph.out, graph.weights, graph.logits), context);
            final String[] names = {graph.out, graph.weights, graph.logits};
            for (int i = 0; i < names.length; ++i)
                assertOutputMatches(lane, dtype, operands, i, context + " output " + i, expected[i],
                        outputs.get(names[i]));
            lane.assertEmittedInLane(graph.sd.dsp(), ROW, DspDiagnostics.getJsonReport(), context);
        });
    }

    @ParameterizedTest(name = "{0}/mask-flip/{1}")
    @MethodSource("cases")
    void maskFlipLandsOnTheVariantItsOperandsDecide(LaneUnderTest lane, DataType dtype) {
        assumeLaneRuns(lane, dtype);
        final Operands unmasked = Operands.of(dtype, false);
        final Operands masked = Operands.of(dtype, true);
        final INDArray[] expectedUnmasked = nativeOutputs(unmasked);
        final INDArray[] expectedMasked = nativeOutputs(masked);
        final String context = lane + "/mask-flip/" + dtype;
        inLane(lane, dtype, (graph) -> {
            // Empty masks: the aux outputs are elided.
            final Map<String, INDArray> first =
                    lane.executeInLane(graph.sd, graph.run(unmasked, graph.out), context + " empty masks");
            assertOutputMatches(lane, dtype, unmasked, 0, context + " empty masks output 0", expectedUnmasked[0],
                    first.get(graph.out));
            assertAuxElided(graph, context + " empty masks");

            // Non-empty masks on the SAME plan (same requested output): the operands' shapes change, so the call
            // lands on another variant whose aux outputs are live -- not on the elided variant's artifact. No segment
            // is invalidated here, so the variant is the operands' doing, never a forced recompile's.
            final DspHandle handle = graph.sd.dsp();
            final Map<String, INDArray> second = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    graph.run(masked, graph.out), context + " non-empty masks");
            assertOutputMatches(lane, dtype, masked, 0, context + " non-empty masks output 0", expectedMasked[0],
                    second.get(graph.out));
            lane.assertOpSegmentCompiledByLane(handle, ROW, context + " non-empty masks");
            final String[] aux = {graph.weights, graph.logits};
            for (int i = 0; i < aux.length; ++i) {
                final INDArray live = auxSlot(graph, aux[i], context + " non-empty masks");
                assertNotNull(live, context + " non-empty masks: aux output " + (i + 1)
                        + " must be live (a non-empty mask keeps it), but its slot reads as the elided placeholder");
                assertOutputMatches(lane, dtype, masked, i + 1, context + " non-empty masks aux output " + (i + 1),
                        expectedMasked[i + 1], live);
            }

            // Empty masks again: back on the elided variant.
            final Map<String, INDArray> third = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    graph.run(unmasked, graph.out), context + " empty masks again");
            assertOutputMatches(lane, dtype, unmasked, 0, context + " empty masks again output 0",
                    expectedUnmasked[0], third.get(graph.out));
            assertAuxElided(graph, context + " empty masks again");
        });
    }

    // ---- the parity contract ---------------------------------------------------------------------------------

    /**
     * Output {@code output} of the row (0 attention, 1 softmax weights, 2 logits) held to the lane's declared parity
     * with native. Bit-exact when the lane's contraction order and native's both fold in the framework's own order and
     * the lane's {@code exp} is native's (declared share 0); otherwise the central attention envelope over the operands
     * the call was fed, each operand as {@code [B, 1, T, D]} (one head), with the lane's declared {@code exp} share: the
     * same shared helpers DerivedDelegationHelperParityTest's dot_product_attention_v2 cell holds its helper pair to. A
     * masked key is {@code -inf} in the logits and {@code 0} in the weights on both sides, which the envelope's exact
     * special-value rule holds.
     */
    private static void assertOutputMatches(LaneUnderTest lane, DataType dtype, Operands o, int output, String context,
                                            INDArray expected, INDArray actual) {
        final double expUlp = MatmulContractionBound.vendorExpUlp(lane, ROW, dtype);
        final String report = ContractionUlp.inventoryReport();
        final boolean owesBits = expUlp == 0.0 && ContractionUlp.oweBits(
                ContractionUlp.engineOrder(lane.coverageEngineName, report), ContractionUlp.nativeOrder(dtype, report));
        if (owesBits) {
            KernelCatalogComparison.assertBitExact(context, expected, actual);
            return;
        }
        final double u = MatmulContractionBound.unitRoundoff(dtype);
        final INDArray query = oneHead(o.queries);
        final INDArray key = oneHead(o.keys);
        final INDArray bound;
        if (output == 0) {
            bound = MatmulContractionBound.attentionBound(query, key, oneHead(o.values), null, SCALE, u, expUlp)
                    .reshape('c', BATCH, SEQ_Q, DIM);
        } else if (output == 1) {
            bound = MatmulContractionBound.attentionWeightsBound(query, key, null, SCALE, u, expUlp,
                    expected.reshape('c', BATCH, 1, SEQ_Q, SEQ_K)).reshape('c', BATCH, SEQ_Q, SEQ_K);
        } else {
            bound = MatmulContractionBound.bound(o.queries, o.keys, false, true, false, SCALE, u);
        }
        MatmulContractionBound.assertWithin(context + " [" + lane.coverageEngineName + " attention envelope]",
                expected, actual, bound);
    }

    /** {@code [B, T, D]} as {@code [B, 1, T, D]}: the one-head layout of the attention bounds. */
    private static INDArray oneHead(INDArray x) {
        return x.reshape('c', x.size(0), 1, x.size(1), x.size(2));
    }

    // ---- operands, native reference, graph -------------------------------------------------------------------

    /** Deterministic operand values of both signs, small enough that every float storage holds them exactly. */
    private static INDArray tensor(DataType dtype, int seed, long... shape) {
        long length = 1;
        for (long extent : shape) length *= extent;
        final double[] values = new double[(int) length];
        for (int i = 0; i < values.length; ++i) values[i] = (((i + seed) * 7) % 13 - 6) * 0.125;
        return Nd4j.createFromArray(values).castTo(dtype).reshape(shape);
    }

    /** The op's operands: queries, keys, values and the two masks -- empty ones, or real masks with zeros. */
    private static final class Operands {
        final INDArray queries;
        final INDArray keys;
        final INDArray values;
        final INDArray queryMask;
        final INDArray valueMask;

        private Operands(INDArray queries, INDArray keys, INDArray values, INDArray queryMask, INDArray valueMask) {
            this.queries = queries;
            this.keys = keys;
            this.values = values;
            this.queryMask = queryMask;
            this.valueMask = valueMask;
        }

        static Operands of(DataType dtype, boolean masked) {
            final INDArray queries = tensor(dtype, 0, BATCH, SEQ_Q, DIM);
            final INDArray keys = tensor(dtype, 3, BATCH, SEQ_K, DIM);
            final INDArray values = tensor(dtype, 5, BATCH, SEQ_K, DIM);
            if (!masked) return new Operands(queries, keys, values, Nd4j.empty(dtype), Nd4j.empty(dtype));
            final INDArray queryMask = Nd4j.ones(dtype, BATCH, SEQ_Q);
            queryMask.putScalar(new long[] {1, SEQ_Q - 1}, 0.0);
            final INDArray valueMask = Nd4j.ones(dtype, BATCH, SEQ_K);
            valueMask.putScalar(new long[] {0, SEQ_K - 1}, 0.0);
            valueMask.putScalar(new long[] {1, 0}, 0.0);
            return new Operands(queries, keys, values, queryMask, valueMask);
        }
    }

    /** All three outputs natively with the platform helpers off; eager execution materializes every output. */
    private static INDArray[] nativeOutputs(Operands o) {
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            final DotProductAttentionV2 op = new DotProductAttentionV2(o.queries, o.values, o.keys, o.queryMask,
                    o.valueMask, SCALE, 0.0, false, false);
            final INDArray[] outputs = Nd4j.exec(op);
            final INDArray[] copies = new INDArray[outputs.length];
            for (int i = 0; i < outputs.length; ++i) copies[i] = outputs[i].dup();
            return copies;
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
    }

    /** A one-op graph over placeholder operands; the masks are shapeless so empty and real masks both feed it. */
    private static final class Graph {
        final SameDiff sd;
        final String out;
        final String weights;
        final String logits;

        Graph(SameDiff sd, DataType dtype) {
            this.sd = sd;
            final SDVariable queries = sd.placeHolder("queries", dtype, BATCH, SEQ_Q, DIM);
            final SDVariable keys = sd.placeHolder("keys", dtype, BATCH, SEQ_K, DIM);
            final SDVariable values = sd.placeHolder("values", dtype, BATCH, SEQ_K, DIM);
            final SDVariable queryMask = sd.placeHolder("queryMask", dtype);
            final SDVariable valueMask = sd.placeHolder("valueMask", dtype);
            final SDVariable[] outputs = new DotProductAttentionV2(sd, queries, values, keys, queryMask, valueMask,
                    null, null, null, null, SCALE, 0.0, false, false).outputVariables();
            assertTrue(outputs.length == 3, "dot_product_attention_v2 without dropout declares 3 outputs, got "
                    + outputs.length);
            this.out = outputs[0].name();
            this.weights = outputs[1].name();
            this.logits = outputs[2].name();
        }

        Supplier<Map<String, INDArray>> run(Operands o, String... names) {
            final Map<String, INDArray> feeds = new LinkedHashMap<>();
            feeds.put("queries", o.queries);
            feeds.put("keys", o.keys);
            feeds.put("values", o.values);
            feeds.put("queryMask", o.queryMask);
            feeds.put("valueMask", o.valueMask);
            return () -> {
                final Map<String, INDArray> produced = sd.output(feeds, names);
                final Map<String, INDArray> copies = new LinkedHashMap<>();
                for (String name : names) copies.put(name, produced.get(name).dup());
                return copies;
            };
        }
    }

    private interface GraphBody {
        void run(Graph graph);
    }

    private static void inLane(LaneUnderTest lane, DataType dtype, GraphBody body) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final int previousLevel = Nd4j.getNativeOps().dspDiagGetLevel();
        final Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create(); DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                        | DspDiagnostics.SHAPE | DspDiagnostics.GRAPH_REPLAY)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(Math.max(previousLevel, DspDiagnostics.LEVEL_DETAILED));
            final Graph graph = new Graph(sd, dtype);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            body.run(graph);
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void assumeLaneRuns(LaneUnderTest lane, DataType dtype) {
        lane.requireRunnable();
        final String refusal = lane.executionRefusal();
        assumeTrue(refusal == null, lane + ": " + refusal);
        assumeTrue(lane.takes(ROW, dtype), lane + " does not take " + ROW + " at " + dtype + ": "
                + lane.coverageCause(ROW, dtype));
    }

    /** The plan's copy of an aux output's slot: {@code null} when the slot holds the elided placeholder. */
    private static INDArray auxSlot(Graph graph, String name, String context) {
        final DspHandle handle = graph.sd.dsp();
        final int slot = handle.slotIndexForVariable(name);
        assertTrue(slot >= 0, context + ": the plan holds no slot for " + name);
        return handle.getSlotOutput(slot);
    }

    private static void assertAuxElided(Graph graph, String context) {
        final String[] aux = {graph.weights, graph.logits};
        for (int i = 0; i < aux.length; ++i)
            assertNull(auxSlot(graph, aux[i], context), context + ": aux output " + (i + 1)
                    + " is neither consumed nor requested and the masks are empty, so the plan must elide it "
                    + "(its slot must hold the payload-less placeholder), but the slot holds a materialized array");
    }
}
