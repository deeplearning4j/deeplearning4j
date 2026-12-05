/*
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SpeculativeVerify;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * speculative_verify's draft ids on the compiled lanes. The op admits ids of ANY rank holding exactly K elements
 * (speculative_decoding.h: {@code lengthOf() == K}), read flat in C order. The KernelSpec contract
 * (TokenSamplerContract.cpp) used to require {@code dim0 == K} instead and the emission took K from the ids'
 * leading extent: [1, K] ids were declined, a scalar id with K = 1 threw std::out_of_range at emission, and
 * [K, m] ids (which the op rejects) were admitted. Now the contract is the op's own rule and K comes from
 * targetProbs [1, K+1, V].
 *
 * <p>Every lane whose CENTRAL coverage census takes the row runs here under the EXCLUSIVE pin: an admitted shape
 * must run IN the lane (its segment owned by the lane) and equal eager exactly; the rejected shape must fail closed
 * on every call, never return a result.</p>
 */
@Tag("dsp")
class SpeculativeVerifyIdsShapeLaneParityTest {
    private static final String ROW = "speculative_verify";
    private static final int V = 7;
    /** A positive resolved step root (the op and the contract both require rootSeed > 0). */
    private static final long ROOT = 0x2D4F61A35B7CL;

    /** Every available lane whose census takes speculative_verify at FLOAT targetProbs. */
    static List<LaneUnderTest> takingLanes() {
        List<LaneUnderTest> lanes = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values()) {
            if (!lane.available() || lane.coverageEngineName == null) continue;
            if (lane.takes(ROW, DataType.FLOAT)) lanes.add(lane);
        }
        assertTrue(!lanes.isEmpty(), "No available lane admits " + ROW + " (CENTRAL_TYPED_ADMISSION) at FLOAT");
        return lanes;
    }

    /** The ids shapes the op admits: K elements, any rank. {name, K, ids shape}. */
    static Stream<Arguments> admittedShapes() {
        long[][] shapes = {{3}, {1, 3}, {3, 1}, {1, 1, 3}, {}};
        int[] ks = {3, 3, 3, 3, 1};
        String[] names = {"[K]", "[1,K]", "[K,1]", "[1,1,K]", "scalar K=1"};
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : takingLanes())
            for (int i = 0; i < shapes.length; i++) out.add(Arguments.of(lane, names[i], ks[i], shapes[i]));
        return out.stream();
    }

    static Stream<LaneUnderTest> lanes() {
        return takingLanes().stream();
    }

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("admittedShapes")
    void idsOfAnyRankHoldingKElementsRunInTheLaneAndMatchEager(LaneUnderTest lane, String name, int k,
                                                               long[] idsShape) {
        lane.requireRunnable();
        String context = lane + "/" + name;
        INDArray target = targetRows(k);
        INDArray ids = draftIds(k, idsShape);
        INDArray[] eager = Nd4j.exec(new SpeculativeVerify(target, ids, ROOT, SpeculativeVerify.DEFAULT_ROW_BASE));

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope ignored =
                     DspDiagnostics.scope(DspDiagnostics.COMPILE | lane.proofDiagnosticCategories())) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            String[] outs = build(sd, target, ids, lane);
            Map<String, INDArray> feeds = feeds(target, ids);
            Supplier<Map<String, INDArray>> call = () -> copy(sd.output(feeds, outs), outs);
            Map<String, INDArray> laneResult = lane.executeInLane(sd, call, context);
            lane.assertOpSegmentCompiledByLane(sd.dsp(), ROW, context);
            INDArray tokens = laneResult.get(outs[0]);
            INDArray accepted = laneResult.get(outs[1]);
            assertEquals(DataType.INT64, tokens.dataType(), context + ": tokens dtype");
            assertArrayEquals(eager[0].shape(), tokens.shape(), context + ": tokens shape");
            assertArrayEquals(eager[0].dup().data().asLong(), tokens.dup().data().asLong(), context + ": tokens");
            assertEquals(eager[1].getLong(0), accepted.getLong(0), context + ": accepted");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            restoreEnvironment.run();
        }
    }

    /**
     * [K, 2] ids lead with K but hold 2K: the op rejects them, so every pinned call fails closed. Before the contract
     * followed the op's rule the lane admitted this shape with K read from its leading extent.
     */
    @ParameterizedTest(name = "{0}/[K,m] fails closed")
    @MethodSource("lanes")
    void idsLeadingWithKButHoldingMoreFailClosedOnEveryCall(LaneUnderTest lane) {
        lane.requireRunnable();
        String context = lane + "/[K,2]";
        final int k = 3;
        INDArray target = targetRows(k);
        INDArray ids = draftIds(2 * k, new long[] {k, 2});
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(new SpeculativeVerify(target, ids, ROOT, SpeculativeVerify.DEFAULT_ROW_BASE)),
                context + ": eager takes exactly K ids");

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope ignored =
                     DspDiagnostics.scope(DspDiagnostics.COMPILE | lane.proofDiagnosticCategories())) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            String[] outs = build(sd, target, ids, lane);
            Map<String, INDArray> feeds = feeds(target, ids);
            try (LaneUnderTest.LanePin pin = lane.pinBeforeFirstCompile(sd, context)) {
                for (int attempt = 0; attempt < 3; attempt++) {
                    assertThrows(Throwable.class, () -> sd.output(feeds, outs),
                            context + ": call " + attempt + " returned a result for ids the op rejects");
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            restoreEnvironment.run();
        }
    }

    // ---------------------------------------------------------------------------------------

    private static String[] build(SameDiff sd, INDArray target, INDArray ids, LaneUnderTest lane) {
        SDVariable t = sd.placeHolder("target", DataType.FLOAT, target.shape());
        SDVariable d = sd.placeHolder("ids", DataType.INT64, ids.shape());
        SDVariable[] outputs = new SpeculativeVerify(sd, t, d, ROOT, SpeculativeVerify.DEFAULT_ROW_BASE).outputVariables();
        String[] names = {outputs[0].name(), outputs[1].name()};
        sd.setOutputs(names);
        sd.setGraphExecutionMode(lane.mode);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        return names;
    }

    private static Map<String, INDArray> feeds(INDArray target, INDArray ids) {
        Map<String, INDArray> feeds = new HashMap<>();
        feeds.put("target", target);
        feeds.put("ids", ids);
        return feeds;
    }

    private static Map<String, INDArray> copy(Map<String, INDArray> result, String[] names) {
        Map<String, INDArray> out = new HashMap<>();
        for (String name : names) out.put(name, result.get(name).dup());
        return out;
    }

    /** [1, k+1, V] FLOAT rows, each a normalized distribution with some zero-mass columns. */
    private static INDArray targetRows(int k) {
        float[] flat = new float[(k + 1) * V];
        for (int r = 0; r <= k; r++) {
            float sum = 0.0f;
            for (int v = 0; v < V; v++) {
                flat[r * V + v] = (r + v) % 3 == 0 ? 0.0f : 1.0f + (r * 5 + v) % 4;
                sum += flat[r * V + v];
            }
            for (int v = 0; v < V; v++) flat[r * V + v] /= sum;
        }
        return Nd4j.create(flat, new long[] {1, k + 1, V}, DataType.FLOAT);
    }

    /** {@code count} INT64 ids below V, reshaped to {@code shape} (empty = a scalar). */
    private static INDArray draftIds(int count, long[] shape) {
        long[] ids = new long[count];
        for (int i = 0; i < count; i++) ids[i] = (2L * i + 1) % V;
        return shape.length == 0 ? Nd4j.scalar(ids[0]) : Nd4j.createFromArray(ids).reshape(shape);
    }
}
