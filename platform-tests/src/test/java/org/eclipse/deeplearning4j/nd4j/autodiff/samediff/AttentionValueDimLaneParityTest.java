/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * Licensed under the Apache License, Version 2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Named;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assumptions.assumeTrue;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.KvWindowAdmissionTest.expectedRefusal;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.KvWindowAdmissionTest.refusalMessage;

/** Independent QK/V widths, with the live lane coverage contract proving execution or admission refusal. */
class AttentionValueDimLaneParityTest {
    private static final List<String> ROWS = Arrays.asList("dot_product_attention", "dot_product_attention_bp",
            "dot_product_attention_v2", "dot_product_attention_v2_bp", "flash_attention", "flash_attention_bp",
            "grouped_query_attention", "grouped_query_attention_bp", "onnx_multi_head_attention");
    private static final List<DataType> DTYPES = Arrays.asList(DataType.FLOAT, DataType.DOUBLE,
            DataType.HALF, DataType.BFLOAT16);

    static Stream<Arguments> independentWidthCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (String row : ROWS)
                for (DataType dtype : DTYPES)
                    for (int rank : new int[] {3, 4})
                        for (int valueDim : new int[] {2, 5})
                            for (int queryRows : new int[] {1, 3})
                                for (boolean causal : new boolean[] {false, true})
                                    cases.add(Arguments.of(lane, row, dtype, rank, valueDim, queryRows, causal, false));
        // K and V may arrive with their head axes packed independently beside rank-four Q.
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (String row : Arrays.asList("dot_product_attention_v2", "dot_product_attention_v2_bp"))
                for (DataType dtype : DTYPES)
                    cases.add(Arguments.of(lane, row, dtype, 4, 5, 1, false, true));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/{1}/{2}/rank={3}/Dv={4}/Sq={5}/causal={6}/packed={7}")
    @MethodSource("independentWidthCases")
    void independentValueWidthMatchesNative(LaneUnderTest lane, String row, DataType dtype, int rank,
                                           int valueDim, int queryRows, boolean causal, boolean packed) throws Exception {
        lane.requireRunnable();
        try (Sample sample = attentionSample(row, dtype, rank, valueDim, queryRows, causal, packed, 5)) {
            assertNativeLane(lane, sample);
        }
    }

    static Stream<Arguments> softmaxTileCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (String row : Arrays.asList("flash_attention", "grouped_query_attention"))
                for (DataType dtype : DTYPES)
                    for (int valueDim : new int[] {2, 5})
                        cases.add(Arguments.of(lane, row, dtype, valueDim));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/{1}/{2}/Dv={3}/late-max")
    @MethodSource("softmaxTileCases")
    void valueAccumulatorsRescaleAcrossKeyTiles(LaneUnderTest lane, String row, DataType dtype,
                                               int valueDim) throws Exception {
        lane.requireRunnable();
        try (Sample sample = attentionSample(row, dtype, 4, valueDim, 1, false, false, 259)) {
            sample.requireEmission = requiresDeviceBlockEmission(lane, sample.row, dtype, 1);
            sample.inputs.get(0).assign(0.3);
            INDArray key = sample.inputs.get(1);
            key.assign(0.05);
            sample.inputs.get(2).assign(0.2);
            // The second 256-key tile raises the maximum, forcing every V accumulator to rescale.
            for (int batch = 0; batch < 2; batch++)
                for (int head = 0; head < key.size(2); head++)
                    for (int feature = 0; feature < 3; feature++)
                        key.putScalar(new long[] {batch, 258, head, feature}, 1.5);
            assertNativeLane(lane, sample);
        }
    }

    @ParameterizedTest(name = "{0}/{1}/{2}/Dv={3}/auto-scale")
    @MethodSource("softmaxTileCases")
    void automaticScaleKeepsNativeAccumulatorPrecision(LaneUnderTest lane, String row, DataType dtype,
                                                       int valueDim) throws Exception {
        lane.requireRunnable();
        try (Sample sample = attentionSample(row, dtype, 4, valueDim, 1, false, false, 5)) {
            sample.tArgs = new double[] {0.0};
            assertNativeLane(lane, sample);
        }
    }

    static Stream<Arguments> projectedLayoutCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType dtype : DTYPES)
                for (boolean backward : new boolean[] {false, true})
                    for (int valueDim : new int[] {2, 5})
                        cases.add(Arguments.of(lane, dtype, backward, valueDim));
        return cases.stream();
    }

    /** B=2, H=2 and Dqk=3 distinguish GEMM's flat captured layout from its permuted consumer view. */
    @ParameterizedTest(name = "{0}/{1}/backward={2}/Dv={3}")
    @MethodSource("projectedLayoutCases")
    void projectedGemmPresentationsMatchNativeAcrossBatches(LaneUnderTest lane, DataType dtype,
                                                           boolean backward, int valueDim) throws Exception {
        lane.requireRunnable();
        try (Sample sample = new Sample("multi_head_dot_product_attention" + (backward ? "_bp" : ""), dtype)) {
            sample.iArgs = backward ? new long[] {1} : new long[] {1, 0};
            sample.add(2, 4, 3); sample.add(2, 4, 5); sample.add(2, 4, 5);
            sample.add(2, 3, 4); sample.add(2, 3, 4); sample.add(2, valueDim, 4);
            sample.add(2L * valueDim, 6);
            if (backward) {
                sample.add(2, 6, 3);
                for (int i = 0; i < 7; i++) sample.outputs.add(sample.inputs.get(i).shape());
            } else sample.outputs.add(new long[] {2, 6, 3});
            assertNativeLane(lane, sample);
        }
    }

    static Stream<Arguments> scoresLogitsCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType dtype : DTYPES)
                for (boolean causal : new boolean[] {false, true})
                    cases.add(Arguments.of(lane, dtype, causal));
        return cases.stream();
    }

    /**
     * dot_product_attention_v2's attentionScores (output 1) and attentionLogits (output 2),
     * requested on every DSP lane and compared against plain native (DSP disabled) execution --
     * unlike {@link #independentWidthCases()}'s own v2 cases, which force {@code onlyPrimary}
     * because output 1/2 used to decline the whole op outright (AttentionContract.cpp's
     * scoresSlot/logitsSlot routing). A lane that cannot yet materialize them must still decline
     * cleanly (asserted by {@link #assertTupleReceipt}'s existing refusal path); a lane that
     * compiles the op must match native on all three outputs ({@link #compare}: bit for bit, or within the bound its
     * engine declares for the row).
     */
    @ParameterizedTest(name = "{0}/dot_product_attention_v2/{1}/causal={2}/scores+logits")
    @MethodSource("scoresLogitsCases")
    void attentionScoresLogitsMatchNativeAcrossLanes(LaneUnderTest lane, DataType dtype,
                                                     boolean causal) throws Exception {
        lane.requireRunnable();
        try (Sample sample = attentionSample("dot_product_attention_v2", dtype, 4, 5, 1, causal, false, 5)) {
            sample.onlyPrimary = false;
            assertNativeLane(lane, sample);
        }
    }

    static Stream<Arguments> kvCacheDecodeCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType dtype : DTYPES)
                cases.add(Arguments.of(Named.of(lane.name(), lane), Named.of(dtype.name(), dtype)));
        return cases.stream();
    }

    /**
     * dot_product_attention_v2's in-place KV cache (keyCache=input 5, valueCache=input 6,
     * cachePosition=input 7, INT64 scalar; cache layout [B, cacheMaxSeq, kvHeads, headDim]):
     * every decode step writes the current K/V into the cache at {@code position} before
     * attending causally, keys bounded by {@code min(position + curSeq, cacheMaxSeq)}
     * (kv_scatter.cpp kvInPlaceWriteBSHD_, FlashAttentionHelper.cpp). A GQA (qHeads=4,
     * kvHeads=2) decode loop of curSeq=1 steps, {@code position = 0, 1, ..., cacheMaxSeq-1}
     * (the last step reaches {@code position + curSeq == cacheMaxSeq}), is compared at every
     * step, bit-exactly, against a separate native SLOT_BY_SLOT {@link SameDiff} instance fed
     * the identical Q/K/V: the primary output and the full keyCache/valueCache contents, at
     * logical coordinates ({@link Shape#ind2subC}) since orders may differ across lanes. The
     * lane must either compile and execute the row (then match bit-exactly) or cleanly decline
     * (the same admission-receipt contract {@link #assertTupleReceipt} already proves for
     * single-shot cases).
     */
    @ParameterizedTest(name = "{0}/dot_product_attention_v2/kvCache/{1}")
    @MethodSource("kvCacheDecodeCases")
    void inPlaceKvCacheDecodeMatchesNativeAcrossLanes(LaneUnderTest lane, DataType dtype) throws Exception {
        kvCacheDecodeMatchesNative(lane, dtype, true, DataType.LONG);
    }

    /** Every integer cache-position storage native takes (kv_window.h isIntegerScalarType). */
    private static final DataType[] CACHE_POSITION_TYPES = {DataType.BYTE, DataType.UBYTE, DataType.SHORT,
            DataType.UINT16, DataType.INT, DataType.UINT32, DataType.LONG, DataType.UINT64};

    static Stream<Arguments> kvCachePositionTypeCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType positionType : CACHE_POSITION_TYPES)
                cases.add(Arguments.of(Named.of(lane.name(), lane), Named.of(positionType.name(), positionType)));
        return cases.stream();
    }

    /**
     * The causal decode loop above with the cache position held in each integer storage native takes. Native reads
     * any of them as INT64; a compiled lane WIDENs it into its INT64 index region (the INPUT_GATHERs of the key
     * exclusion and the cache-write graphs, the whole-tensor position grid) or declines the WIDEN: it never rejects
     * the row for the position's width alone, and an executed lane matches native bit-exactly.
     */
    @ParameterizedTest(name = "{0}/dot_product_attention_v2/kvCache/position/{1}")
    @MethodSource("kvCachePositionTypeCases")
    void inPlaceKvCacheDecodeTakesEveryIntegerPosition(LaneUnderTest lane, DataType positionType) throws Exception {
        kvCacheDecodeMatchesNative(lane, DataType.FLOAT, true, positionType);
    }

    /**
     * The same decode loop WITHOUT the causal mask (a call with an in-place cache is admitted without one only when
     * it carries an attention bias, here an all-zero one) over caches whose rows past the written prefix hold
     * NONZERO stale values. Native caps every in-place call at the written prefix
     * {@code min(position + curSeq, cacheMaxSeq)} whether or not it is causal (FlashAttentionHelper.cpp:172-175,
     * :264-267, :325-329), and never leaves the rows past it to the bias: a lane that attended the whole cache would
     * mix the stale rows into the softmax and differ at O(1), not at a ULP. The causal loop above cannot show it
     * (its diagonal already excludes every later key and its stale rows are zero).
     */
    @ParameterizedTest(name = "{0}/dot_product_attention_v2/kvCache/nonCausal/{1}")
    @MethodSource("kvCacheDecodeCases")
    void inPlaceNonCausalKvCacheDecodeAttendsOnlyTheWrittenPrefix(LaneUnderTest lane, DataType dtype)
            throws Exception {
        kvCacheDecodeMatchesNative(lane, dtype, false, DataType.LONG);
    }

    /**
     * One more call on the pinned lane, its one-row window starting at the end of the cache: native's whole-window rule
     * (kvInPlaceWriteBSHD, helpers/kv_window.h) refuses it, writes nothing and names the writer. The position is written
     * by a device op, so on a device backend its host copy is stale and the compiled kernel claims the kernel status
     * record; on CPU it is host-actual and the plan's guard refuses at the call. Either way the text is the writer's and
     * both caches are untouched; the next op is green and the lane's feeds get their position back.
     */
    private static void assertWindowPastTheCacheIsRefused(SameDiff laneSd, Map<String, INDArray> laneFeeds,
                                                          INDArray laneKeyCache, INDArray laneValueCache,
                                                          int cacheMaxSeq, String context) {
        final INDArray position = laneFeeds.get("position");
        final INDArray pastTheCache = Nd4j.scalar(DataType.LONG, 0L);
        pastTheCache.addi(cacheMaxSeq);
        final INDArray keysBefore = laneKeyCache.dup();
        final INDArray valuesBefore = laneValueCache.dup();
        laneFeeds.put("position", pastTheCache);
        final String refusedContext = context + "/window past the cache";
        try {
            final String surfaced = refusalMessage(refusedContext, Nd4j.getEnvironment().isCPU(),
                    () -> laneSd.output(laneFeeds, "out").values().forEach(INDArray::close));
            final String expected = expectedRefusal("kvInPlaceWriteBSHD", cacheMaxSeq, cacheMaxSeq - 1);
            assertTrue(surfaced.contains(expected),
                    refusedContext + ": expected \"" + expected + "\" in \"" + surfaced + "\"");
            assertBitExact(keysBefore, laneKeyCache, refusedContext + "/keyCache untouched");
            assertBitExact(valuesBefore, laneValueCache, refusedContext + "/valueCache untouched");
        } finally {
            laneFeeds.put("position", position);
        }
    }

    private static void fillStaleCacheRows(INDArray cache, double phase) {
        for (long i = 0; i < cache.length(); i++) cache.putScalar(i, Math.cos(0.43 * i + phase) * 0.7 + 0.2);
    }

    private static void kvCacheDecodeMatchesNative(LaneUnderTest lane, DataType dtype, boolean causal,
                                                   DataType positionType) throws Exception {
        lane.requireRunnable();
        final int batch = 1, qHeads = 4, kvHeads = 2, headDim = 8, cacheMaxSeq = 8;
        String row = "dot_product_attention_v2";
        String context = lane + "/" + row + "/kvCache/" + (causal ? "" : "nonCausal/") + dtype
                + (positionType == DataType.LONG ? "" : "/position/" + positionType);
        String prefix = "COVERAGE " + lane.coverageEngineName + " " + row + " "
                + LaneUnderTest.coverageDtypeCode(dtype) + " ";
        String catalogLine = Arrays.stream(Nd4j.getNativeOps().kernelSpecRowSweepReport(row).split("\\n"))
                .filter(line -> line.startsWith(prefix)).findFirst().orElse("");
        assumeTrue(!catalogLine.isEmpty(), lane + ": this build registers no " + row + "/" + dtype + " cell");
        boolean deviceOnly = Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN ||
                Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.TPU;
        if (deviceOnly && "DECLINE".equals(lane.coverageVerdict(row, dtype))) {
            String[] refusal = catalogLine.substring(prefix.length()).split("\\s+", 3);
            assertEquals(3, refusal.length, catalogLine + ": verdict, cause and explanation are required");
            assertAdmissionReason(refusal[2], context);
            return;
        }

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Runnable restoreEnvironment = lane.applyEnvironment();
        double scale = 1.0 / Math.sqrt(headDim);
        try (DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                        | DspDiagnostics.SEGMENT | lane.proofDiagnosticCategories());
             SameDiff nativeSd = SameDiff.create();
             SameDiff laneSd = SameDiff.create();
             INDArray nativeKeyCache = Nd4j.zeros(dtype, batch, cacheMaxSeq, kvHeads, headDim);
             INDArray nativeValueCache = Nd4j.zeros(dtype, batch, cacheMaxSeq, kvHeads, headDim);
             INDArray laneKeyCache = Nd4j.zeros(dtype, batch, cacheMaxSeq, kvHeads, headDim);
             INDArray laneValueCache = Nd4j.zeros(dtype, batch, cacheMaxSeq, kvHeads, headDim);
             INDArray q = Nd4j.create(dtype, batch, 1, qHeads, headDim);
             INDArray k = Nd4j.create(dtype, batch, 1, kvHeads, headDim);
             INDArray v = Nd4j.create(dtype, batch, 1, kvHeads, headDim);
             INDArray position = Nd4j.scalar(positionType, 0);
             INDArray bias = Nd4j.zeros(dtype, 1, 1, 1, cacheMaxSeq);
             Sample receiptSample = new Sample(row, dtype)) {
            if (!causal) {
                // Stale rows past the written prefix: identical in the native and the lane caches.
                fillStaleCacheRows(nativeKeyCache, 0.11);
                fillStaleCacheRows(laneKeyCache, 0.11);
                fillStaleCacheRows(nativeValueCache, 0.59);
                fillStaleCacheRows(laneValueCache, 0.59);
            }

            SDVariable nativeQ = nativeSd.placeHolder("q", dtype, batch, 1, qHeads, headDim);
            SDVariable nativeK = nativeSd.placeHolder("k", dtype, batch, 1, kvHeads, headDim);
            SDVariable nativeV = nativeSd.placeHolder("v", dtype, batch, 1, kvHeads, headDim);
            SDVariable nativeKeys = nativeSd.placeHolder("keys", dtype, batch, cacheMaxSeq, kvHeads, headDim);
            SDVariable nativeValues = nativeSd.placeHolder("values", dtype, batch, cacheMaxSeq, kvHeads, headDim);
            SDVariable nativePosition = nativeSd.placeHolder("position", positionType);
            SDVariable nativeBias = causal ? null
                    : nativeSd.placeHolder("bias", dtype, 1, 1, 1, cacheMaxSeq);
            nativeSd.nn.dotProductAttentionV2("out", nativeQ, nativeV, nativeK, null, null,
                    nativeKeys, nativeValues, nativePosition, nativeBias, scale, 0.0, causal, false);
            nativeSd.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
            nativeSd.setDspAutoCompileEnabled(false);
            nativeSd.setDspNativeAutoCompileEnabled(false);

            SDVariable laneQ = laneSd.placeHolder("q", dtype, batch, 1, qHeads, headDim);
            SDVariable laneK = laneSd.placeHolder("k", dtype, batch, 1, kvHeads, headDim);
            SDVariable laneV = laneSd.placeHolder("v", dtype, batch, 1, kvHeads, headDim);
            SDVariable laneKeys = laneSd.placeHolder("keys", dtype, batch, cacheMaxSeq, kvHeads, headDim);
            SDVariable laneValues = laneSd.placeHolder("values", dtype, batch, cacheMaxSeq, kvHeads, headDim);
            SDVariable lanePosition = laneSd.placeHolder("position", positionType);
            SDVariable laneBias = causal ? null : laneSd.placeHolder("bias", dtype, 1, 1, 1, cacheMaxSeq);
            laneSd.nn.dotProductAttentionV2("out", laneQ, laneV, laneK, null, null,
                    laneKeys, laneValues, lanePosition, laneBias, scale, 0.0, causal, false);
            laneSd.setGraphExecutionMode(lane.mode);
            laneSd.setDspAutoCompileEnabled(true);
            laneSd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> nativeFeeds = new LinkedHashMap<>();
            nativeFeeds.put("q", q); nativeFeeds.put("k", k); nativeFeeds.put("v", v);
            nativeFeeds.put("keys", nativeKeyCache); nativeFeeds.put("values", nativeValueCache);
            nativeFeeds.put("position", position);
            if (!causal) nativeFeeds.put("bias", bias);
            Map<String, INDArray> laneFeeds = new LinkedHashMap<>();
            laneFeeds.put("q", q); laneFeeds.put("k", k); laneFeeds.put("v", v);
            laneFeeds.put("keys", laneKeyCache); laneFeeds.put("values", laneValueCache);
            laneFeeds.put("position", position);
            if (!causal) laneFeeds.put("bias", bias);

            List<String> refusals = new ArrayList<>();
            boolean lanePinned = false;
            DspDiagnostics.clear();
            // Pinned before the first, compiling call, by the central verdict (LaneUnderTest#pinForVerdict).
            LaneUnderTest.LanePin pin = lane.pinForVerdict(laneSd, row, dtype, context);
            try {
                Nd4j.getEnvironment().allowHelpers(false);
                for (int step = 0; step < cacheMaxSeq; step++) {
                    fillKvCacheStepInputs(q, k, v, step);
                    position.putScalar(0, (double) step);

                    InferenceSession.setDynamicShapePlanEnabled(false);
                    Map<String, INDArray> nativeResult = nativeSd.output(nativeFeeds, "out");

                    InferenceSession.setDynamicShapePlanEnabled(true);
                    Map<String, INDArray> laneResult;
                    if (!lanePinned) {
                        try {
                            laneResult = laneSd.output(laneFeeds, "out");
                        } catch (RuntimeException failure) {
                            String refusal = failedClosedRefusal(lane, failure);
                            if (refusal == null) throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey(row), context);
                            assertAdmissionReason(refusal, context);
                            return;
                        }
                        DspHandle handle = laneSd.dsp();
                        if (lane.segmentBackendName() != null)
                            DspPlanCompilation.requireSegmentBackend(handle, lane.segmentBackendName());
                        refusals.addAll(lane.selectForPlan(handle, context));
                        if (lane.strategy == LaneUnderTest.RanInLaneStrategy.FORCED_MODE_AUDIT
                                || lane.strategy == LaneUnderTest.RanInLaneStrategy.AUTO_MODE_TAGGED_AUDIT) {
                            refusals.addAll(auditRefusals(handle, row));
                            if (refusals.isEmpty() && !laneCompiledRow(lane, handle, row)) {
                                refusals.addAll(compileDecisionRefusals(lane, DspDiagnostics.getJsonReport()));
                            }
                        }
                        if (refusals.isEmpty()) {
                            laneResult = DspPlanCompilation.executeUntilLaneExecuted(handle,
                                    () -> laneSd.output(laneFeeds, "out"), context);
                        } else if (handle.frozenExecCount() == 0) {
                            laneResult = laneSd.output(laneFeeds, "out");
                        }
                        lanePinned = true;
                    } else {
                        laneResult = laneSd.output(laneFeeds, "out");
                    }

                    String stepContext = context + "/step=" + step + "/pos=" + step;
                    // The attention output holds two K-contractions (q.k and P.V) whose association a vendor
                    // lane (MLX's matmul, StableHLO's dot_general) does not take from native: it is held to the lane's
                    // declared bound where one exists and bit-exact otherwise, as every other lane comparison here is
                    // (ADR-0184 section 5). The caches are exact copies of the written rows: bit-exact always.
                    final ContractionUlp.Order laneOrder = ContractionUlp.engineOrder(lane.coverageEngineName,
                            ContractionUlp.inventoryReport());
                    if (refusals.isEmpty() && !ContractionUlp.oweBits(laneOrder, ContractionUlp.Order.FRAMEWORK)) {
                        int activeKeys = step + 1;
                        INDArray kPrefix = nativeKeyCache.get(NDArrayIndex.all(), NDArrayIndex.interval(0, activeKeys),
                                NDArrayIndex.all(), NDArrayIndex.all());
                        INDArray vPrefix = nativeValueCache.get(NDArrayIndex.all(), NDArrayIndex.interval(0, activeKeys),
                                NDArrayIndex.all(), NDArrayIndex.all());
                        INDArray bound = MatmulContractionBound.attentionBound(
                                bshdToHeadMajor(q), bshdToHeadMajor(kPrefix), bshdToHeadMajor(vPrefix), null, scale,
                                MatmulContractionBound.unitRoundoff(dtype),
                                MatmulContractionBound.vendorExpUlp(lane, row, dtype))
                                .permute(0, 2, 1, 3).dup('c');
                        MatmulContractionBound.assertWithin(stepContext + "/output",
                                nativeResult.get("out"), laneResult.get("out"), bound);
                    } else {
                        KernelCatalogComparison.assertLaneMatchesNative(lane, Collections.singletonList(row),
                                stepContext + "/output", nativeResult.get("out"), laneResult.get("out"));
                    }
                    assertBitExact(nativeKeyCache, laneKeyCache, stepContext + "/keyCache");
                    assertBitExact(nativeValueCache, laneValueCache, stepContext + "/valueCache");
                }
                assertTupleReceipt(lane, receiptSample, laneSd.dsp(), refusals, catalogLine, context);
                if (lanePinned && refusals.isEmpty() && causal && positionType == DataType.LONG)
                    assertWindowPastTheCacheIsRefused(laneSd, laneFeeds, laneKeyCache, laneValueCache, cacheMaxSeq,
                            context);
            } finally {
                pin.close();
                restoreEnvironment.run();
                Nd4j.getEnvironment().allowHelpers(previousHelpers);
                InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            }
        }
    }

    /** Small deterministic per-step Q/K/V values (sine-based, like {@link Sample#add}), distinct
     *  across steps so the cache actually changes and a stale-row bug would show up. */
    private static void fillKvCacheStepInputs(INDArray q, INDArray k, INDArray v, int step) {
        double phase = 0.37 * (step + 1);
        for (long i = 0; i < q.length(); i++) q.putScalar(i, Math.sin(0.71 * i + phase) * 0.3);
        for (long i = 0; i < k.length(); i++) k.putScalar(i, Math.sin(0.53 * i + phase + 0.17) * 0.3);
        for (long i = 0; i < v.length(); i++) v.putScalar(i, Math.sin(0.29 * i + phase + 0.41) * 0.3);
    }

    /** Every mismatching logical coordinate, bit-exact: a KV-cache lane and its native reference
     *  must compute identical bytes, but each lane's own kernel may choose a different array
     *  ordering, so a linear {@code getDouble(i)} walk would compare different elements. */
    private static void assertBitExact(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        StringBuilder mismatches = new StringBuilder();
        int count = 0;
        for (long i = 0; i < expected.length(); i++) {
            long[] at = Shape.ind2subC(expected.shape(), i);
            double expectedValue = expected.getDouble(at);
            double actualValue = actual.getDouble(at);
            if (Double.doubleToRawLongBits(expectedValue) != Double.doubleToRawLongBits(actualValue)) {
                if (count < 12)
                    mismatches.append(" ").append(Arrays.toString(at)).append(" native=").append(expectedValue)
                            .append(" lane=").append(actualValue);
                count++;
            }
        }
        assertEquals(0, count, context + ": " + count + "/" + expected.length() + " elements differ (native order "
                + expected.ordering() + ", lane order " + actual.ordering() + "):" + mismatches);
    }

    /**
     * One ONNX attention call over a split past/current KV buffer: Q [B, window, qHeads * D], the current K/V
     * [B, window, kvHeads * D | kvHeads * Dv] and the past cache [B, kvHeads, past, D | Dv] (absent for
     * {@code past == 0}, the plain single-buffer row). Its keys are the {@code past + window} positions of ONE fold.
     */
    static final class SplitKv {
        final String name;
        final int qHeads, kvHeads, headDim, valueDim, window, past;
        final boolean causal;

        SplitKv(String name, int qHeads, int kvHeads, int headDim, int valueDim, int window, int past,
                boolean causal) {
            this.name = name;
            this.qHeads = qHeads;
            this.kvHeads = kvHeads;
            this.headDim = headDim;
            this.valueDim = valueDim;
            this.window = window;
            this.past = past;
            this.causal = causal;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    /** A prefill chunk against the cache: one of the shapes whose present K/V the split row's copy stages are held to. */
    private static final SplitKv PREFILL_PAST_7 = new SplitKv("past=7 window=4 GQA2 causal", 4, 2, 3, 2, 4, 7, true);
    /** Decode against a past of one row, K and V of the same width. */
    private static final SplitKv DECODE_PAST_1 = new SplitKv("past=1 decode MHA causal", 2, 2, 3, 2, 1, 1, true);
    /** Decode against an odd past, grouped heads and a value width that differs from the key width. */
    private static final SplitKv DECODE_PAST_5 = new SplitKv("past=5 decode GQA2 causal", 4, 2, 3, 5, 1, 5, true);

    /** Every split shape, led by past 0: the plain single-buffer row beside the split rows. */
    private static List<SplitKv> splitKvShapes() {
        return Arrays.asList(
                // Past length 0: no cache, the plain row beside the split rows.
                new SplitKv("past=0 decode MHA causal", 2, 2, 3, 2, 1, 0, true),
                // Window 1 (decode) against a past of 1 and an odd length.
                DECODE_PAST_1,
                DECODE_PAST_5,
                // Large pasts: the 256-key tile edge falls on the last key, on the seam and inside the current window.
                new SplitKv("past=255 decode MQA non-causal (the keys end on the tile edge)", 4, 1, 3, 2, 1, 255,
                        false),
                new SplitKv("past=256 decode GQA2 causal (the seam is the tile edge)", 4, 2, 3, 2, 1, 256, true),
                new SplitKv("past=259 decode MHA non-causal (the seam inside the second tile)", 2, 2, 3, 5, 1, 259,
                        false),
                // Window > 1: a prefill chunk against the cache, right-aligned causal rows, grouped and multi-query heads.
                PREFILL_PAST_7,
                new SplitKv("past=3 window=3 MHA non-causal", 2, 2, 3, 5, 3, 3, false),
                new SplitKv("past=1 window=2 MQA causal", 4, 1, 3, 2, 2, 1, true));
    }

    static Stream<Arguments> splitKvCases() {
        return splitKvLaneCases(splitKvShapes());
    }

    /** The shapes whose present K/V outputs are requested: a prefill chunk and two decode steps. */
    static Stream<Arguments> splitKvPresentCases() {
        return splitKvLaneCases(Arrays.asList(PREFILL_PAST_7, DECODE_PAST_1, DECODE_PAST_5));
    }

    /** Every shape that really splits (past > 0): the plain row has no second buffer to join. */
    static Stream<Arguments> joinedVsSplitKvCases() {
        List<SplitKv> splitShapes = new ArrayList<>();
        for (SplitKv shape : splitKvShapes())
            if (shape.past > 0) splitShapes.add(shape);
        return splitKvLaneCases(splitShapes);
    }

    private static Stream<Arguments> splitKvLaneCases(List<SplitKv> shapes) {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType dtype : Arrays.asList(DataType.FLOAT, DataType.HALF, DataType.BFLOAT16))
                for (SplitKv shape : shapes)
                    cases.add(Arguments.of(Named.of(lane.name(), lane), Named.of(dtype.name(), dtype), shape));
        return cases.stream();
    }

    /**
     * A split past/current KV buffer is the same fold as the single buffer over the same key positions: each
     * lane serves it through its own primitive mappings (the segment predicate, the per-element pick) or
     * refuses it with its admission reason, and every output holds native's bits (native concatenates the two
     * buffers ahead of its fused kernel). A device-block lane whose census cell admits the row must serve it
     * ({@link #requiresDeviceBlockEmission}), so a refusal naming the segment predicate or the pick (a primitive the lane
     * lacks) fails here instead of passing as a decline ({@link #assertAdmissionReason}). The present K/V outputs
     * of the concatenation are not requested; {@link #splitPastCurrentKvPresentOutputsMatchNativeAcrossLanes}
     * requests them.
     */
    @ParameterizedTest(name = "{0}/onnx_multi_head_attention/{1}/{2}")
    @MethodSource("splitKvCases")
    void splitPastCurrentKvMatchesNativeAcrossLanes(LaneUnderTest lane, DataType dtype, SplitKv shape)
            throws Exception {
        lane.requireRunnable();
        try (Sample sample = splitKvSample(dtype, shape, false)) {
            sample.requireEmission = requiresDeviceBlockEmission(lane, sample.row, dtype, shape.window);
            assertNativeLane(lane, sample);
        }
    }

    /**
     * Whether {@code lane} must compile {@code row} at {@code dtype} itself instead of declining it: a device-block
     * lane (Triton, Vulkan and the two CUDA JIT lanes, NVRTC and PTX, which emit the one central fold) whose own
     * census cell admits {@code row} at {@code dtype} ({@code takes} reads that verdict), or CPU_MLIR on the native
     * CPU executioner (its device fold is the MLIR CPU lowering, which has no census cell of its own). A primitive
     * such a lane lacks is a gap to implement (ADR-0184, decision 4), never a steady-state decline. On host CPU,
     * HOST_CHUNKS lanes run the host row kernel for single-row queries only (AttentionStageHooks.cpp:191), so
     * multi-row queries ({@code queryRows > 1}) cleanly decline there.
     */
    private static boolean requiresDeviceBlockEmission(LaneUnderTest lane, String row, DataType dtype, int queryRows) {
        if (dtype != DataType.FLOAT) return false;
        boolean hostCpu = Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.NATIVE_CPU;
        if (hostCpu && queryRows > 1) return false;
        if (lane == LaneUnderTest.CPU_MLIR) return hostCpu;
        boolean deviceBlockLane = lane == LaneUnderTest.TRITON || lane == LaneUnderTest.VULKAN
                || lane == LaneUnderTest.NVRTC || lane == LaneUnderTest.PTX;
        return deviceBlockLane && lane.takes(row, dtype);
    }

    /**
     * The present K/V outputs of a split past/current buffer, requested beside the primary output: outputs 1 and 2
     * are the past rows followed by the current rows in [B, kvHeads, past + window, D | Dv], and an ONNX decode graph
     * usually consumes them as the next step's past, so requested present outputs are the usual form of the call.
     * They add the split row's copy stages to the plan (the current rows, and the past rows only a split buffer has),
      * which the primary-only cases never reached on a device lane. All three outputs hold native's bits; a
      * device-block lane whose census cell admits the row must run them ({@link #requiresDeviceBlockEmission}).
     * {@code TritonAttentionAuxOutputContractTest} checks one shape of the same on the Triton lane alone.
     */
    @ParameterizedTest(name = "{0}/onnx_multi_head_attention/{1}/{2}/present K+V")
    @MethodSource("splitKvPresentCases")
    void splitPastCurrentKvPresentOutputsMatchNativeAcrossLanes(LaneUnderTest lane, DataType dtype, SplitKv shape)
            throws Exception {
        lane.requireRunnable();
        try (Sample sample = splitKvSample(dtype, shape, true)) {
            sample.requireEmission = requiresDeviceBlockEmission(lane, sample.row, dtype, shape.window);
            assertNativeLane(lane, sample);
        }
    }

    /**
     * The design invariant of the split row: the fold's association belongs to the key POSITION, never to the buffer
     * that holds it. Per lane, the same Q and the same K/V bits run twice, (a) as ONE joined [B, past + window, ...]
     * K/V buffer with no past inputs (the ONNX branch accepts K/V longer than Q, causal rows right-aligned) and (b) as
     * the split past/current buffer, and the lane's two primary outputs agree bit for bit with each other. Native is
     * not the bridge here: it concatenates the split buffer ahead of one fused kernel, so it holds the property by
     * construction, while a lane holds it only through its own segment predicate and pick. Each run is still held to
     * native by {@link #assertNativeLane}. A lane that did not run both calls (a decline, or a lane without the cell)
     * has no two lane runs to compare, so that case is skipped, never passed.
     */
    @ParameterizedTest(name = "{0}/onnx_multi_head_attention/{1}/{2}/joined-vs-split")
    @MethodSource("joinedVsSplitKvCases")
    void splitPastCurrentKvMatchesJoinedBufferOnTheSameLane(LaneUnderTest lane, DataType dtype, SplitKv shape)
            throws Exception {
        lane.requireRunnable();
        try (Sample split = splitKvSample(dtype, shape, false);
             Sample joined = joinedKvSample(split, shape)) {
            for (Sample sample : Arrays.asList(joined, split)) {
                sample.requireEmission = requiresDeviceBlockEmission(lane, sample.row, dtype, shape.window);
                sample.retainLaneOutputs = true;
                assertNativeLane(lane, sample);
            }
            assumeTrue(joined.laneOutputs != null && split.laneOutputs != null,
                    lane + "/" + dtype + "/" + shape + ": the lane did not run both the joined and the split call");
            // Lane-aware (C-1): a vendor-bound lane whose declared bound replaces bit-exactness is held to that
            // bound for the joined-vs-split equality; a lane without one stays bit-exact.
            KernelCatalogComparison.assertLaneMatchesNative(lane, Collections.singletonList(joined.row),
                    lane + "/" + dtype + "/" + shape + "/joined-vs-split output=0"
                    + " ('expected' is the joined buffer's lane run, 'actual' the split buffer's)",
                    joined.laneOutputs[0], split.laneOutputs[0]);
        }
    }

    /**
     * {@code split}'s call as ONE joined buffer: the same Q and the same K/V values, the past rows ahead of the
     * current rows in a single [B, past + window, kvHeads * D | kvHeads * Dv] operand and no past inputs, the form
     * native concatenates the split buffer into. The ONNX branch accepts K/V longer than Q (right-aligned causal
     * rows), so both calls attend the same query rows over the same keys.
     */
    private static Sample joinedKvSample(Sample split, SplitKv shape) {
        Sample s = new Sample(split.row, split.dtype);
        s.iArgs = split.iArgs;
        s.tArgs = split.tArgs;
        s.inputs.add(split.inputs.get(0).dup());
        s.inputs.add(joinedKeys(split.inputs.get(1), split.inputs.get(4), shape.kvHeads, shape.past, shape.headDim));
        s.inputs.add(joinedKeys(split.inputs.get(2), split.inputs.get(5), shape.kvHeads, shape.past, shape.valueDim));
        s.inputs.add(Nd4j.empty(split.dtype));  // attn_bias: absent
        s.inputs.add(Nd4j.empty(split.dtype));  // past K: none, the keys are in the joined buffer
        s.inputs.add(Nd4j.empty(split.dtype));  // past V: none
        s.outputs.addAll(split.outputs);
        s.onlyPrimary = true;
        return s;
    }

    /**
     * The key (or value) positions of a split buffer as one operand: the {@code past} rows [B, kvHeads, pastSeq, dim]
     * ahead of the {@code current} rows [B, window, kvHeads * dim], in the [B, pastSeq + window, kvHeads * dim] layout
     * of a plain call. Every element is copied as stored, so the joined and the split call attend identical bits.
     */
    private static INDArray joinedKeys(INDArray current, INDArray past, int kvHeads, int pastSeq, int dim) {
        final long batch = current.size(0);
        final long window = current.size(1);
        INDArray joined = Nd4j.create(current.dataType(), batch, pastSeq + window, (long) kvHeads * dim);
        for (long b = 0; b < batch; b++)
            for (long position = 0; position < pastSeq + window; position++)
                for (long head = 0; head < kvHeads; head++)
                    for (long feature = 0; feature < dim; feature++) {
                        double value = position < pastSeq
                                ? past.getDouble(new long[] {b, head, position, feature})
                                : current.getDouble(new long[] {b, position - pastSeq, head * dim + feature});
                        joined.putScalar(new long[] {b, position, head * dim + feature}, value);
                    }
        return joined;
    }

    /**
     * One ONNX call over {@code shape}'s split buffer: the primary output alone, or with {@code requestPresent} the
     * concatenated present K/V beside it ([B, kvHeads, past + window, D | Dv]), so all three outputs are held to
     * native's and the lane runs the present copy stages of the split row (the past rows and the current rows).
     */
    private static Sample splitKvSample(DataType dtype, SplitKv shape, boolean requestPresent) {
        final long batch = 2;
        final long keys = (long) shape.past + shape.window;
        Sample s = new Sample("onnx_multi_head_attention", dtype);
        s.iArgs = new long[] {shape.qHeads, shape.causal ? 1 : 0};
        s.tArgs = new double[] {0.5};
        s.add(batch, shape.window, (long) shape.qHeads * shape.headDim);
        s.add(batch, shape.window, (long) shape.kvHeads * shape.headDim);
        s.add(batch, shape.window, (long) shape.kvHeads * shape.valueDim);
        s.inputs.add(Nd4j.empty(dtype));  // attn_bias: absent
        if (shape.past > 0) {
            s.add(batch, shape.kvHeads, shape.past, shape.headDim);
            s.add(batch, shape.kvHeads, shape.past, shape.valueDim);
        } else {
            s.inputs.add(Nd4j.empty(dtype));
            s.inputs.add(Nd4j.empty(dtype));
        }
        s.outputs.add(new long[] {batch, shape.window, (long) shape.qHeads * shape.valueDim});
        s.outputs.add(new long[] {batch, shape.kvHeads, keys, shape.headDim});
        s.outputs.add(new long[] {batch, shape.kvHeads, keys, shape.valueDim});
        s.onlyPrimary = !requestPresent;
        return s;
    }

    /**
     * One {@link #oneElementOptionalInputsMatchNativeAcrossLanes} call: a query/current window of {@code window} rows
     * against a one-element past, with a one-element bias of {@code biasValue} shaped {@code biasShape}, or no bias
     * when {@code biasShape} is null.
     */
    private static final class OneElementInputs {
        final String name;
        final int window;
        final boolean causal;
        final long[] biasShape;
        final double biasValue;

        OneElementInputs(String name, int window, boolean causal, long[] biasShape, double biasValue) {
            this.name = name;
            this.window = window;
            this.causal = causal;
            this.biasShape = biasShape;
            this.biasValue = biasValue;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    private static List<OneElementInputs> oneElementInputs() {
        List<OneElementInputs> inputs = new ArrayList<>();
        inputs.add(new OneElementInputs("past=[1,1,1,1] decode causal", 1, true, null, 0.0));
        inputs.add(new OneElementInputs("past=[1,1,1,1] window=2 causal", 2, true, null, 0.0));
        inputs.add(new OneElementInputs("past=[1,1,1,1] window=2 non-causal", 2, false, null, 0.0));
        for (long[] biasShape : new long[][] {{1, 1, 1, 1}, {1}})
            for (double biasValue : new double[] {Double.NEGATIVE_INFINITY, Double.NaN, 0.75})
                inputs.add(new OneElementInputs("past=[1,1,1,1] decode causal bias=" + Arrays.toString(biasShape)
                        + ":" + biasValue, 1, true, biasShape, biasValue));
        return inputs;
    }

    static Stream<Arguments> oneElementOptionalInputCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType dtype : Arrays.asList(DataType.FLOAT, DataType.HALF, DataType.BFLOAT16))
                for (OneElementInputs inputs : oneElementInputs())
                    cases.add(Arguments.of(Named.of(lane.name(), lane), Named.of(dtype.name(), dtype), inputs));
        return cases.stream();
    }

    /**
     * The ONNX row's optional inputs share native's one absent rule (onnx_multi_head_attention.cpp): empty or rank 0
     * is absent, and any rank &gt;= 1 input is present whatever its length. AttentionContract's packedHeads admission
     * holds the same rule, so:
     * <ul>
     *   <li>a one-element past [1,1,1,1] (one KV head, head width 1, one row) is a real past. The contract admits it
     *   as the split past/current row, and a device-block lane whose census cell admits the row must run it
     *   ({@link #requiresDeviceBlockEmission}). The old "one element or fewer is a placeholder" rule attended
     *   without it while native included it.</li>
     *   <li>a one-element bias ([1,1,1,1] or [1]) of -inf, NaN or a finite value is present; native broadcasts it to
     *   every logit (zero rows for -inf, the kernels' zero-mass rule; NaN for NaN). The contract reads it through
     *   native's broadcast-safe mapping (every size-1 axis, the key axis included, at stride 0), so a lane whose
     *   census cell admits the row must run it as well ({@link #biasBroadcastMatchesNativeAcrossLanes} covers the
     *   other layouts).</li>
     * </ul>
     * All three outputs (the attention output and the concatenated present K/V) hold native's bits, or the bound the
     * lane declares for the row ({@link #compare}); NaN equals NaN there.
     */
    @ParameterizedTest(name = "{0}/onnx_multi_head_attention/{1}/{2}")
    @MethodSource("oneElementOptionalInputCases")
    void oneElementOptionalInputsMatchNativeAcrossLanes(LaneUnderTest lane, DataType dtype, OneElementInputs inputs)
            throws Exception {
        lane.requireRunnable();
        try (Sample sample = oneElementSample(dtype, inputs)) {
            sample.requireEmission = requiresDeviceBlockEmission(lane, sample.row, dtype, inputs.window);
            assertNativeLane(lane, sample);
        }
    }

    /**
     * One ONNX call against a one-element past: batch 1, two query heads over one KV head, head and value width 1,
     * past length 1, the query and current K/V {@code window} rows, and all three outputs requested.
     */
    private static Sample oneElementSample(DataType dtype, OneElementInputs in) {
        final long batch = 1;
        final long qHeads = 2;
        final long kvHeads = 1;
        final long headDim = 1;
        final long valueDim = 1;
        final long past = 1;
        Sample s = new Sample("onnx_multi_head_attention", dtype);
        s.iArgs = new long[] {qHeads, in.causal ? 1 : 0};
        s.tArgs = new double[] {0.5};
        s.add(batch, in.window, qHeads * headDim);
        s.add(batch, in.window, kvHeads * headDim);
        s.add(batch, in.window, kvHeads * valueDim);
        if (in.biasShape == null) s.inputs.add(Nd4j.empty(dtype));  // attn_bias: absent
        else s.inputs.add(Nd4j.valueArrayOf(in.biasShape, in.biasValue, dtype));
        s.add(batch, kvHeads, past, headDim);
        s.add(batch, kvHeads, past, valueDim);
        s.outputs.add(new long[] {batch, in.window, qHeads * valueDim});
        s.outputs.add(new long[] {batch, kvHeads, past + in.window, headDim});
        s.outputs.add(new long[] {batch, kvHeads, past + in.window, valueDim});
        s.onlyPrimary = false;
        return s;
    }

    /**
     * One {@link #biasBroadcastMatchesNativeAcrossLanes} call: the bias's axes, one letter per axis -- B batch, H query
     * heads, Q query rows, K keys (past + window), 1 a broadcast axis -- over a query/current window of
     * {@code window} rows.
     */
    private static final class BiasBroadcast {
        final String axes;
        final int window;
        final boolean causal;

        BiasBroadcast(String axes, int window, boolean causal) {
            this.axes = axes;
            this.window = window;
            this.causal = causal;
        }

        @Override
        public String toString() {
            return "bias=" + axes + " window=" + window + (causal ? " causal" : " non-causal");
        }
    }

    /** Every rank native's gqaBiasStrides4D maps, each axis full or broadcast, the key axis included. */
    private static final String[] BIAS_AXES = {"1111", "B111", "1H11", "11Q1", "111K", "BHQ1", "1HQK", "B11K",
            "BHQK", "111", "B11", "1Q1", "11K", "BQK", "11", "Q1", "1K", "QK", "1", "K"};

    static Stream<Arguments> biasBroadcastCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType dtype : Arrays.asList(DataType.FLOAT, DataType.HALF, DataType.BFLOAT16))
                for (String axes : BIAS_AXES)
                    for (int window : new int[] {1, 2})
                        for (boolean causal : new boolean[] {false, true})
                            cases.add(Arguments.of(Named.of(lane.name(), lane), Named.of(dtype.name(), dtype),
                                    new BiasBroadcast(axes, window, causal)));
        return cases.stream();
    }

    /**
     * An additive bias reaches every lane through native's broadcast-safe logical [batch, head, query, key] mapping
     * (FlashAttentionHelper.cu gqaBiasStrides4D: rank 4 [B, H, Q, K], rank 3 [B, Q, K], rank 2 [Q, K], rank 1 [K];
     * a size-1 axis is read at stride 0). AttentionContract's takeBias admits exactly that set, and the host-row
     * (window 1), device-row and whole-tensor emitters read it through the same mapping, so a lane whose census cell
     * admits the row must run it ({@link #requiresDeviceBlockEmission}) and hold all three outputs to native's bits or
     * the lane's declared bound ({@link #compare}). The bias values vary per element, so a mis-addressed axis changes
     * the logits.
     */
    @ParameterizedTest(name = "{0}/onnx_multi_head_attention/{1}/{2}")
    @MethodSource("biasBroadcastCases")
    void biasBroadcastMatchesNativeAcrossLanes(LaneUnderTest lane, DataType dtype, BiasBroadcast in) throws Exception {
        lane.requireRunnable();
        try (Sample sample = biasBroadcastSample(dtype, in)) {
            sample.requireEmission = requiresDeviceBlockEmission(lane, sample.row, dtype, in.window);
            assertNativeLane(lane, sample);
        }
    }

    /**
     * One ONNX call with a split past/current buffer: batch 2, two query heads over one KV head, head and value width
     * 2, past length 1, the query and current K/V {@code window} rows, the bias laid out as {@code in.axes}, and all
     * three outputs requested.
     */
    private static Sample biasBroadcastSample(DataType dtype, BiasBroadcast in) {
        final long batch = 2;
        final long qHeads = 2;
        final long kvHeads = 1;
        final long headDim = 2;
        final long valueDim = 2;
        final long past = 1;
        final long keys = past + in.window;
        Sample s = new Sample("onnx_multi_head_attention", dtype);
        s.iArgs = new long[] {qHeads, in.causal ? 1 : 0};
        s.tArgs = new double[] {0.5};
        s.add(batch, in.window, qHeads * headDim);
        s.add(batch, in.window, kvHeads * headDim);
        s.add(batch, in.window, kvHeads * valueDim);
        long[] biasShape = new long[in.axes.length()];
        for (int i = 0; i < biasShape.length; i++) {
            switch (in.axes.charAt(i)) {
                case 'B': biasShape[i] = batch; break;
                case 'H': biasShape[i] = qHeads; break;
                case 'Q': biasShape[i] = in.window; break;
                case 'K': biasShape[i] = keys; break;
                default: biasShape[i] = 1; break;
            }
        }
        s.add(biasShape);
        s.add(batch, kvHeads, past, headDim);
        s.add(batch, kvHeads, past, valueDim);
        s.outputs.add(new long[] {batch, in.window, qHeads * valueDim});
        s.outputs.add(new long[] {batch, kvHeads, keys, headDim});
        s.outputs.add(new long[] {batch, kvHeads, keys, valueDim});
        s.onlyPrimary = false;
        return s;
    }

    static Stream<Arguments> invalidShapeCases() {
        List<Arguments> cases = new ArrayList<>();
        for (String row : Arrays.asList("flash_attention", "grouped_query_attention"))
            for (int rank : new int[] {0, 2, 5}) cases.add(Arguments.of(row, rank));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/invalid-rank={1}")
    @MethodSource("invalidShapeCases")
    void shapeInferenceRejectsNonAttentionRanks(String row, int rank) {
        try (Sample sample = new Sample(row, DataType.FLOAT)) {
            for (int i = 0; i < 3; i++) {
                if (rank == 0) sample.inputs.add(Nd4j.scalar(DataType.FLOAT, 0.25));
                else if (rank == 2) sample.add(2, 3);
                else sample.add(1, 1, 1, 1, 1);
            }
            DynamicCustomOp op = DynamicCustomOp.builder(row).addInputs(sample.inputs.toArray(new INDArray[0])).build();
            assertThrows(RuntimeException.class, () -> Nd4j.exec(op), row + ": ranks outside 3/4 must fail validation");
        }
    }

    private static Sample attentionSample(String row, DataType dtype, int rank, int valueDim,
                                          int queryRows, boolean causal, boolean packed, int keyRows) {
        Sample s = new Sample(row, dtype);
        if (row.equals("onnx_multi_head_attention")) {
            s.iArgs = new long[] {2, causal ? 1 : 0};
            s.tArgs = new double[] {0.5};
            s.add(2, queryRows, 6); s.add(2, keyRows, 6); s.add(2, keyRows, 2L * valueDim);
            s.outputs.add(new long[] {2, queryRows, 2L * valueDim});
            s.outputs.add(new long[] {2, 2, keyRows, 3});
            s.outputs.add(new long[] {2, 2, keyRows, valueDim});
            s.onlyPrimary = true;
            return s;
        }
        boolean legacy = row.equals("dot_product_attention") || row.equals("dot_product_attention_bp");
        boolean v2 = row.startsWith("dot_product_attention_v2");
        boolean backward = row.endsWith("_bp");
        int heads = rank == 4 ? 2 : 1;
        int kvHeads = rank == 4 && row.startsWith("grouped_query_attention") ? 1 : heads;
        long[] q = rank == 4 ? new long[] {2, queryRows, heads, 3} : new long[] {2, queryRows, 3};
        long[] k = rank == 4 ? new long[] {2, keyRows, kvHeads, 3} : new long[] {2, keyRows, 3};
        long[] v = rank == 4 ? new long[] {2, keyRows, kvHeads, valueDim} : new long[] {2, keyRows, valueDim};
        long[] out = rank == 4 ? new long[] {2, queryRows, heads, valueDim} : new long[] {2, queryRows, valueDim};
        if (legacy) {
            q = rank == 4 ? new long[] {2, heads, 3, queryRows} : new long[] {2, 3, queryRows};
            k = rank == 4 ? new long[] {2, heads, 3, keyRows} : new long[] {2, 3, keyRows};
            v = rank == 4 ? new long[] {2, heads, valueDim, keyRows} : new long[] {2, valueDim, keyRows};
            out = rank == 4 ? new long[] {2, heads, valueDim, queryRows} : new long[] {2, valueDim, queryRows};
            s.iArgs = backward ? new long[] {1} : new long[] {1, 0};
        } else {
            s.tArgs = new double[] {0.5};
            s.bArgs = new boolean[] {causal, false};
        }
        if (packed) {
            k = new long[] {2, keyRows, kvHeads * 3L};
            v = new long[] {2, keyRows, kvHeads * (long) valueDim};
        }
        s.add(q);
        s.add(v2 ? v : k);
        s.add(v2 ? k : v);
        if (backward) {
            if (v2) {
                // No saved logits: recompute the forward probability from Q/K, like native backward.
                s.inputs.add(Nd4j.empty(dtype));
                s.inputs.add(Nd4j.empty(dtype));
                s.inputs.add(Nd4j.empty(dtype));
            }
            s.add(out);
            s.outputs.add(q); s.outputs.add(v2 ? v : k); s.outputs.add(v2 ? k : v);
        } else {
            s.outputs.add(out);
            if (v2) {
                long[] scores = rank == 4 ? new long[] {2, heads, queryRows, keyRows} : new long[] {2, queryRows, keyRows};
                s.outputs.add(scores); s.outputs.add(scores);
                // ATTENTION/1 writes output zero; the native oracle still allocates its auxiliary outputs.
                s.onlyPrimary = true;
            }
        }
        return s;
    }

    private static void assertNativeLane(LaneUnderTest lane, Sample sample) throws Exception {
        String prefix = "COVERAGE " + lane.coverageEngineName + " " + sample.row + " "
                + LaneUnderTest.coverageDtypeCode(sample.dtype) + " ";
        String catalogLine = Arrays.stream(Nd4j.getNativeOps().kernelSpecRowSweepReport(sample.row).split("\\n"))
                .filter(line -> line.startsWith(prefix)).findFirst().orElse("");
        assumeTrue(!catalogLine.isEmpty(), lane + ": this build registers no " + sample.row + "/" + sample.dtype + " cell");
        boolean deviceOnly = Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN ||
                Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.TPU;
        // A primary device has no host native oracle for a descriptor its own tables decline.
        // Assert the registered refusal rather than calling an unavailable native kernel.
        if (deviceOnly && "DECLINE".equals(lane.coverageVerdict(sample.row, sample.dtype))) {
            assertFalse(sample.requireEmission, catalogLine);
            String[] refusal = catalogLine.substring(prefix.length()).split("\\s+", 3);
            assertEquals(3, refusal.length, catalogLine + ": verdict, cause and explanation are required");
            assertAdmissionReason(refusal[2], sample.row);
            return;
        }
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Runnable restoreEnvironment = lane.applyEnvironment();
        INDArray[] expected = new INDArray[sample.outputs.size()];
        String context = lane + "/" + sample.row + "/" + sample.dtype + "/" + Arrays.toString(sample.inputs.get(2).shape());
        LaneUnderTest.LanePin pin = null;
        try {
            Nd4j.getEnvironment().allowHelpers(false);
            InferenceSession.setDynamicShapePlanEnabled(false);
            for (int i = 0; i < expected.length; i++) expected[i] = Nd4j.create(sample.dtype, sample.outputs.get(i));
            DynamicCustomOp nativeOp = DynamicCustomOp.builder(sample.row)
                    .addInputs(sample.inputs.toArray(new INDArray[0])).build();
            nativeOp.addIArgument(sample.iArgs); nativeOp.addTArgument(sample.tArgs); nativeOp.addBArgument(sample.bArgs);
            try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
                ctx.allowHelpers(false);
                ctx.setInputArrays(sample.inputs.toArray(new INDArray[0]));
                ctx.setOutputArrays(expected);
                ctx.setIArguments(sample.iArgs); ctx.setTArguments(sample.tArgs); ctx.setBArguments(sample.bArgs);
                Nd4j.exec(nativeOp, ctx);
            }
            try (SameDiff sd = SameDiff.create(); DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                    DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                            | lane.proofDiagnosticCategories())) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                DspDiagnostics.clear();
                SDVariable[] variables = new SDVariable[sample.inputs.size()];
                Map<String, INDArray> feeds = new LinkedHashMap<>();
                for (int i = 0; i < variables.length; i++) {
                    INDArray input = sample.inputs.get(i);
                    variables[i] = input.isEmpty() ? sd.constant("in" + i, input)
                            : sd.placeHolder("in" + i, input.dataType(), input.shape());
                    if (variables[i].isPlaceHolder()) feeds.put(variables[i].name(), input);
                }
                DynamicCustomOp graphOp = new DynamicCustomOp(sample.row, sd, variables, false) {
                    // Variable-arity descriptors (multi_head_dot_product_attention) declare no count.
                    @Override
                    public int getNumOutputs() {
                        return expected.length;
                    }

                    @Override
                    public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                        return Collections.nCopies(expected.length, sample.dtype);
                    }
                };
                graphOp.addIArgument(sample.iArgs); graphOp.addTArgument(sample.tArgs); graphOp.addBArgument(sample.bArgs);
                SDVariable[] results = graphOp.outputVariables();
                int count = sample.onlyPrimary ? 1 : results.length;
                String[] names = new String[count];
                for (int i = 0; i < count; i++) names[i] = results[i].name();
                sd.setGraphExecutionMode(lane.mode);
                sd.setDspAutoCompileEnabled(true); sd.setDspNativeAutoCompileEnabled(true);
                // Pinned before the first, compiling call, by the central verdict (LaneUnderTest#pinForVerdict).
                pin = lane.pinForVerdict(sd, sample.row, sample.dtype, context);
                Map<String, INDArray> first;
                try {
                    first = sd.output(feeds, names);
                } catch (RuntimeException failure) {
                    // A forced mode that has no native route for a range its lane refuses fails
                    // closed with that per-call refusal: the clean decline, not a runtime failure.
                    String refusal = failedClosedRefusal(lane, failure);
                    if (refusal == null) throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey(sample.row), context);
                    assertFalse(sample.requireEmission, context + ": " + refusal);
                    assertAdmissionReason(refusal, context);
                    return;
                }
                compare(lane, sample, names, expected, first, context);
                if (lane.segmentBackendName() != null)
                    DspPlanCompilation.requireSegmentBackend(sd.dsp(), lane.segmentBackendName());
                List<String> refusals = lane.selectForPlan(sd.dsp(), context);
                // A forced mode is exclusive, and an AUTO-tagged lane was pinned before the first call, so either
                // plan's audit is this lane's own decision.
                if (lane.strategy == LaneUnderTest.RanInLaneStrategy.FORCED_MODE_AUDIT
                        || lane.strategy == LaneUnderTest.RanInLaneStrategy.AUTO_MODE_TAGGED_AUDIT) {
                    refusals.addAll(auditRefusals(sd.dsp(), sample.row));
                    if (refusals.isEmpty() && !laneCompiledRow(lane, sd.dsp(), sample.row)) {
                        refusals.addAll(compileDecisionRefusals(lane, DspDiagnostics.getJsonReport()));
                    }
                }
                // A lane that declined the call never compiles it, so there is no in-lane result
                // to wait for; run one post-freeze call when needed so assertNotCompiledInLane
                // observes a post-freeze native execution, then hold the decline receipt below.
                if (refusals.isEmpty()) {
                    Map<String, INDArray> actual = DspPlanCompilation.executeUntilLaneExecuted(sd.dsp(),
                            () -> sd.output(feeds, names), context);
                    compare(lane, sample, names, expected, actual, context);
                    if (sample.retainLaneOutputs) sample.retain(names, actual);
                } else {
                    DspPlanCompilation.executeUntilFrozenExecuted(sd.dsp(), () -> sd.output(feeds, names), context);
                }
                assertTupleReceipt(lane, sample, sd.dsp(), refusals, catalogLine, context);
            }
        } finally {
            if (pin != null) pin.close();
            for (INDArray array : expected) if (array != null) array.close();
            restoreEnvironment.run();
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void assertTupleReceipt(LaneUnderTest lane, Sample sample, DspHandle handle,
                                            List<String> refusals, String catalogLine, String context) {
        String diagnostics = DspDiagnostics.getJsonReport();
        if (lane.strategy == LaneUnderTest.RanInLaneStrategy.DIAGNOSTICS_BACKEND_EVENT) {
            lane.assertEmittedInLane(handle, sample.row, diagnostics, context);
            return;
        }
        Pattern emitted = Pattern.compile("\"opName\":\"" + Pattern.quote(sample.row) + "\",\"wasCompiled\":true");
        Pattern declined = auditDeclinePattern(sample.row);
        boolean compiled = false;
        for (int i = 0; i < handle.numSegments(); i++) {
            String audit = handle.segmentCompilationAudit(i);
            String backend = handle.segmentCompiledBackend(i);
            boolean target = lane.strategy != LaneUnderTest.RanInLaneStrategy.AUTO_MODE_TAGGED_AUDIT ||
                    backend != null && backend.contains(lane.tag);
            if (audit == null) continue;
            compiled |= target && emitted.matcher(audit).find();
            Matcher refusal = declined.matcher(audit);
            while (refusal.find()) refusals.add(refusal.group(1));
        }
        if (compiled || sample.requireEmission) {
            lane.assertEmittedInLane(handle, sample.row, diagnostics, context);
        } else {
            refusals.addAll(compileDecisionRefusals(lane, diagnostics));
            if (refusals.isEmpty() && "SUPPLY".equals(lane.coverageVerdict(sample.row, sample.dtype))) {
                lane.assertSuppliedNative(handle, sample.row, context);
                refusals.add(catalogLine);
            }
            assertFalse(refusals.isEmpty(), context + ": missing per-call admission refusal (not a runtime failure)");
            for (String refusal : refusals) assertAdmissionReason(refusal, context);
            lane.assertNotCompiledInLane(handle, sample.row, context);
        }
    }

    /** A segment audit's per-op decline, {@code "wasCompiled":false} with its reason (group 1). */
    private static Pattern auditDeclinePattern(String row) {
        return Pattern.compile("\"opName\":\"" + Pattern.quote(row)
                + "\",\"wasCompiled\":false,[^{}]*?\"reason\":\"([^\"]+)\"");
    }

    /** Every per-op decline of {@code row} the plan's segment audits record. */
    private static List<String> auditRefusals(DspHandle handle, String row) {
        List<String> refusals = new ArrayList<>();
        Pattern declined = auditDeclinePattern(row);
        for (int i = 0; i < handle.numSegments(); i++) {
            String audit = handle.segmentCompilationAudit(i);
            if (audit == null) continue;
            Matcher refusal = declined.matcher(audit);
            while (refusal.find()) refusals.add(refusal.group(1));
        }
        return refusals;
    }

    /** The plan's cascade, pinned-op, or strict complete-lowering admission refusal when a lane failed closed on it;
     *  null for any other failure, which stays a failure. */
    private static String failedClosedRefusal(LaneUnderTest lane, Throwable failure) {
        for (Throwable t = failure; t != null; t = t.getCause()) {
            String msg = String.valueOf(t.getMessage());
            Matcher m = FAILED_CLOSED_ADMISSION.matcher(msg);
            if (m.find()) return m.group(1);
            Matcher strict = STRICT_LOWERING_ADMISSION.matcher(msg);
            if (strict.find()) return strict.group(1);
            Matcher pinned = PINNED_OP_ADMISSION.matcher(msg);
            if (pinned.find()) return pinned.group(1);
        }
        return null;
    }

    private static final Pattern FAILED_CLOSED_ADMISSION = Pattern.compile(
            "graph backend cascade: no backend admitted segment \\[[^\\]]*\\] ops=\\[[^\\]]*\\] tried=\\[[^\\]]*\\] "
                    + "for mode=\\d+: (.+?)(?: \\[(?:executeDynamicShapePlan|plan step)|$)");

    private static final Pattern STRICT_LOWERING_ADMISSION = Pattern.compile(
            "complete graph lowering required but segment \\[[^\\]]*\\] reached outcome=PENDING, "
                    + "reason=no_backend_admitted_segment: (.+?)(?: \\[(?:executeDynamicShapePlan|plan step)|$)");

    private static final Pattern PINNED_OP_ADMISSION = Pattern.compile(
            "excludes 'native', but no listed backend can realize it; failing closed instead of running the op on "
                    + "native slots or another backend: (.+?)(?: \\[(?:executeDynamicShapePlan|plan step)|$)");

    private static final Pattern PLACEMENT_DECLINE = Pattern.compile(
            "no graph backend admitted the range[^\"\\\\]*: ([^\"\\\\]*)");

    private static final Pattern ATTENTION_BLOCK_DECLINE = Pattern.compile(
            "ATTENTION_DEVICE_BLOCK declined: ([^\"\\\\]*)");

    private static final Pattern SEGMENT_UNADMITTED_DECLINE = Pattern.compile(
            "unadmitted by [^\"\\\\:]+: ([^\"\\\\]*)");

    private static void assertAdmissionReason(String reason, String context) {
        assertFalse(reason.trim().isEmpty(), context + ": admission must explain its refusal");
        String lower = reason.toLowerCase(Locale.ROOT);
        // These samples are valid native geometries: dV must never be rejected as dK, and a split past/current
        // KV buffer is a fold every device-block lane walks, never an attention-shape refusal. The last two are
        // the refusals the split row's own admission raises when a lane lacks a primitive of its segment predicate
        // ("attention past / current key source: ...") or of its per-element pick ("attention past / current pick:
        // ...", AttentionStageHooks.h's admission of the split row): a gap to implement, not a decline to accept.
        for (String invalid : Arrays.asList("one shape", "geometry mismatch", "differs from q",
                "differs from expected", "cannot reshape", "shape_size", "new shape is not suitable",
                "neither bshd", "lane_threw", "compile failed", "split past/current kv buffer",
                "does not yet walk", "attention past / current key source", "attention past / current pick"))
            assertFalse(lower.contains(invalid), context + ": " + reason);
    }

    private static boolean laneCompiledRow(LaneUnderTest lane, DspHandle handle, String row) {
        Pattern emitted = Pattern.compile("\"opName\":\"" + Pattern.quote(row) + "\",\"wasCompiled\":true");
        for (int i = 0; i < handle.numSegments(); i++) {
            String audit = handle.segmentCompilationAudit(i);
            String backend = handle.segmentCompiledBackend(i);
            boolean target = lane.strategy != LaneUnderTest.RanInLaneStrategy.AUTO_MODE_TAGGED_AUDIT
                    || (backend != null && backend.contains(lane.tag));
            if (audit != null && target && emitted.matcher(audit).find()) return true;
        }
        return false;
    }

    private static List<String> compileDecisionRefusals(LaneUnderTest lane, String diagnostics) {
        List<String> out = new ArrayList<>();
        Matcher decision = lane.compileDecisionPattern().matcher(diagnostics);
        while (decision.find()) out.add(decision.group());
        if (out.isEmpty()) {
            Matcher placement = PLACEMENT_DECLINE.matcher(diagnostics);
            while (placement.find()) out.add(placement.group(1));
        }
        if (out.isEmpty()) {
            Matcher attn = ATTENTION_BLOCK_DECLINE.matcher(diagnostics);
            while (attn.find()) out.add(attn.group(1));
        }
        if (out.isEmpty()) {
            Matcher unadmitted = SEGMENT_UNADMITTED_DECLINE.matcher(diagnostics);
            while (unadmitted.find()) out.add(unadmitted.group(1));
        }
        return out;
    }

    private static INDArray bshdToHeadMajor(INDArray bshd) {
        return bshd.castTo(DataType.DOUBLE).permute(0, 2, 1, 3).dup('c');
    }

    private static boolean usesNativeMmulHelper(Sample sample) {
        if (sample.row.endsWith("_bp")
                || sample.row.equals("dot_product_attention")
                || sample.row.equals("multi_head_dot_product_attention")) {
            return true;
        }
        // On CUDA, dot_product_attention_v2 allocates non-empty scores and logits on the native oracle;
        // FlashAttentionHelper::forward3D (!needScores && !needLogits) and forward4D (when heads == kvHeads)
        // fall through to the MmulHelper::matmul (cuBLAS) workspace path whenever aux outputs are requested.
        if (Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA
                && sample.row.equals("dot_product_attention_v2")
                && sample.outputs.size() > 1) {
            INDArray q = sample.inputs.get(0);
            INDArray k = sample.inputs.get(2);
            boolean gqa = q.rank() == 4 && k.rank() == 4 && q.size(2) != k.size(2);
            if (!gqa) return true;
        }
        // On host CPU, FlashAttentionHelper runs the workspace path (MmulHelper::matmul) for rank-3
        // unpacked queries and for multi-row queries (seqQ > 1); single-row rank-4/packed queries run
        // cpuDecode4D_ directly (AttentionStageHooks.cpp:191,198).
        if (Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.NATIVE_CPU) {
            INDArray q = sample.inputs.get(0);
            boolean packed = sample.row.equals("onnx_multi_head_attention");
            if (!packed && q.rank() != 4) return true;
            if (q.size(1) > 1) return true;
        }
        return false;
    }

    /**
     * Every output holds native's own bits (ADR-0184, decision 5) when both sides fold contractions in the framework's
     * order and declare no vendor transcendental bound. When either the lane uses a vendor/target contraction (MLX,
     * oneDNN Graph, OpenVINO, TPU) or native delegates contractions to vendor BLAS (host OpenBLAS on FLOAT/DOUBLE
     * for MmulHelper-backed attention paths), contraction outputs are held to {@link MatmulContractionBound} with the
     * lane's declared {@code CONTRACT_ROW_VENDOR_ULP} exp share; pure present K/V copies stay bit-exact always.
     */
    private static void compare(LaneUnderTest lane, Sample sample, String[] names, INDArray[] expected,
                                Map<String, INDArray> actual, String context) {
        final String report = ContractionUlp.inventoryReport();
        final ContractionUlp.Order laneOrder = ContractionUlp.engineOrder(lane.coverageEngineName, report);
        final ContractionUlp.Order nativeOrder = usesNativeMmulHelper(sample)
                ? ContractionUlp.nativeOrder(sample.dtype, report)
                : ContractionUlp.Order.FRAMEWORK;
        final boolean contractionOwesBits = ContractionUlp.oweBits(laneOrder, nativeOrder);
        for (int i = 0; i < names.length; i++) {
            String outContext = context + "/output=" + i + " (" + sample.dtype + ")";
            // Pure K/V present-buffer copy outputs of onnx_multi_head_attention are always bit-exact.
            if (sample.row.equals("onnx_multi_head_attention") && i > 0) {
                assertBitExact(expected[i], actual.get(names[i]), outContext);
                continue;
            }
            if (contractionOwesBits) {
                KernelCatalogComparison.assertLaneMatchesNative(lane, Collections.singletonList(sample.row),
                        outContext, expected[i], actual.get(names[i]));
                continue;
            }
            INDArray bound = attentionContractionBound(lane, sample, i, expected[i]);
            if (bound != null) {
                MatmulContractionBound.assertWithin(outContext, expected[i], actual.get(names[i]), bound);
            } else {
                KernelCatalogComparison.assertLaneMatchesNative(lane, Collections.singletonList(sample.row),
                        outContext, expected[i], actual.get(names[i]));
            }
        }
    }

    private static INDArray attentionContractionBound(LaneUnderTest lane, Sample sample, int outputIndex,
                                                      INDArray expected) {
        final double u = MatmulContractionBound.unitRoundoff(sample.dtype);
        final double expUlp = MatmulContractionBound.vendorExpUlp(lane, sample.row, sample.dtype);
        if (sample.row.endsWith("_bp") || sample.row.equals("multi_head_dot_product_attention")) {
            return chainContractionEnvelope(sample, expected, u, expUlp);
        }
        INDArray qHm;
        INDArray kHm;
        INDArray vHm;
        INDArray biasHm = null;
        double scale;
        boolean channelFirst = sample.row.equals("dot_product_attention");
        boolean packedOnnx = sample.row.equals("onnx_multi_head_attention");
        if (channelFirst) {
            INDArray q = sample.inputs.get(0);
            INDArray k = sample.inputs.get(1);
            INDArray v = sample.inputs.get(2);
            int rank = q.rank();
            long batch = q.size(0);
            long heads = rank == 4 ? q.size(1) : 1;
            long headDim = rank == 4 ? q.size(2) : q.size(1);
            long sq = rank == 4 ? q.size(3) : q.size(2);
            long sk = rank == 4 ? k.size(3) : k.size(2);
            long dv = rank == 4 ? v.size(2) : v.size(1);
            qHm = (rank == 4 ? q.castTo(DataType.DOUBLE).permute(0, 1, 3, 2)
                    : q.castTo(DataType.DOUBLE).permute(0, 2, 1).reshape('c', batch, 1, sq, headDim)).dup('c');
            kHm = (rank == 4 ? k.castTo(DataType.DOUBLE).permute(0, 1, 3, 2)
                    : k.castTo(DataType.DOUBLE).permute(0, 2, 1).reshape('c', batch, 1, sk, headDim)).dup('c');
            vHm = (rank == 4 ? v.castTo(DataType.DOUBLE).permute(0, 1, 3, 2)
                    : v.castTo(DataType.DOUBLE).permute(0, 2, 1).reshape('c', batch, 1, sk, dv)).dup('c');
            boolean norm = sample.iArgs.length > 0 && sample.iArgs[0] != 0;
            scale = norm ? 1.0 / Math.sqrt(headDim) : 1.0;
        } else if (packedOnnx) {
            INDArray q = sample.inputs.get(0);
            INDArray kCur = sample.inputs.get(1);
            INDArray vCur = sample.inputs.get(2);
            long batch = q.size(0);
            long sq = q.size(1);
            long qHeads = sample.iArgs[0];
            long headDim = q.size(2) / qHeads;
            long skCur = kCur.size(1);
            long kvHeads = kCur.size(2) / headDim;
            long dv = vCur.size(2) / kvHeads;
            qHm = q.castTo(DataType.DOUBLE).dup('c').reshape('c', batch, sq, qHeads, headDim)
                    .permute(0, 2, 1, 3).dup('c');
            INDArray kCurHm = kCur.castTo(DataType.DOUBLE).dup('c').reshape('c', batch, skCur, kvHeads, headDim)
                    .permute(0, 2, 1, 3).dup('c');
            INDArray vCurHm = vCur.castTo(DataType.DOUBLE).dup('c').reshape('c', batch, skCur, kvHeads, dv)
                    .permute(0, 2, 1, 3).dup('c');
            if (sample.inputs.size() > 5 && !sample.inputs.get(4).isEmpty() && !sample.inputs.get(5).isEmpty()) {
                kHm = Nd4j.concat(2, sample.inputs.get(4).castTo(DataType.DOUBLE).dup('c'), kCurHm);
                vHm = Nd4j.concat(2, sample.inputs.get(5).castTo(DataType.DOUBLE).dup('c'), vCurHm);
            } else {
                kHm = kCurHm;
                vHm = vCurHm;
            }
            if (sample.inputs.size() > 3 && !sample.inputs.get(3).isEmpty()) {
                INDArray rawBias = sample.inputs.get(3).castTo(DataType.DOUBLE).dup('c');
                long[] bShape = new long[] {batch, qHeads, sq, kHm.size(2)};
                INDArray expanded = Nd4j.zeros(DataType.DOUBLE, bShape);
                long[] padded = new long[] {1, 1, 1, 1};
                int off = 4 - rawBias.rank();
                for (int d = 0; d < rawBias.rank(); d++) padded[off + d] = rawBias.size(d);
                biasHm = expanded.addi(rawBias.reshape('c', padded));
            }
            double rawScale = sample.tArgs.length > 0 ? sample.tArgs[0] : 0.0;
            scale = rawScale > 0.0 ? rawScale : 1.0 / Math.sqrt(headDim);
        } else {
            boolean v2 = sample.row.startsWith("dot_product_attention_v2");
            INDArray q = sample.inputs.get(0);
            INDArray k = sample.inputs.get(v2 ? 2 : 1);
            INDArray v = sample.inputs.get(v2 ? 1 : 2);
            int rank = q.rank();
            long batch = q.size(0);
            long sq = q.size(1);
            long heads = rank == 4 ? q.size(2) : 1;
            long headDim = rank == 4 ? q.size(3) : q.size(2);
            long sk = k.size(1);
            long kvHeads = k.rank() == 4 ? k.size(2) : (rank == 4 ? k.size(2) / headDim : 1);
            long dv = v.rank() == 4 ? v.size(3) : v.size(2) / kvHeads;
            qHm = (rank == 4 ? bshdToHeadMajor(q)
                    : q.castTo(DataType.DOUBLE).dup('c').reshape('c', batch, 1, sq, headDim));
            kHm = (k.rank() == 4 ? bshdToHeadMajor(k)
                    : k.castTo(DataType.DOUBLE).dup('c').reshape('c', batch, sk, kvHeads, headDim)
                            .permute(0, 2, 1, 3).dup('c'));
            vHm = (v.rank() == 4 ? bshdToHeadMajor(v)
                    : v.castTo(DataType.DOUBLE).dup('c').reshape('c', batch, sk, kvHeads, dv)
                            .permute(0, 2, 1, 3).dup('c'));
            double rawScale = sample.tArgs.length > 0 ? sample.tArgs[0] : 0.0;
            scale = rawScale > 0.0 ? rawScale : 1.0 / Math.sqrt(headDim);
        }
        if (outputIndex == 0) {
            INDArray boundHm = MatmulContractionBound.attentionBound(qHm, kHm, vHm, biasHm, scale, u, expUlp);
            if (channelFirst) {
                return boundHm.permute(0, 1, 3, 2).dup('c').reshape('c', expected.shape());
            }
            return boundHm.permute(0, 2, 1, 3).dup('c').reshape('c', expected.shape());
        }
        if (sample.row.equals("dot_product_attention_v2") && outputIndex == 1) {
            INDArray wHm = expected.castTo(DataType.DOUBLE).dup('c').reshape('c',
                    qHm.size(0), qHm.size(1), qHm.size(2), kHm.size(2));
            return MatmulContractionBound.attentionWeightsBound(qHm, kHm, biasHm, scale, u, expUlp, wHm)
                    .reshape('c', expected.shape());
        }
        if (sample.row.equals("dot_product_attention_v2") && outputIndex == 2) {
            return MatmulContractionBound.attentionLogitsBound(qHm, kHm, biasHm, scale, u)
                    .reshape('c', expected.shape());
        }
        return null;
    }

    /**
     * Contraction-chain bound for projected multi-head attention and attention backward ops when the two sides do not
     * share a contraction order (vendor BLAS on host CPU or a vendor-contraction lane): uses the input peak magnitudes,
     * maximum contraction length K, storage unit roundoff {@code u}, and the lane's declared {@code expUlp} share via
     * {@link MatmulContractionBound#boundFromMagnitude}.
     */
    private static INDArray chainContractionEnvelope(Sample sample, INDArray expected, double u, double expUlp) {
        long maxK = 1;
        double peakProduct = 1.0;
        for (INDArray input : sample.inputs) {
            if (input == null || input.isEmpty()) continue;
            for (long dim : input.shape()) maxK = Math.max(maxK, dim);
            double maxAbs = input.castTo(DataType.DOUBLE).amaxNumber().doubleValue();
            if (Double.isFinite(maxAbs) && maxAbs > 0.0) {
                peakProduct *= Math.max(1.0, maxAbs);
            }
        }
        // Chained projections/attention backward accumulate up to 4 contractions of length <= maxK plus softmax exp.
        long effectiveK = 4L * maxK;
        double scale = peakProduct * (1.0 + 2.0 * u * expUlp) * Math.max(1.0, maxK);
        INDArray magnitude = Nd4j.valueArrayOf(expected.shape(), scale, DataType.DOUBLE);
        return MatmulContractionBound.boundFromMagnitude(magnitude, effectiveK, u, expected);
    }

    private static final class Sample implements AutoCloseable {
        final String row;
        final DataType dtype;
        final List<INDArray> inputs = new ArrayList<>();
        final List<long[]> outputs = new ArrayList<>();
        long[] iArgs = new long[0];
        double[] tArgs = new double[0];
        boolean[] bArgs = new boolean[0];
        boolean onlyPrimary;
        boolean requireEmission;
        /** Set by a test that compares two lane runs with each other: the lane's own outputs are then kept. */
        boolean retainLaneOutputs;
        /** The lane's own outputs of the compared run (copies, in request order); null when the lane declined the call. */
        INDArray[] laneOutputs;
        Sample(String row, DataType dtype) { this.row = row; this.dtype = dtype; }
        /** Keeps a copy of each output the lane wrote: the plan's own arrays are gone once its SameDiff closes. */
        void retain(String[] names, Map<String, INDArray> actual) {
            laneOutputs = new INDArray[names.length];
            for (int i = 0; i < names.length; i++) laneOutputs[i] = actual.get(names[i]).dup('c');
        }
        void add(long... shape) {
            int count = 1;
            for (long extent : shape) count *= extent;
            INDArray input = Nd4j.create(dtype, shape);
            int seed = inputs.size() + 1;
            for (int i = 0; i < count; i++) input.putScalar(i, Math.sin(0.71 * i + 0.37 * seed) * 0.3);
            inputs.add(input);
        }
        @Override
        public void close() {
            for (INDArray input : inputs) input.close();
            if (laneOutputs != null) for (INDArray output : laneOutputs) output.close();
        }
    }
}
