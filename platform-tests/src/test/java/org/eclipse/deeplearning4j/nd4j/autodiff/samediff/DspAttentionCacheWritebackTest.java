/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.Pointer;
import org.eclipse.deeplearning4j.llm.generation.ModelIOConfig;
import org.eclipse.deeplearning4j.llm.generation.kvcache.UnifiedKvCacheManager;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.BaseND4JTest;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** Caller-visible attention state must survive both migration directions and replay. */
@Slf4j
public class DspAttentionCacheWritebackTest extends BaseND4JTest {
    @Override
    public DataType getDataType() { return DataType.FLOAT; }

    /**
     * Isolates retained CUDA-graph replay with changing external-input contents and caller-owned attention state.
     * It runs stable A warmups until graph capture is complete, then alternates A/B values in the same placeholder arrays. Each
     * call starts from identical K/V bytes and is checked against a fresh slot-by-slot graph. Stable input arrays
     * remove pointer replacement as a confounder; this still does not directly inspect native staging-buffer bytes.
     */
    @ParameterizedTest(name = "retained-attention replay route={1}, tritonGraphCapture={0}")
    @CsvSource({"true,TRITON_CAPTURE", "false,MONOLITHIC_CAPTURE"})
    void alternatingInputsOnRetainedAttentionPlanMatchFreshCacheReferences(
            boolean tritonGraphCapture, String replayRoute) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "requires CUDA and Triton");
        var environment = Nd4j.getEnvironment();
        boolean dynamicPlans = InferenceSession.isDynamicShapePlanEnabled();
        boolean sectionFusion = environment.tritonSectionFusion();
        boolean graphCapture = environment.tritonGraphCapture();
        boolean compileAll = environment.tritonCompileAll();
        boolean consolidatedArgs = environment.tritonConsolidatedArgTable();
        boolean dirtyTracking = environment.tritonArgDirtyTracking();
        boolean mergeSegments = environment.dspFreezeMergeSegments();
        int captureMinExec = environment.tritonCaptureMinExec();
        String forceRecompile = System.getProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE);
        System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE, "true");
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            environment.setTritonSectionFusion(true);
            environment.setTritonGraphCapture(tritonGraphCapture);
            environment.setTritonCompileAll(true);
            environment.setTritonConsolidatedArgTable(true);
            environment.setTritonArgDirtyTracking(true);
            environment.setDspFreezeMergeSegments(true);
            environment.setTritonCaptureMinExec(1);

            try (SameDiff replay = SameDiff.create();
                 INDArray query = Nd4j.zeros(DataType.FLOAT, 1, 1, 1, 2);
                 INDArray key = Nd4j.zeros(DataType.FLOAT, 1, 1, 1, 2);
                 INDArray value = Nd4j.zeros(DataType.FLOAT, 1, 1, 1, 2);
                 INDArray position = Nd4j.scalar(DataType.LONG, 1);
                 INDArray bias = Nd4j.zeros(DataType.FLOAT, 1, 1, 1, 4);
                 INDArray initialKeys = Nd4j.zeros(DataType.FLOAT, 1, 4, 1, 2);
                 INDArray initialValues = Nd4j.zeros(DataType.FLOAT, 1, 4, 1, 2);
                 INDArray replayKeys = Nd4j.zeros(DataType.FLOAT, 1, 4, 1, 2);
                 INDArray replayValues = Nd4j.zeros(DataType.FLOAT, 1, 4, 1, 2)) {
                for (int i = 2; i < 4; i++) {
                    bias.putScalar(i, -10000.0);
                }
                initialKeys.putScalar(0, 0.1);
                initialKeys.putScalar(1, 0.2);
                initialValues.putScalar(0, 0.3);
                initialValues.putScalar(1, 0.6);

                addRetainedAttentionGraph(replay);
                replay.setGraphExecutionMode(GraphExecutionMode.CUDA_GRAPHS);
                replay.setDspAutoCompileEnabled(true);
                replay.setDspNativeAutoCompileEnabled(true);
                replay.compileDynamicShapePlan("out", "probe");
                replay.compileNativeDynamicShapePlan("out", "probe");

                Map<String, INDArray> replayFeeds = new HashMap<>(Map.of(
                        "q", query, "k", key, "v", value, "position", position, "bias", bias));
                replayFeeds.put("keys", replayKeys);
                replayFeeds.put("values", replayValues);
                long planAddress = 0;
                for (int warmup = 0; warmup < 12; warmup++) {
                    assignAttentionInputs(query, key, value, true);
                    String label = replayRoute + "/warmup=" + (warmup + 1) + "/capture=A";
                    assertAttentionMatchesFreshReference(replay, replayFeeds, initialKeys, initialValues,
                            replayKeys, replayValues, label);
                    long currentPlan = DspPlanAssertions.getPlanHandleForQuery(replay).address();
                    if (planAddress == 0) planAddress = currentPlan;
                    else assertEquals(planAddress, currentPlan, label + " must reuse the retained plan");
                }
                DspPlanAssertions.assertTotalGraphReplaysAtLeast(replay, 1,
                        "warmup must reach retained CUDA-graph replay before changing input contents");
                DspPlanAssertions.assertFullyReplaying(replay, "alternating attention inputs");
                DspPlanAssertions.assertOpPresentInPlan(replay, "dot_product_attention_v2",
                        "retained attention replay input refresh");
                log.info("DPA_REPLAY_AB route={} tritonGraphCapture={} plan={}", replayRoute,
                        tritonGraphCapture, DspPlanAssertions.snapshotPlanState(replay));

                for (int call = 0; call < 12; call++) {
                    boolean useA = call % 2 == 0;
                    assignAttentionInputs(query, key, value, useA);
                    String label = replayRoute + "/call=" + (call + 1) + "/capture=" + (useA ? "A" : "B");
                    assertAttentionMatchesFreshReference(replay, replayFeeds, initialKeys, initialValues,
                            replayKeys, replayValues, label);
                    assertEquals(planAddress, DspPlanAssertions.getPlanHandleForQuery(replay).address(),
                            label + " must reuse the retained plan");
                }
                DspPlanAssertions.assertTotalGraphReplaysAtLeast(replay, 1,
                        "alternating attention inputs must remain on retained-plan replay");
                DspPlanAssertions.assertFullyReplaying(replay, "alternating attention inputs");
                DspPlanAssertions.assertNoCaptureFailures(replay, "alternating attention inputs");
                DspPlanAssertions.assertNoMidExecutionRecompiles(replay, "fixed-shape attention replay");
            }
        } finally {
            environment.setTritonCaptureMinExec(captureMinExec);
            environment.setDspFreezeMergeSegments(mergeSegments);
            environment.setTritonArgDirtyTracking(dirtyTracking);
            environment.setTritonConsolidatedArgTable(consolidatedArgs);
            environment.setTritonCompileAll(compileAll);
            environment.setTritonGraphCapture(graphCapture);
            environment.setTritonSectionFusion(sectionFusion);
            InferenceSession.setDynamicShapePlanEnabled(dynamicPlans);
            if (forceRecompile == null) {
                System.clearProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE);
            } else {
                System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE, forceRecompile);
            }
            Nd4j.getExecutioner().commit();
        }
    }

    /**
     * Regression for LFM2.5/GGUF FP16 KV caches paired with FP32 queries (from FusedRoPE) during
     * chunked-prefill merged CUDA graph capture. Previously dot_product_attention_v2 called
     * keys->cast()/values->cast(), allocating temporary full-cache FP32 buffers inside capture and
     * overflowing tl_captureWorkspace (COMPOSITE_CAPTURE_FAILED ... returned KERNEL_FAILURE (50)).
     */
    @Test
    void mixedFloatQueryWithHalfKvCacheCapturesAndReplaysCleanly() {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "requires CUDA and Triton");
        var environment = Nd4j.getEnvironment();
        boolean dynamicPlans = InferenceSession.isDynamicShapePlanEnabled();
        boolean sectionFusion = environment.tritonSectionFusion();
        boolean graphCapture = environment.tritonGraphCapture();
        boolean compileAll = environment.tritonCompileAll();
        boolean consolidatedArgs = environment.tritonConsolidatedArgTable();
        boolean dirtyTracking = environment.tritonArgDirtyTracking();
        boolean mergeSegments = environment.dspFreezeMergeSegments();
        int captureMinExec = environment.tritonCaptureMinExec();
        String forceRecompile = System.getProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE);
        System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE, "true");
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            environment.setTritonSectionFusion(true);
            environment.setTritonGraphCapture(true);
            environment.setTritonCompileAll(true);
            environment.setTritonConsolidatedArgTable(true);
            environment.setTritonArgDirtyTracking(true);
            environment.setDspFreezeMergeSegments(true);
            environment.setTritonCaptureMinExec(1);

            final int chunkLen = 16;
            final int maxKvLen = 8192;
            final int numQHeads = 8;
            final int numKvHeads = 8;
            final int headDim = 64;

            try (SameDiff replay = SameDiff.create();
                 SameDiff reference = SameDiff.create();
                 INDArray query = Nd4j.rand(DataType.FLOAT, 1, chunkLen, numQHeads, headDim).muli(0.25f);
                 INDArray key = Nd4j.rand(DataType.FLOAT, 1, chunkLen, numKvHeads, headDim).muli(0.25f);
                 INDArray value = Nd4j.rand(DataType.FLOAT, 1, chunkLen, numKvHeads, headDim).muli(0.25f);
                 INDArray position = Nd4j.scalar(DataType.LONG, 0L);
                 INDArray bias = Nd4j.zeros(DataType.FLOAT, 1, 1, chunkLen, maxKvLen);
                 INDArray replayKeys = Nd4j.zeros(DataType.HALF, 1, maxKvLen, numKvHeads, headDim);
                 INDArray replayValues = Nd4j.zeros(DataType.HALF, 1, maxKvLen, numKvHeads, headDim);
                 INDArray refKeys = Nd4j.zeros(DataType.HALF, 1, maxKvLen, numKvHeads, headDim);
                 INDArray refValues = Nd4j.zeros(DataType.HALF, 1, maxKvLen, numKvHeads, headDim)) {
                for (SameDiff sd : new SameDiff[]{replay, reference}) {
                    SDVariable q = sd.placeHolder("q", DataType.FLOAT, 1, chunkLen, numQHeads, headDim);
                    SDVariable k = sd.placeHolder("k", DataType.FLOAT, 1, chunkLen, numKvHeads, headDim);
                    SDVariable v = sd.placeHolder("v", DataType.FLOAT, 1, chunkLen, numKvHeads, headDim);
                    SDVariable keys = sd.placeHolder("keys", DataType.HALF, 1, maxKvLen, numKvHeads, headDim);
                    SDVariable values = sd.placeHolder("values", DataType.HALF, 1, maxKvLen, numKvHeads, headDim);
                    SDVariable pos = sd.placeHolder("position", DataType.LONG);
                    SDVariable mask = sd.placeHolder("bias", DataType.FLOAT, 1, 1, chunkLen, maxKvLen);
                    SDVariable scaledQ = q.mul("scaled_q", 1.0f).add("shifted_q", 0.0f);
                    SDVariable attn = sd.nn.dotProductAttentionV2("attn", scaledQ, v, k, null, null,
                            keys, values, pos, mask, 0.0, 0.0, false, false);
                    attn.mul("out", 1.0f);
                }

                replay.setGraphExecutionMode(GraphExecutionMode.CUDA_GRAPHS);
                replay.setDspAutoCompileEnabled(true);
                replay.setDspNativeAutoCompileEnabled(true);
                replay.compileDynamicShapePlan("out");
                replay.compileNativeDynamicShapePlan("out");

                reference.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
                reference.setDspAutoCompileEnabled(false);
                reference.setDspNativeAutoCompileEnabled(false);

                Map<String, INDArray> replayFeeds = new HashMap<>(Map.of(
                        "q", query, "k", key, "v", value,
                        "keys", replayKeys, "values", replayValues,
                        "position", position, "bias", bias));
                Map<String, INDArray> refFeeds = new HashMap<>(Map.of(
                        "q", query, "k", key, "v", value,
                        "keys", refKeys, "values", refValues,
                        "position", position, "bias", bias));

                // Step 0: warmup (chunkOffset=0), Step 1: merged CUDA graph capture (chunkOffset=16),
                // Steps 2-4: steady-state CUDA graph replay (chunkOffset=32, 48, 64).
                for (int step = 0; step < 5; step++) {
                    long chunkOffset = (long) step * chunkLen;
                    position.assign(chunkOffset);
                    position.syncToDevice();
                    Map<String, INDArray> actual = replay.output(replayFeeds, "out");
                    Map<String, INDArray> expected = reference.output(refFeeds, "out");
                    try {
                        float[] expectedFloats = expected.get("out").data().asFloat();
                        float[] actualFloats = actual.get("out").data().asFloat();
                        assertArrayEquals(expectedFloats, actualFloats, 1e-3f,
                                "mixed FP32-query/FP16-KV attention mismatch at chunkOffset=" + chunkOffset);
                    } finally {
                        actual.values().forEach(INDArray::close);
                        expected.values().forEach(INDArray::close);
                    }
                }
                DspPlanAssertions.assertNoCaptureFailures(replay, "mixed FP32-query/FP16-KV capture");
                DspPlanAssertions.assertTotalGraphReplaysAtLeast(replay, 1,
                        "mixed FP32-query/FP16-KV chunked prefill must reach CUDA graph replay");
                DspPlanAssertions.assertFullyReplaying(replay, "mixed FP32-query/FP16-KV chunked prefill");
            }
        } finally {
            environment.setTritonCaptureMinExec(captureMinExec);
            environment.setDspFreezeMergeSegments(mergeSegments);
            environment.setTritonArgDirtyTracking(dirtyTracking);
            environment.setTritonConsolidatedArgTable(consolidatedArgs);
            environment.setTritonCompileAll(compileAll);
            environment.setTritonGraphCapture(graphCapture);
            environment.setTritonSectionFusion(sectionFusion);
            InferenceSession.setDynamicShapePlanEnabled(dynamicPlans);
            if (forceRecompile == null) {
                System.clearProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE);
            } else {
                System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE, forceRecompile);
            }
            Nd4j.getExecutioner().commit();
        }
    }

    private static void assignAttentionInputs(INDArray query, INDArray key, INDArray value, boolean useA) {
        query.putScalar(0, useA ? 0.4 : -0.6);
        query.putScalar(1, useA ? -0.2 : 0.9);
        key.putScalar(0, useA ? 0.75 : 1.5);
        key.putScalar(1, useA ? 1.25 : 0.25);
        value.putScalar(0, useA ? 3.0 : -1.0);
        value.putScalar(1, useA ? 4.0 : 2.5);
    }

    private static void assertAttentionMatchesFreshReference(SameDiff replay, Map<String, INDArray> replayFeeds,
                                                             INDArray initialKeys, INDArray initialValues,
                                                             INDArray replayKeys, INDArray replayValues,
                                                             String label) {
        try (SameDiff fresh = SameDiff.create();
             INDArray freshKeys = Nd4j.zeros(DataType.FLOAT, 1, 4, 1, 2);
             INDArray freshValues = Nd4j.zeros(DataType.FLOAT, 1, 4, 1, 2)) {
            addRetainedAttentionGraph(fresh);
            fresh.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
            fresh.setDspAutoCompileEnabled(false);
            fresh.setDspNativeAutoCompileEnabled(false);
            freshKeys.assign(initialKeys);
            freshValues.assign(initialValues);
            Map<String, INDArray> freshFeeds = new HashMap<>(replayFeeds);
            freshFeeds.put("keys", freshKeys);
            freshFeeds.put("values", freshValues);
            Map<String, INDArray> expected = fresh.output(freshFeeds, "out", "probe");
            try {
                replayKeys.assign(initialKeys);
                replayValues.assign(initialValues);
                Map<String, INDArray> actual = replay.output(replayFeeds, "out", "probe");
                try {
                    String executionState = label + " [planPhase=" + DspPlanAssertions.getPlanPhase(replay)
                            + ", graphReplays=" + DspPlanAssertions.getTotalGraphReplays(replay)
                            + ", frozenExecutions=" + DspPlanAssertions.getFrozenExecCount(replay)
                            + ", topology=" + DspPlanAssertions.snapshotPlanState(replay) + "]";
                    assertArrayEquals(freshKeys.data().asDouble(), replayKeys.data().asDouble(),
                            0.0, executionState + " complete key cache");
                    assertArrayEquals(freshValues.data().asDouble(), replayValues.data().asDouble(),
                            0.0, executionState + " complete value cache");
                    assertArrayEquals(expected.get("out").data().asDouble(),
                            actual.get("out").data().asDouble(), 1e-4, executionState + " output");
                    assertEquals(expected.get("probe").getDouble(0),
                            actual.get("probe").getDouble(0), 1e-4, executionState + " cache-dependent probe");
                } finally {
                    actual.values().forEach(INDArray::close);
                }
            } finally {
                expected.values().forEach(INDArray::close);
            }
        }
    }

    private static void addRetainedAttentionGraph(SameDiff sd) {
        SDVariable q = sd.placeHolder("q", DataType.FLOAT, 1, 1, 1, 2);
        SDVariable k = sd.placeHolder("k", DataType.FLOAT, 1, 1, 1, 2);
        SDVariable v = sd.placeHolder("v", DataType.FLOAT, 1, 1, 1, 2);
        SDVariable keys = sd.placeHolder("keys", DataType.FLOAT, 1, 4, 1, 2);
        SDVariable values = sd.placeHolder("values", DataType.FLOAT, 1, 4, 1, 2);
        SDVariable position = sd.placeHolder("position", DataType.LONG);
        SDVariable bias = sd.placeHolder("bias", DataType.FLOAT, 1, 1, 1, 4);
        SDVariable scaledQuery = q.mul("scaled_query", 1.25).add("shifted_query", 0.125);
        SDVariable attention = sd.nn.dotProductAttentionV2("attention", scaledQuery, v, k, null, null,
                keys, values, position, bias, 1.0, 0.0, false, false);
        attention.mul("scaled_attention", 1.5).add("out", 0.25);
        keys.add(attention.sum()).sum("probe");
    }

    @ParameterizedTest
    @CsvSource({"0,1,FLOAT", "1,0,FLOAT", "0,1,HALF", "1,0,HALF",
            "1,-1,FLOAT", "1,-1,HALF"})
    void retainedCachesAreWrittenAcrossDevices(int callerDevice, int attentionDevice, DataType dtype) {
        checkRetainedCaches(callerDevice, attentionDevice, dtype);
    }

    @ParameterizedTest
    @CsvSource({"0,1,FLOAT", "1,0,FLOAT", "0,1,HALF", "1,0,HALF",
            "1,-1,FLOAT", "1,-1,HALF"})
    void managerCachesAreWrittenAcrossDevices(int callerDevice, int attentionDevice, DataType dtype) {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() >= 2, "requires two accelerator devices");
        int savedDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        Nd4j.getAffinityManager().setDeviceForCurrentThread(callerDevice);
        final int capacity = 17;
        ModelIOConfig.KVCacheNames names = new ModelIOConfig.KVCacheNames(
                java.util.List.of("present.0.key"), java.util.List.of("present.0.value"));
        try (UnifiedKvCacheManager manager = initializedManager(dtype, capacity);
             SameDiff sd = SameDiff.create()) {
            INDArray keys = manager.getStaticKvBuffers().get("past_key_values.0.key");
            INDArray values = manager.getStaticKvBuffers().get("past_key_values.0.value");
            assertEquals(callerDevice, NativeOpsHolder.getInstance().getDeviceNativeOps()
                    .dbDeviceId(keys.data().opaqueBuffer()));
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            SDVariable q = sd.placeHolder("q", dtype, 1, 1, 2);
            SDVariable k = sd.placeHolder("k", dtype, 1, 1, 2);
            SDVariable v = sd.placeHolder("v", dtype, 1, 1, 2);
            SDVariable pastK = sd.placeHolder("past_key_values.0.key", dtype, 1, 1, capacity, 2);
            SDVariable pastV = sd.placeHolder("past_key_values.0.value", dtype, 1, 1, capacity, 2);
            SDVariable mask = sd.placeHolder("mask", dtype, 1, 1, 1, capacity + 1);
            SDVariable placement = sd.placeHolder("placement", dtype, 256);
            SDVariable[] outputs = new org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention(
                    sd, q.add(placement.sum()), k, v, mask, pastK, pastV, 1, 1.0, false).outputVariables();
            String[] outputNames = {"out", "present.0.key", "present.0.value"};
            for (int i = 0; i < outputNames.length; i++) sd.updateVariableNameAndReference(outputs[i], outputNames[i]);
            var plan = sd.compileDynamicShapePlan(outputNames);
            for (var slot : plan.getSlots()) slot.setTargetDeviceId(attentionDevice);
            sd.compileNativeDynamicShapePlan(outputNames);
            double[] expectedK = new double[capacity * 2];
            double[] expectedV = new double[capacity * 2];
            for (int step = 1; step < capacity; step++) {
                assertEquals(step, manager.getCachePosition());
                try (INDArray query = Nd4j.zeros(dtype, 1, 1, 2);
                     INDArray key = Nd4j.createFromArray((float) step, (float) step + 1).castTo(dtype).reshape(1, 1, 2);
                     INDArray value = Nd4j.createFromArray((float) (2 * step), (float) (2 * step + 1)).castTo(dtype).reshape(1, 1, 2);
                     INDArray bias = Nd4j.zeros(dtype, 1, 1, 1, capacity + 1);
                     INDArray weight = Nd4j.zeros(dtype, 256)) {
                    // Concat mode appends the new entry AFTER the full padded past.
                    // Mask unused past slots but retain the appended entry.
                    for (int i = step; i < capacity; i++) bias.putScalar(i, -10000);
                    Map<String, INDArray> feeds = new HashMap<>(Map.of(
                            "q", query, "k", key, "v", value, "mask", bias, "placement", weight));
                    manager.prepareInputs(feeds, sd, 2, true);
                    assertSame(keys, feeds.get("past_key_values.0.key"));
                    assertSame(values, feeds.get("past_key_values.0.value"));
                    Map<String, INDArray> result = sd.output(feeds, outputNames);
                    try {
                        expectedK[step * 2] = step;
                        expectedK[step * 2 + 1] = step + 1;
                        expectedV[step * 2] = 2 * step;
                        expectedV[step * 2 + 1] = 2 * step + 1;
                        double[] expectedOut = new double[2];
                        for (int i = 0; i <= step; i++) {
                            expectedOut[0] += expectedV[i * 2] / (step + 1);
                            expectedOut[1] += expectedV[i * 2 + 1] / (step + 1);
                        }
                        assertArrayEquals(expectedOut, result.get("out").data().asDouble(),
                                dtype == DataType.HALF ? 0.1 : 1e-4, "manager attention step " + step);
                        // Production manager loop: scatter the present outputs, then
                        // retire them. The manager remains the static-buffer owner.
                        manager.scatterNewEntries(result, names);
                        assertEquals(step + 1, manager.getCachePosition());
                        assertArrayEquals(expectedK, keys.data().asDouble(), 0.0, "manager keys step " + step);
                        assertArrayEquals(expectedV, values.data().asDouble(), 0.0, "manager values step " + step);
                        assertSame(keys, manager.getStaticKvBuffers().get("past_key_values.0.key"));
                    } finally {
                        result.values().forEach(INDArray::close);
                    }
                }
            }
            assertTrue(DspPlanAssertions.getTotalGraphReplays(sd) > 0, "manager decode must reach replay");
            DspPlanAssertions.assertNoCaptureFailures(sd, "manager prepare/scatter lifecycle");
            DspPlanAssertions.assertNoMidExecutionRecompiles(sd, "fixed-shape manager decode");
        } finally {
            Nd4j.getAffinityManager().setDeviceForCurrentThread(savedDevice);
        }
    }

    /**
     * Replacing the caller's attention caches after replay is a protected rebind: every
     * capture is invalidated before staging, so the address baked for the replaced caches
     * does not belong to a live graph. The re-warm must use the new caches directly and
     * recapture against them; a REBOUND refresh into the abandoned captured address would
     * copy each whole cache per call until the segments recapture.
     */
    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT", "HALF"})
    void replacedCachesRewarmWithoutReboundTraffic(DataType dtype) {
        try (INDArray firstKeys = Nd4j.zeros(dtype, 1, 4, 1, 2);
             INDArray firstValues = Nd4j.zeros(dtype, 1, 4, 1, 2);
             SameDiff sd = SameDiff.create()) {
            SDVariable q = sd.placeHolder("q", dtype, 1, 1, 1, 2);
            SDVariable k = sd.placeHolder("k", dtype, 1, 1, 1, 2);
            SDVariable v = sd.placeHolder("v", dtype, 1, 1, 1, 2);
            SDVariable keys = sd.placeHolder("keys", dtype, 1, 4, 1, 2);
            SDVariable values = sd.placeHolder("values", dtype, 1, 4, 1, 2);
            SDVariable position = sd.placeHolder("position", DataType.LONG);
            SDVariable bias = sd.placeHolder("bias", dtype, 1, 1, 1, 4);
            sd.nn.dotProductAttentionV2("out", q, v, k, null, null,
                    keys, values, position, bias, 1.0, 0.0, false, false);
            double[] expectedK = new double[8];
            double[] expectedV = new double[8];
            for (int iteration = 0; iteration < 12; iteration++) {
                decodeStep(sd, dtype, firstKeys, firstValues, iteration, expectedK, expectedV);
            }
            DspPlanAssertions.assertTotalGraphReplaysAtLeast(sd, 1,
                    "decode must replay before the caches are replaced");
            var executor = sd.getOrCreateSession().getDynamicShapePlanExecutor();
            NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            Pointer planHandle = executor.getNativePlanHandle();
            long planAddress = planHandle.address();
            Map<String, Long> beforeReplacement = planCounters(nativeOps, planHandle);
            double[] firstKeysSnapshot = firstKeys.data().asDouble();
            double[] firstValuesSnapshot = firstValues.data().asDouble();

            try (INDArray secondKeys = firstKeys.dup();
                 INDArray secondValues = firstValues.dup()) {
                for (int iteration = 12; iteration < 24; iteration++) {
                    decodeStep(sd, dtype, secondKeys, secondValues, iteration, expectedK, expectedV);
                    assertEquals(planAddress, executor.getNativePlanHandle().address(),
                            "same-shape cache replacement must reuse the native plan");
                }
                Map<String, Long> afterReplacement = planCounters(nativeOps, planHandle);
                String stats = nativeOps.getPlanCaptureStats(planHandle);
                for (String transfer : STEADY_ZERO_TRANSFERS) {
                    assertEquals(0L, delta(beforeReplacement, afterReplacement, transfer),
                            "re-warm after cache replacement must add no " + transfer
                                    + "; before=" + beforeReplacement + " stats=[" + stats + "]");
                }
                assertArrayEquals(firstKeysSnapshot, firstKeys.data().asDouble(), 0.0,
                        "replaced key cache must not receive later writes");
                assertArrayEquals(firstValuesSnapshot, firstValues.data().asDouble(), 0.0,
                        "replaced value cache must not receive later writes");
            }
            DspPlanAssertions.assertFullyReplaying(sd, "decode must return to replay after cache replacement");
            DspPlanAssertions.assertNoCaptureFailures(sd, "attention cache replacement");
        }
    }

    /** One cached-attention decode step writing position {@code iteration % 4}. */
    private static void decodeStep(SameDiff sd, DataType dtype, INDArray keyCache, INDArray valueCache,
                                   int iteration, double[] expectedK, double[] expectedV) {
        int pos = iteration % 4;
        expectedK[2 * pos] = iteration + 1;
        expectedK[2 * pos + 1] = iteration + 2;
        expectedV[2 * pos] = 2 * iteration + 1;
        expectedV[2 * pos + 1] = 2 * iteration + 2;
        try (INDArray query = Nd4j.zeros(dtype, 1, 1, 1, 2);
             INDArray key = Nd4j.createFromArray((float) iteration + 1, (float) iteration + 2)
                     .castTo(dtype).reshape(1, 1, 1, 2);
             INDArray value = Nd4j.createFromArray((float) (2 * iteration + 1), (float) (2 * iteration + 2))
                     .castTo(dtype).reshape(1, 1, 1, 2);
             INDArray cachePosition = Nd4j.scalar(DataType.LONG, pos);
             INDArray mask = Nd4j.zeros(dtype, 1, 1, 1, 4)) {
            for (int i = pos + 1; i < 4; i++) mask.putScalar(i, -10000);
            Map<String, INDArray> feeds = new HashMap<>(Map.of("q", query, "k", key, "v", value,
                    "keys", keyCache, "values", valueCache, "position", cachePosition, "bias", mask));
            Map<String, INDArray> result = sd.output(feeds, "out");
            try {
                assertArrayEquals(expectedK, keyCache.data().asDouble(), 0.0, "keys step " + iteration);
                assertArrayEquals(expectedV, valueCache.data().asDouble(), 0.0, "values step " + iteration);
                double[] expectedOut = new double[2];
                for (int i = 0; i <= pos; i++) {
                    expectedOut[0] += expectedV[2 * i] / (pos + 1);
                    expectedOut[1] += expectedV[2 * i + 1] / (pos + 1);
                }
                assertArrayEquals(expectedOut, result.get("out").data().asDouble(),
                        dtype == DataType.HALF ? 0.1 : 1e-4, "attention output step " + iteration);
            } finally {
                result.values().forEach(INDArray::close);
            }
        }
    }

    private static UnifiedKvCacheManager initializedManager(DataType dtype, int capacity) {
        UnifiedKvCacheManager manager = new UnifiedKvCacheManager();
        try (INDArray key = Nd4j.zeros(dtype, 1, 1, 1, 2);
             INDArray value = Nd4j.zeros(dtype, 1, 1, 1, 2)) {
            manager.initializeFromPrefill(Map.of("present.0.key", key, "present.0.value", value),
                    new ModelIOConfig.KVCacheNames(java.util.List.of("present.0.key"),
                            java.util.List.of("present.0.value")), capacity - 1, 1);
            return manager;
        } catch (RuntimeException | Error failure) {
            manager.close();
            throw failure;
        }
    }

    private void checkRetainedCaches(int callerDevice, int attentionDevice, DataType dtype) {
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() >= 2, "requires two accelerator devices");
        int savedDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        // Assigned cases exercise both segment directions. Automatic cases
        // use a larger device-0 feed to keep execution away from the caller cache.
        Nd4j.getAffinityManager().setDeviceForCurrentThread(callerDevice);
        try (INDArray keyCache = Nd4j.zeros(dtype, 1, 4, 1, 2);
             INDArray valueCache = Nd4j.zeros(dtype, 1, 4, 1, 2);
             SameDiff sd = SameDiff.create()) {
            assertEquals(callerDevice, NativeOpsHolder.getInstance().getDeviceNativeOps()
                    .dbDeviceId(keyCache.data().opaqueBuffer()), "initial key cache device");
            assertEquals(callerDevice, NativeOpsHolder.getInstance().getDeviceNativeOps()
                    .dbDeviceId(valueCache.data().opaqueBuffer()), "initial value cache device");
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            SDVariable q = sd.placeHolder("q", dtype, 1, 1, 1, 2);
            SDVariable k = sd.placeHolder("k", dtype, 1, 1, 1, 2);
            SDVariable v = sd.placeHolder("v", dtype, 1, 1, 1, 2);
            SDVariable keys = sd.placeHolder("keys", dtype, 1, 4, 1, 2);
            SDVariable values = sd.placeHolder("values", dtype, 1, 4, 1, 2);
            SDVariable position = sd.placeHolder("position", DataType.LONG);
            SDVariable bias = sd.placeHolder("bias", dtype, 1, 1, 1, 4);
            SDVariable effectiveQuery = attentionDevice < 0
                    ? q.add(sd.placeHolder("placement", dtype, 64).sum()) : q;
            SDVariable out = sd.nn.dotProductAttentionV2("out", effectiveQuery, v, k, null, null,
                    keys, values, position, bias, 1.0, 0.0, false, false);
            // A subsequent reader on the other device must see the writer's
            // publication. It must not reclassify the state as input-only.
            keys.add(out.sum()).sum("probe");
            var plan = sd.compileDynamicShapePlan("out", "probe");
            plan.assignDevices(Map.of(0, 1L, 1, 1L));
            for (var slot : plan.getSlots()) {
                slot.setTargetDeviceId(attentionDevice < 0 ? -1
                        : "dot_product_attention_v2".equals(slot.getOpName())
                                ? attentionDevice : 1 - attentionDevice);
            }
            sd.compileNativeDynamicShapePlan("out", "probe");
            {
                double[] expectedK = new double[8];
                double[] expectedV = new double[8];
                // Steady-state transfer accounting: once a step has replayed, a
                // following replayed step of the same plan with the same captured
                // segments must add no REBOUND copy, no REBOUND write-back and no
                // state copy-in of the retained caches.
                Map<String, Long> previousCounters = null;
                long previousPlanAddress = 0L;
                int previousReplays = 0;
                int previousSegments = -1;
                int steadyIterations = 0;
                for (int iteration = 0; iteration < 16; iteration++) {
                    int pos = iteration % 4;
                    expectedK[2 * pos] = iteration + 1;
                    expectedK[2 * pos + 1] = iteration + 2;
                    expectedV[2 * pos] = 2 * iteration + 1;
                    expectedV[2 * pos + 1] = 2 * iteration + 2;
                    try (INDArray query = Nd4j.zeros(dtype, 1, 1, 1, 2);
                         INDArray key = Nd4j.createFromArray((float) iteration + 1, (float) iteration + 2)
                                 .castTo(dtype).reshape(1, 1, 1, 2);
                         INDArray value = Nd4j.createFromArray((float) (2 * iteration + 1), (float) (2 * iteration + 2))
                                 .castTo(dtype).reshape(1, 1, 1, 2);
                         INDArray cachePosition = Nd4j.scalar(DataType.LONG, pos);
                         INDArray mask = Nd4j.zeros(dtype, 1, 1, 1, 4);
                         INDArray placement = Nd4j.zeros(dtype, 64)) {
                        for (int i = pos + 1; i < 4; i++) mask.putScalar(i, -10000);
                        Map<String, INDArray> feeds = new HashMap<>(Map.of("q", query, "k", key, "v", value,
                                "keys", keyCache, "values", valueCache, "position", cachePosition, "bias", mask));
                        if (attentionDevice < 0) feeds.put("placement", placement);
                        Map<String, INDArray> result = sd.output(feeds, "out", "probe");
                        try {
                            if (attentionDevice < 0) {
                                assertEquals(0, Nd4j.getAffinityManager().getDeviceForCurrentThread(),
                                        "automatic placement must exercise remote caller state");
                            }
                            assertArrayEquals(expectedK, keyCache.data().asDouble(), 0.0, "retained keys " + iteration);
                            assertArrayEquals(expectedV, valueCache.data().asDouble(), 0.0, "retained values " + iteration);
                            double[] expectedOut = new double[2];
                            for (int i = 0; i <= pos; i++) {
                                expectedOut[0] += expectedV[2 * i] / (pos + 1);
                                expectedOut[1] += expectedV[2 * i + 1] / (pos + 1);
                            }
                            double tolerance = dtype == DataType.HALF ? 0.1 : 1e-4;
                            assertArrayEquals(expectedOut, result.get("out").data().asDouble(), tolerance);
                            double expectedProbe = Arrays.stream(expectedK).sum()
                                    + 8 * (expectedOut[0] + expectedOut[1]);
                            assertEquals(expectedProbe, result.get("probe").getDouble(0),
                                    dtype == DataType.HALF ? 2.0 : 1e-3);
                            var executor = sd.getOrCreateSession().getDynamicShapePlanExecutor();
                            var nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
                            for (String name : new String[]{"keys", "values"}) {
                                int index = Arrays.asList(executor.getCurrentPlan().getExternalInputKeys()).indexOf(name);
                                assertTrue(nativeOps.getPlanIsExternalInputVariable(executor.getNativePlanHandle(), index));
                                assertFalse(nativeOps.getPlanIsExternalInputPlaceholder(executor.getNativePlanHandle(), index));
                                INDArray caller = name.equals("keys") ? keyCache : valueCache;
                                assertSame(caller, executor.getExternalInputsSnapshot()[index],
                                        "Java must preserve caller state");
                                // Writable state lives on the device that writes it in place:
                                // the attention device when assigned, else the device the
                                // unassigned plan executes on (the thread's device).
                                int stateHome = attentionDevice >= 0 ? attentionDevice
                                        : Nd4j.getAffinityManager().getDeviceForCurrentThread();
                                assertEquals(stateHome, nativeOps.dbDeviceId(caller.data().opaqueBuffer()),
                                        name + " state must be homed on its consumer device (caller device "
                                                + callerDevice + ")");
                            }
                            Pointer planHandle = executor.getNativePlanHandle();
                            Map<String, Long> counters = planCounters(nativeOps, planHandle);
                            int replays = DspPlanAssertions.getTotalGraphReplays(sd);
                            int segments = DspPlanAssertions.getCapturedGraphSegmentCount(sd);
                            if (previousCounters != null && previousReplays > 0 && replays > previousReplays
                                    && segments == previousSegments
                                    && planHandle.address() == previousPlanAddress) {
                                steadyIterations++;
                                String stats = nativeOps.getPlanCaptureStats(planHandle);
                                for (String transfer : STEADY_ZERO_TRANSFERS) {
                                    assertEquals(0L, delta(previousCounters, counters, transfer),
                                            "steady replayed step " + iteration + " must add no " + transfer
                                                    + " (no avoidable per-step KV copy); previous="
                                                    + previousCounters + " stats=[" + stats + "]");
                                }
                                // The state is homed on its writer, so the only state transfer
                                // left is the probe's cross-device READ of the key cache: one
                                // copy-in of the freshly written keys per step when the probe
                                // runs on the other device, none when everything is co-located.
                                // The read-only replica is never written back.
                                long expectedStateCopies = attentionDevice >= 0 ? 1L : 0L;
                                long keyCacheBytes = keyCache.data().length() * keyCache.data().getElementSize();
                                assertEquals(expectedStateCopies, delta(previousCounters, counters, "stateCopies"),
                                        "steady replayed step " + iteration + " state copy-ins; previous="
                                                + previousCounters + " stats=[" + stats + "]");
                                assertEquals(expectedStateCopies * keyCacheBytes,
                                        delta(previousCounters, counters, "stateCopyBytes"),
                                        "steady replayed step " + iteration + " state copy-in bytes; previous="
                                                + previousCounters + " stats=[" + stats + "]");
                            }
                            previousCounters = counters;
                            previousPlanAddress = planHandle.address();
                            previousReplays = replays;
                            previousSegments = segments;
                        } finally {
                            result.values().forEach(INDArray::close);
                        }
                    }
                }
                assertTrue(DspPlanAssertions.getTotalGraphReplays(sd) > 0, "stable state replicas must permit replay");
                assertTrue(steadyIterations > 0, "the retained-cache loop must reach steady-state replay "
                        + "(consecutive replayed steps on one plan and capture set) to prove zero per-step "
                        + "KV transfers");
                DspPlanAssertions.assertNoCaptureFailures(sd, "attention state writeback");
                DspPlanAssertions.assertNoMidExecutionRecompiles(sd, "fixed-shape attention writeback");
            }
        } finally {
            Nd4j.getAffinityManager().setDeviceForCurrentThread(savedDevice);
        }
    }

    /**
     * Transfers a steady replayed step must not add: writable state lives on its consumer
     * device, so neither REBOUND traffic nor a state write-back may recur per step.
     */
    private static final String[] STEADY_ZERO_TRANSFERS = {"reboundCopies", "reboundCopyBytes",
            "reboundWritebacks", "reboundWritebackBytes", "stateWritebacks", "stateWritebackBytes"};

    /** Every counter the steady assertions read; getPlanCaptureStats must expose each. */
    private static final String[] REQUIRED_COUNTERS = {"reboundCopies", "reboundCopyBytes",
            "reboundWritebacks", "reboundWritebackBytes", "stateWritebacks", "stateWritebackBytes",
            "stateCopies", "stateCopyBytes"};

    /** Integer {@code key=value} counters of getPlanCaptureStats ('|' or space separated). */
    private static Map<String, Long> planCounters(NativeOps nativeOps, Pointer planHandle) {
        String stats = nativeOps.getPlanCaptureStats(planHandle);
        assertNotNull(stats, "getPlanCaptureStats returned null");
        Map<String, Long> counters = new LinkedHashMap<>();
        for (String token : stats.trim().split("[|\\s]+")) {
            int separator = token.indexOf('=');
            if (separator <= 0) continue;
            String value = token.substring(separator + 1);
            if (value.matches("[0-9]+")) counters.put(token.substring(0, separator), Long.parseLong(value));
        }
        for (String required : REQUIRED_COUNTERS) {
            assertTrue(counters.containsKey(required),
                    "getPlanCaptureStats does not expose " + required + "=: " + stats);
        }
        return counters;
    }

    private static long delta(Map<String, Long> before, Map<String, Long> after, String counter) {
        return after.get(counter) - before.get(counter);
    }
}
