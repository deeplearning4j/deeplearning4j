/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.PagedKvAppend;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** End-to-end parity for the shared two-sink paged KV family on each registered execution lane. */
@NativeTag
@Tag(TagNames.SAMEDIFF)
@Tag(TagNames.FULL_CI)
@Tag("dsp")
public class PagedKvAppendCentralParityTest {
    private static final LaneUnderTest[] LANES = {
            LaneUnderTest.CPU_MLIR,
            LaneUnderTest.TRITON,
            LaneUnderTest.NVRTC,
            LaneUnderTest.PTX,
            LaneUnderTest.VULKAN
    };

    private static Stream<Arguments> laneCases() {
        return Arrays.stream(LANES).map(Arguments::of);
    }

    @ParameterizedTest(name = "pagedAppendBothPools_{0}")
    @MethodSource("laneCases")
    public void writesBothPoolsAndRefreshesRuntimeMetadataAcrossReplay(LaneUnderTest lane) {
        lane.requireRunnable();
        boolean previousDynamicPlan = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        LaneUnderTest.LanePin pin = null;
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            SDVariable keyPool = sd.placeHolder("keyPool", DataType.DOUBLE, 4, 2, 1, 2);
            SDVariable valuePool = sd.placeHolder("valuePool", DataType.BFLOAT16, 4, 2, 1, 2);
            SDVariable newKeys = sd.placeHolder("newKeys", DataType.HALF, 4, 2, 1, 2);
            SDVariable newValues = sd.placeHolder("newValues", DataType.DOUBLE, 4, 2, 1, 2);
            SDVariable pageTables = sd.placeHolder("pageTables", DataType.INT, 4, 2);
            SDVariable contextLens = sd.placeHolder("contextLens", DataType.INT, 4);
            SDVariable keyPoolOutput = new PagedKvAppend(sd, keyPool, valuePool, newKeys, newValues,
                    pageTables, contextLens, 2).outputVariables()[0];
            List<String> outputNames = Arrays.asList(keyPoolOutput.name(), valuePool.name());
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> firstFeeds = feeds(
                    values(DataType.DOUBLE, 0.13, 4, 2, 1, 2),
                    values(DataType.BFLOAT16, 0.27, 4, 2, 1, 2),
                    values(DataType.HALF, 0.49, 4, 2, 1, 2),
                    values(DataType.DOUBLE, 0.71, 4, 2, 1, 2),
                    Nd4j.createFromArray(new int[][]{{0, 1}, {0, 1}, {2, 0}, {0, 3}}),
                    Nd4j.createFromArray(new int[]{0, 2, 0, 2}));
            Map<String, INDArray> firstExpected = expectedPools(firstFeeds);
            // Pinned before the first, compiling call, by the verdict the contract holds the lane to.
            pin = lane.pinForVerdict(sd, "paged_kv_append", DataType.DOUBLE, lane.name());
            try {
                sd.output(firstFeeds, outputNames); // warm-up and native plan compilation
            } catch (RuntimeException failure) {
                throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey("paged_kv_append"), lane.name());
            }
            DspHandle handle = sd.dsp();
            String verdict = lane.coverageVerdict("paged_kv_append", DataType.DOUBLE);
            assertTrue(!"DECLINE".equals(verdict), lane.coverageContext(
                    "paged_kv_append must be admitted from the shared row", "paged_kv_append", DataType.DOUBLE, verdict));
            lane.assertCoverageContract(sd, "paged_kv_append", DataType.DOUBLE,
                    () -> sd.output(firstFeeds, outputNames),
                    result -> assertPools(result, firstExpected, keyPoolOutput.name(), valuePool.name()),
                    "paged append first metadata set / " + lane.name());

            Map<String, INDArray> secondFeeds = feeds(
                    values(DataType.DOUBLE, 0.19, 4, 2, 1, 2),
                    values(DataType.BFLOAT16, 0.33, 4, 2, 1, 2),
                    values(DataType.HALF, 0.83, 4, 2, 1, 2),
                    values(DataType.DOUBLE, 1.17, 4, 2, 1, 2),
                    Nd4j.createFromArray(new int[][]{{0, 2}, {-1, 1}, {4, 0}, {0, 1}}),
                    Nd4j.createFromArray(new int[]{2, 0, 0, 4}));
            Map<String, INDArray> secondExpected = expectedPools(secondFeeds);
            Map<String, INDArray> secondResult = DspPlanCompilation.executeUntilLaneExecuted(
                    handle, () -> sd.output(secondFeeds, outputNames),
                    "paged append refreshed page/context metadata / " + lane.name());
            assertPools(secondResult, secondExpected, keyPoolOutput.name(), valuePool.name());
        } finally {
            if (pin != null) pin.close();
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDynamicPlan);
        }
    }

    /**
     * The plan gives output 0 a buffer that survives between calls and that nothing pre-fills, so a
     * program that does not carry the whole key pool into it returns what the previous call left
     * there. Consecutive calls therefore never share feeds: each changes the key pool and moves the
     * appended entries to other slots (one step appends nothing at all), and the lane's output 0 must
     * equal the native op's bit for bit in every element, the ones no entry touches included.
     */
    @ParameterizedTest(name = "pagedAppendCarriesKeyPool_{0}")
    @MethodSource("laneCases")
    public void carriesEveryKeyPoolElementWhenFeedsChangeBetweenInvocations(LaneUnderTest lane) {
        lane.requireRunnable();
        List<CarryStep> steps = carrySteps();
        boolean previousDynamicPlan = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        LaneUnderTest.LanePin pin = null;
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            List<String> outputNames = declarePagedAppend(sd);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            AtomicInteger issued = new AtomicInteger();
            Supplier<CarryCall> nextCall = () -> {
                CarryStep step = steps.get(issued.getAndIncrement() % steps.size());
                return new CarryCall(step, sd.output(step.feeds, outputNames));
            };
            // Pinned before the first, compiling call, by the verdict the contract holds the lane to.
            pin = lane.pinForVerdict(sd, "paged_kv_append", DataType.DOUBLE, lane.name());
            try {
                nextCall.get(); // warm-up and native plan compilation
            } catch (RuntimeException failure) {
                throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey("paged_kv_append"), lane.name());
            }
            DspHandle handle = sd.dsp();
            String verdict = lane.coverageVerdict("paged_kv_append", DataType.DOUBLE);
            assertTrue(!"DECLINE".equals(verdict), lane.coverageContext(
                    "paged_kv_append must be admitted from the shared row", "paged_kv_append", DataType.DOUBLE, verdict));
            lane.assertCoverageContract(sd, "paged_kv_append", DataType.DOUBLE, nextCall,
                    settled -> assertCarried(settled, outputNames, "paged append carry, first lane call / " + lane.name()),
                    "paged append carries the key pool / " + lane.name());

            for (int i = 0; i < steps.size(); i++) {
                CarryCall replayed = DspPlanCompilation.executeUntilLaneExecuted(
                        handle, nextCall, "paged append carry after changed feeds / " + lane.name());
                assertCarried(replayed, outputNames, "paged append carry, call " + i + " after the first / " + lane.name());
            }
        } finally {
            if (pin != null) pin.close();
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDynamicPlan);
        }
    }

    private static Map<String, INDArray> feeds(INDArray keyPool, INDArray valuePool, INDArray newKeys,
                                                INDArray newValues, INDArray pageTables, INDArray contextLens) {
        Map<String, INDArray> feeds = new HashMap<>();
        feeds.put("keyPool", keyPool);
        feeds.put("valuePool", valuePool);
        feeds.put("newKeys", newKeys);
        feeds.put("newValues", newValues);
        feeds.put("pageTables", pageTables);
        feeds.put("contextLens", contextLens);
        return feeds;
    }

    private static Map<String, INDArray> expectedPools(Map<String, INDArray> feeds) {
        INDArray expectedKeys = feeds.get("keyPool").dup('c');
        INDArray expectedValues = feeds.get("valuePool").dup('c');
        INDArray keys = feeds.get("newKeys");
        INDArray values = feeds.get("newValues");
        INDArray pageTables = feeds.get("pageTables");
        INDArray contextLens = feeds.get("contextLens");
        for (long batch = 0; batch < keys.size(0); batch++) {
            for (long token = 0; token < keys.size(1); token++) {
                long position = contextLens.getLong(batch) + token;
                long logicalBlock = position / 2;
                if (logicalBlock < 0 || logicalBlock >= pageTables.size(1)) continue;
                long physicalBlock = pageTables.getLong(batch, logicalBlock);
                if (physicalBlock < 0 || physicalBlock >= expectedKeys.size(0)) continue;
                long offset = position % 2;
                for (long head = 0; head < keys.size(2); head++) {
                    for (long dim = 0; dim < keys.size(3); dim++) {
                        expectedKeys.putScalar(new long[]{physicalBlock, offset, head, dim},
                                keys.getDouble(batch, token, head, dim));
                        expectedValues.putScalar(new long[]{physicalBlock, offset, head, dim},
                                values.getDouble(batch, token, head, dim));
                    }
                }
            }
        }
        Map<String, INDArray> expected = new HashMap<>();
        expected.put("keyPool", expectedKeys);
        expected.put("valuePool", expectedValues);
        return expected;
    }

    private static void assertPools(Map<String, INDArray> actual, Map<String, INDArray> expected,
                                    String keyOutputName, String valuePoolName) {
        INDArray keyOutput = actual.get(keyOutputName);
        INDArray valuePool = actual.get(valuePoolName);
        assertEquals(DataType.DOUBLE, keyOutput.dataType());
        assertEquals(DataType.BFLOAT16, valuePool.dataType());
        assertArrayEquals(expected.get("keyPool"), keyOutput, "key pool output view");
        assertArrayEquals(expected.get("valuePool"), valuePool, "mutated value pool input");
    }

    private static void assertArrayEquals(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context);
        assertEquals(expected.length(), actual.length(), context);
        for (long i = 0; i < expected.length(); i++) {
            assertEquals(expected.getDouble(i), actual.getDouble(i), context + " element " + i);
        }
    }

    private static INDArray values(DataType type, double base, long... shape) {
        long length = 1;
        for (long extent : shape) length = Math.multiplyExact(length, extent);
        double[] data = new double[Math.toIntExact(length)];
        for (int i = 0; i < data.length; i++) data[i] = base + (i + 1) * 0.071;
        return Nd4j.createFromArray(data).castTo(type).reshape(shape).dup('c');
    }

    /** Values k / 16 for consecutive k from {@code first}: exact in every floating type the op touches. */
    private static INDArray exactValues(DataType type, int first, long... shape) {
        long length = 1;
        for (long extent : shape) length = Math.multiplyExact(length, extent);
        double[] data = new double[Math.toIntExact(length)];
        for (int i = 0; i < data.length; i++) data[i] = (first + i) / 16.0;
        return Nd4j.createFromArray(data).castTo(type).reshape(shape).dup('c');
    }

    /** A key pool of doubles no narrower type represents, with a negative zero among them. */
    private static INDArray keyPoolValues(double base) {
        INDArray pool = values(DataType.DOUBLE, base, 4, 2, 1, 2);
        pool.putScalar(new long[]{1, 0, 0, 1}, -0.0);
        return pool;
    }

    /** The placeholders and the op under test; returns the names of the key pool output and of the in-place value pool. */
    private static List<String> declarePagedAppend(SameDiff sd) {
        SDVariable keyPool = sd.placeHolder("keyPool", DataType.DOUBLE, 4, 2, 1, 2);
        SDVariable valuePool = sd.placeHolder("valuePool", DataType.BFLOAT16, 4, 2, 1, 2);
        SDVariable newKeys = sd.placeHolder("newKeys", DataType.HALF, 4, 2, 1, 2);
        SDVariable newValues = sd.placeHolder("newValues", DataType.DOUBLE, 4, 2, 1, 2);
        SDVariable pageTables = sd.placeHolder("pageTables", DataType.INT, 4, 2);
        SDVariable contextLens = sd.placeHolder("contextLens", DataType.INT, 4);
        SDVariable keyPoolOutput = new PagedKvAppend(sd, keyPool, valuePool, newKeys, newValues,
                pageTables, contextLens, 2).outputVariables()[0];
        return Arrays.asList(keyPoolOutput.name(), valuePool.name());
    }

    /** One set of feeds, the key pool output the native op returns for it and the pools the op semantics give. */
    private static final class CarryStep {
        final Map<String, INDArray> feeds;
        final INDArray nativeKeyPool;
        final Map<String, INDArray> expected;

        CarryStep(Map<String, INDArray> feeds, INDArray nativeKeyPool, Map<String, INDArray> expected) {
            this.feeds = feeds;
            this.nativeKeyPool = nativeKeyPool;
            this.expected = expected;
        }
    }

    /** One executed call: the step whose feeds it ran and the results it returned. */
    private static final class CarryCall {
        final CarryStep step;
        final Map<String, INDArray> result;

        CarryCall(CarryStep step, Map<String, INDArray> result) {
            this.step = step;
            this.result = result;
        }
    }

    /**
     * Four feed sets over a four-block pool whose appended entries land in different slots: block 1
     * only; blocks 3, 1 and 2; no slot at all (a page id past the pool, a negative page id and logical
     * blocks past the page table); then blocks 2, 0, 3 and 1. Each carries its own key pool.
     */
    private static List<CarryStep> carrySteps() {
        int[][][] pageTables = {
                {{1, 0}, {-1, 0}, {0, 0}, {0, 0}},
                {{3, 2}, {1, 2}, {0, 0}, {0, 0}},
                {{0, 1}, {7, 0}, {-3, 0}, {3, 2}},
                {{2, 0}, {1, 3}, {0, 2}, {3, 1}}};
        int[][] contextLens = {{0, 0, 4, 4}, {0, 1, 5, 5}, {4, 0, 0, 6}, {1, 2, 4, 3}};
        List<Map<String, INDArray>> feedSets = new ArrayList<>();
        for (int step = 0; step < pageTables.length; step++) {
            feedSets.add(feeds(
                    keyPoolValues(0.13 + 0.41 * step),
                    exactValues(DataType.BFLOAT16, 16 * step + 1, 4, 2, 1, 2),
                    values(DataType.HALF, 0.49 + 0.29 * step, 4, 2, 1, 2),
                    exactValues(DataType.DOUBLE, 64 + 16 * step, 4, 2, 1, 2),
                    Nd4j.createFromArray(pageTables[step]),
                    Nd4j.createFromArray(contextLens[step])));
        }
        List<INDArray> nativeOutputs = nativeKeyPools(feedSets);
        List<CarryStep> steps = new ArrayList<>();
        for (int step = 0; step < feedSets.size(); step++) {
            Map<String, INDArray> expected = expectedPools(feedSets.get(step));
            assertBitwiseEqual(expected.get("keyPool"), nativeOutputs.get(step),
                    "native key pool output against the op semantics, step " + step);
            steps.add(new CarryStep(feedSets.get(step), nativeOutputs.get(step), expected));
        }
        return steps;
    }

    /**
     * Output 0 of the native op for each feed set: eager execution with the dynamic shape plan off,
     * on copies so the feeds stay as they were created.
     */
    private static List<INDArray> nativeKeyPools(List<Map<String, INDArray>> feedSets) {
        boolean previousDynamicPlan = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            String keyPoolOutput = declarePagedAppend(reference).get(0);
            List<INDArray> keyPools = new ArrayList<>();
            for (Map<String, INDArray> feeds : feedSets) {
                Map<String, INDArray> copies = new HashMap<>();
                for (Map.Entry<String, INDArray> feed : feeds.entrySet()) {
                    copies.put(feed.getKey(), feed.getValue().dup('c'));
                }
                keyPools.add(reference.output(copies, keyPoolOutput).get(keyPoolOutput).dup('c'));
            }
            return keyPools;
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDynamicPlan);
        }
    }

    private static void assertCarried(CarryCall call, List<String> outputNames, String context) {
        INDArray keyOutput = call.result.get(outputNames.get(0));
        INDArray valuePool = call.result.get(outputNames.get(1));
        assertEquals(DataType.DOUBLE, keyOutput.dataType(), context);
        assertEquals(DataType.BFLOAT16, valuePool.dataType(), context);
        assertBitwiseEqual(call.step.nativeKeyPool, keyOutput, context + ": key pool output against native");
        assertBitwiseEqual(call.step.expected.get("valuePool"), valuePool, context + ": mutated value pool input");
    }

    /** Equal dtype, shape and raw bit pattern of every element of a rank-4 pool (a negative zero is not a zero). */
    private static void assertBitwiseEqual(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context);
        assertTrue(Arrays.equals(expected.shape(), actual.shape()),
                context + ": shape " + Arrays.toString(actual.shape()) + " instead of " + Arrays.toString(expected.shape()));
        for (long block = 0; block < expected.size(0); block++) {
            for (long slot = 0; slot < expected.size(1); slot++) {
                for (long head = 0; head < expected.size(2); head++) {
                    for (long dim = 0; dim < expected.size(3); dim++) {
                        long wanted = Double.doubleToRawLongBits(expected.getDouble(block, slot, head, dim));
                        long got = Double.doubleToRawLongBits(actual.getDouble(block, slot, head, dim));
                        assertEquals(wanted, got, context + " [" + block + ", " + slot + ", " + head + ", " + dim
                                + "] expected bits " + Long.toHexString(wanted) + " but was " + Long.toHexString(got));
                    }
                }
            }
        }
    }
}
