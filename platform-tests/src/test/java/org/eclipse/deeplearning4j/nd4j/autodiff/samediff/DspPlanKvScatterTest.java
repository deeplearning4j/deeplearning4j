/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.OpaqueNDArray;

import java.lang.ref.Reference;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/** Run unchanged with the CPU, CUDA and Vulkan artifacts after their canonical installs. */
class DspPlanKvScatterTest {
    private static final String KEY = "present_key", VALUE = "present_value";
    private static final String[] OUTPUTS = {KEY, VALUE};
    private static final String[] TRANSFERS = {"reboundCopies", "reboundCopyBytes", "reboundWritebacks",
            "reboundWritebackBytes", "stateCopies", "stateCopyBytes", "stateWritebacks", "stateWritebackBytes"};

    @ParameterizedTest
    @CsvSource({"FLOAT,c", "FLOAT,f", "HALF,c", "HALF,f"})
    void planScatterContentsPositionSentinelsAndNoSteadyTransfers(DataType dtype, char order) {
        final int batch = 2, heads = 2, capacity = 7, dim = 3;
        NativeOps ops = Nd4j.getNativeOps();
        // Offset, non-contiguous destination views, in both memory orders. Verify
        // the ENTIRE parents, including all untouched cache rows and borders.
        try (INDArray keys = Nd4j.create(dtype, new long[]{batch + 2, heads, capacity + 2, dim + 2}, order).assign(-1234);
             INDArray values = Nd4j.create(dtype, new long[]{batch + 2, heads, capacity + 2, dim + 2}, order).assign(-2048);
             INDArray keyInput = Nd4j.create(dtype, batch, heads, 2, dim).assign(11);
             INDArray valueInput = Nd4j.create(dtype, batch, heads, 2, dim).assign(23);
             INDArray position = Nd4j.createFromArray(0L);
             SameDiff sd = SameDiff.create()) {
            INDArray keyCache = cacheView(keys, batch, capacity, dim);
            INDArray valueCache = cacheView(values, batch, capacity, dim);
            for (int b = 0; b < batch; b++) for (int h = 0; h < heads; h++) for (int d = 0; d < dim; d++) {
                keyInput.putScalar(new long[]{b, h, 0, d}, -17);
                valueInput.putScalar(new long[]{b, h, 0, d}, -19);
            }
            sd.placeHolder("k", dtype, batch, heads, 2, dim).add(KEY, 0.0);
            sd.placeHolder("v", dtype, batch, heads, 2, dim).add(VALUE, 0.0);
            Map<String, INDArray> feeds = Map.of("k", keyInput, "v", valueInput);
            DynamicShapePlan javaPlan = sd.compileDynamicShapePlan(OUTPUTS);
            Map<String, INDArray> outputs = null;
            for (int i = 0; i < 8; i++) outputs = sd.output(feeds, OUTPUTS);
            DspHandle handle = sd.dsp();
            DynamicShapePlanExecutor executor = sd.getOrCreateSession().getDynamicShapePlanExecutor();
            assertNotNull(executor);
            assertTrue(handle.isCompiled());
            Pointer nativePlan = handle.getNativePlanHandle();

            // Compare against the same steady replay without scatter. No position
            // read, output readback, or input mutation occurs in either interval.
            Map<String, Long> baselineBefore = counters(ops, nativePlan);
            for (int i = 0; i < 3; i++) handle.replay(feeds);
            Map<String, Long> baselineAfter = counters(ops, nativePlan);
            // Also measure 1-step raw executeSteadyStatePlan on an explicit stream
            // before scatter so the steady-stream assertion below compares apples to apples
            // (handle.replay includes a Java executioner commit(), whereas raw
            // executeSteadyStatePlan does not).
            Pointer stream = handle.createTestStream();
            String backend = Nd4j.getBackend().getClass().getName().toLowerCase(Locale.ROOT);
            if (backend.contains("jcublas") || backend.contains("cuda") || backend.contains("vulkan")) {
                assertNotNull(stream, "device backend must expose a real test stream");
                assertFalse(stream.isNull(), "device backend returned a null test stream");
            }
            try {
                Map<String, Long> beforeBaselineSteady = counters(ops, nativePlan);
                assertEquals(0, ops.executeSteadyStatePlan(nativePlan, executor.getCachedOpContext(), stream),
                        ops.lastErrorMessage());
                Map<String, Long> afterBaselineSteady = counters(ops, nativePlan);
                long baselineSteadyWaits = delta(beforeBaselineSteady, afterBaselineSteady, "hostWaits");

                LongPointer positionPtr = positionPointer(ops, position);
                executor.configureNativePlanKvScatter(outputs, javaPlan,
                        Map.of(KEY, keyCache, VALUE, valueCache), positionPtr);
                assertEquals(0, handle.kvCachePosition());
                // Admit the helper's device descriptors before measuring steady work.
                handle.replay(feeds);
                executor.resetNativePlanKvPosition(0);
                assertEquals(0, handle.kvCachePosition());
                Map<String, Long> scatterBefore = counters(ops, nativePlan);
                for (int i = 0; i < 3; i++) handle.replay(feeds);
                Map<String, Long> scatterAfter = counters(ops, nativePlan);
                long baselineWaits = delta(baselineBefore, baselineAfter, "hostWaits");
                assertEquals(baselineWaits,
                        delta(scatterBefore, scatterAfter, "hostWaits"),
                        "plan-owned scatter must add no per-step host wait / position readback");
                for (String counter : TRANSFERS) {
                    assertEquals(0L, delta(scatterBefore, scatterAfter, counter),
                            "steady plan-owned scatter must add no KV " + counter);
                }
                assertEquals(3, handle.kvCachePosition(), "advance exactly once after all pairs, including fast replay");
                assertCacheParent(keys, batch, heads, capacity, dim, 3, 11, -1234);
                assertCacheParent(values, batch, heads, capacity, dim, 3, 23, -2048);
                // Native decode uses executeSteadyStatePlan on an explicit stream.
                // CPU has no device stream (null); both device artifacts return a
                // real stream. Reset/get ran on the default stream, exercising the
                // runtime's writer-event/queue handoff without a per-step drain.
                Map<String, Long> beforeSteady = counters(ops, nativePlan);
                assertEquals(0, ops.executeSteadyStatePlan(nativePlan, executor.getCachedOpContext(), stream),
                        ops.lastErrorMessage());
                Map<String, Long> afterSteady = counters(ops, nativePlan);
                assertEquals(baselineSteadyWaits, delta(beforeSteady, afterSteady, "hostWaits"),
                        "steady scatter added a host wait");
                for (String counter : TRANSFERS) assertEquals(0L, delta(beforeSteady, afterSteady, counter), counter);
                assertEquals(4, handle.kvCachePosition(), "explicit-stream steady step advances once");
                assertCacheParent(keys, batch, heads, capacity, dim, 4, 11, -1234);
                assertCacheParent(values, batch, heads, capacity, dim, 4, 23, -2048);
            } finally {
                handle.destroyTestStream(stream);
            }
            DspPlanAssertions.assertNoCaptureFailures(sd, "plan-owned checked KV scatter");
            Reference.reachabilityFence(keyCache);
            Reference.reachabilityFence(valueCache);
        }
    }

    @ParameterizedTest
    @CsvSource({"FLOAT", "HALF"})
    void planScatterOverflowAndMissingSetupFailExplicitly(DataType dtype) {
        NativeOps ops = Nd4j.getNativeOps();
        final int capacity = 3;
        try (INDArray keyInput = Nd4j.create(dtype, 1, 1, 1, 2).assign(7);
             INDArray valueInput = Nd4j.create(dtype, 1, 1, 1, 2).assign(9);
             INDArray keyCache = Nd4j.create(dtype, 1, 1, capacity, 2).assign(-1234);
             INDArray valueCache = Nd4j.create(dtype, 1, 1, capacity, 2).assign(-2048);
             INDArray position = Nd4j.createFromArray(0L);
             SameDiff sd = SameDiff.create()) {
            sd.placeHolder("k", dtype, 1, 1, 1, 2).add(KEY, 0.0);
            sd.placeHolder("v", dtype, 1, 1, 1, 2).add(VALUE, 0.0);
            Map<String, INDArray> feeds = Map.of("k", keyInput, "v", valueInput);
            DynamicShapePlan javaPlan = sd.compileDynamicShapePlan(OUTPUTS);
            Map<String, INDArray> outputs = sd.output(feeds, OUTPUTS);
            var executor = sd.getOrCreateSession().getDynamicShapePlanExecutor();
            var handle = sd.dsp();
            Pointer nativePlan = handle.getNativePlanHandle();
            LongPointer positionPtr = positionPointer(ops, position);
            Map<String, INDArray> caches = Map.of(KEY, keyCache, VALUE, valueCache);
            assertThrows(IllegalStateException.class, () -> executor.resetNativePlanKvPosition(0), "unconfigured reset");
            assertThrows(IllegalArgumentException.class,
                    () -> executor.configureNativePlanKvScatter(outputs, javaPlan, Map.of(KEY, keyCache), positionPtr),
                    "one missing static buffer must not partially configure the plan");
            assertThrows(IllegalArgumentException.class,
                    () -> executor.configureNativePlanKvScatter(Map.of(KEY, outputs.get(KEY)), javaPlan, caches, positionPtr),
                    "one missing present output must not silently skip a KV pair");
            assertThrows(IllegalArgumentException.class,
                    () -> executor.configureNativePlanKvScatter(outputs, javaPlan, caches, null), "missing position");
            int keySlot = javaPlan.getOutputNameToSlotIndex().get(KEY);
            ops.configurePlanKvScatter(nativePlan, new int[]{keySlot}, new Pointer[]{null}, 1,
                    dtype.toInt(), 1, 1, capacity, 2, positionPtr);
            assertNotEquals(0, ops.lastErrorCode(), "native missing KV buffer must fail");
            assertTrue(ops.lastErrorMessage().contains("KV"), ops.lastErrorMessage());
            Pointer rawKeyCache = OpaqueNDArray.rawNDArrayPointer(OpaqueNDArray.fromINDArray(keyCache));
            ops.configurePlanKvScatter(nativePlan, new int[]{-1},
                    new Pointer[]{rawKeyCache}, 1, dtype.toInt(), 1, 1, capacity, 2, positionPtr);
            assertNotEquals(0, ops.lastErrorCode(), "native invalid present slot must fail");
            ops.configurePlanKvScatter(nativePlan, new int[]{keySlot},
                    new Pointer[]{rawKeyCache}, 1, dtype.toInt(), 1, 1, capacity, 2,
                    (LongPointer) null);
            assertNotEquals(0, ops.lastErrorCode(), "native missing position must fail");
            // The raw calls above report through the sticky native error; consume it as
            // the executor wrappers do so it is not attributed to the next native call.
            ops.clearLastError();
            position.assign(-1);
            ops.dbSyncToSpecial(position.data().opaqueBuffer());
            assertThrows(IllegalStateException.class,
                    () -> executor.configureNativePlanKvScatter(outputs, javaPlan, caches, positionPtr),
                    "initial device position outside the cache must fail explicitly");
            position.assign(0);
            ops.dbSyncToSpecial(position.data().opaqueBuffer());
            executor.configureNativePlanKvScatter(outputs, javaPlan, caches, positionPtr);
            assertThrows(IllegalStateException.class, () -> executor.resetNativePlanKvPosition(-1));
            assertThrows(IllegalStateException.class, () -> executor.resetNativePlanKvPosition(capacity));
            executor.resetNativePlanKvPosition(capacity - 1);
            handle.replay(feeds);
            assertEquals(capacity, handle.kvCachePosition(), "last legal slot advances to the one-past-end position");
            try (INDArray expectedKeys = keyCache.dup(); INDArray expectedValues = valueCache.dup()) {
                // CPU can report at execute; devices can report at the next
                // nonblocking poll. Explicit position read must always surface
                // the sticky range diagnostic, never turn it into a success.
                try { handle.replay(feeds); } catch (RuntimeException immediateFailure) {
                    assertTrue(immediateFailure.getMessage().contains("KV"), immediateFailure.getMessage());
                }
                IllegalStateException failure = assertThrows(IllegalStateException.class, handle::kvCachePosition);
                assertTrue(failure.getMessage().contains("outside"), failure.getMessage());
                assertArrayEquals(expectedKeys.data().asDouble(), keyCache.data().asDouble(), 0.0, "overflow changed keys");
                assertArrayEquals(expectedValues.data().asDouble(), valueCache.data().asDouble(), 0.0, "overflow changed values");
                // A failed reset must not clear the sticky device error.
                assertThrows(IllegalStateException.class, () -> executor.resetNativePlanKvPosition(-1));
                assertThrows(IllegalStateException.class, handle::kvCachePosition);
                executor.resetNativePlanKvPosition(0);
                assertEquals(0, handle.kvCachePosition(), "valid reset clears sticky status on the execution stream");
            }
        } finally {
            ops.clearLastError();
        }
    }

    private static LongPointer positionPointer(NativeOps ops, INDArray position) {
        ops.dbSyncToSpecial(position.data().opaqueBuffer());
        OpaqueNDArray opaque = OpaqueNDArray.fromINDArray(position);
        Pointer pointer = ops.getOpaqueNDArraySpecialBufferNoSync(opaque);
        if (pointer == null || pointer.isNull()) pointer = ops.getOpaqueNDArrayPrimaryBufferNoSync(opaque);
        assertNotNull(pointer);
        assertFalse(pointer.isNull());
        return new LongPointer(pointer);
    }

    private static INDArray cacheView(INDArray parent, int batch, int capacity, int dim) {
        return parent.get(NDArrayIndex.interval(1, batch + 1), NDArrayIndex.all(),
                NDArrayIndex.interval(1, capacity + 1), NDArrayIndex.interval(1, dim + 1));
    }

    private static void assertCacheParent(INDArray parent, int batch, int heads, int capacity,
                                          int dim, int written, double payload, double sentinel) {
        double[] expected = new double[(batch + 2) * heads * (capacity + 2) * (dim + 2)];
        int index = 0;
        for (int b = 0; b < batch + 2; b++) for (int h = 0; h < heads; h++)
            for (int s = 0; s < capacity + 2; s++) for (int d = 0; d < dim + 2; d++) {
                boolean touched = b >= 1 && b <= batch && s >= 1 && s <= written && d >= 1 && d <= dim;
                expected[index++] = touched ? payload : sentinel;
            }
        try (INDArray contiguous = parent.dup('c')) {
            assertArrayEquals(expected, contiguous.data().asDouble(), 0.0, "KV contents or untouched parent sentinel");
        }
    }

    private static Map<String, Long> counters(NativeOps ops, Pointer plan) {
        String stats = ops.getPlanCaptureStats(plan);
        assertNotNull(stats);
        Map<String, Long> values = new LinkedHashMap<>();
        for (String token : stats.trim().split("[|\\s]+")) {
            int separator = token.indexOf('=');
            if (separator > 0 && token.substring(separator + 1).matches("[0-9]+")) {
                values.put(token.substring(0, separator), Long.parseLong(token.substring(separator + 1)));
            }
        }
        assertTrue(values.containsKey("hostWaits"), "missing hostWaits counter: " + stats);
        for (String name : TRANSFERS) assertTrue(values.containsKey(name), "missing " + name + ": " + stats);
        return values;
    }

    private static long delta(Map<String, Long> before, Map<String, Long> after, String name) {
        return after.get(name) - before.get(name);
    }
}
