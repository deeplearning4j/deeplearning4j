/*
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;
import org.eclipse.deeplearning4j.llm.generation.SameDiffMemoryUtils;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.BaseND4JTest;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.OpaqueContext;
import org.nd4j.nativeblas.OpaqueNDArray;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;
import static org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutorTestAccess.*;

/**
 * Every route that retires a DSP executor's cross-device constant replica must free it: a plan
 * change (with the outgoing plan freed or parked), a session reset, a page reset and executor
 * close. A retired replica is still bound as an external input, so closing the replica cache
 * without unbinding it first skipped it as a protected caller input and dropped it unfreed.
 *
 * <p>The next execution must bind a fresh replica without replaying a capture taken over the
 * freed one, and closing the graph must find every plan-cache lease returned, including the
 * lease a parked plan holds of its own.</p>
 *
 * <p>Requires two CUDA devices; every test is skipped otherwise.</p>
 */
public class DspConstantReplicaCloseTest extends BaseND4JTest {

    private static final int REPLAY_ITERATIONS = 10;
    private static final int WIDTH = 64;
    private static final Pattern PLAN_CACHE_CLEAR =
            Pattern.compile("PLAN_CACHE_CLEAR: deleting=[0-9]+ leasedRemaining=([0-9]+)");

    private enum Route { PLAN_CHANGE, PARKED_PLAN_CHANGE, CLOSE_WHILE_PARKED, SESSION_RESET, PAGE_RESET, EXECUTOR_CLOSE }

    /** A warmed plan: the replica it bound, its native handle and its segments' replay counts. */
    private static final class WarmPlan {
        final INDArray replica;
        final long handle;
        final int[] segmentReplays;

        WarmPlan(INDArray replica, long handle, int[] segmentReplays) {
            this.replica = replica;
            this.handle = handle;
            this.segmentReplays = segmentReplays;
        }
    }

    @Override
    public DataType getDataType() {
        return DataType.FLOAT;
    }

    @Override
    public long getTimeoutMilliseconds() {
        return 10 * 60 * 1000L;
    }

    /**
     * Switching plans frees the outgoing plan's replica. Switching back resumes the outgoing
     * plan from the native cache, which must not replay its captures over the freed replica.
     */
    @ParameterizedTest(name = "viewOfBias={0}")
    @ValueSource(booleans = {false, true})
    public void testPlanChangeFreesOutgoingReplica(boolean viewOfBias) {
        run(Route.PLAN_CHANGE, viewOfBias);
    }

    /**
     * The same with a prefill plan, which is parked under a lease of its own instead of freed.
     * Restoring it must rebind a fresh replica and leave a single lease to return.
     */
    @ParameterizedTest(name = "viewOfBias={0}")
    @ValueSource(booleans = {false, true})
    public void testParkedPlanChangeFreesReplicaAndReturnsLeases(boolean viewOfBias) {
        run(Route.PARKED_PLAN_CHANGE, viewOfBias);
    }

    /** Executor close must return the lease of a plan that is still parked. */
    @Test
    public void testCloseWhileParkedReturnsParkedLease() {
        run(Route.CLOSE_WHILE_PARKED, false);
    }

    @Test
    public void testSessionResetFreesReplica() {
        run(Route.SESSION_RESET, false);
    }

    @Test
    public void testPageResetFreesReplica() {
        run(Route.PAGE_RESET, false);
    }

    @Test
    public void testExecutorCloseFreesReplica() {
        run(Route.EXECUTOR_CLOSE, false);
    }

    private void run(Route route, boolean viewOfBias) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "requires CUDA");
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() == 2, "requires two CUDA devices");
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        int diagMask = nativeOps.dspDiagGetEnabledMask(), diagLevel = nativeOps.dspDiagGetLevel();
        boolean parks = route == Route.PARKED_PLAN_CHANGE || route == Route.CLOSE_WHILE_PARKED;
        // Only a prefill plan, one producing lm_logits_last, is parked when the executor leaves it.
        String first = parks ? "lm_logits_last" : "out";
        String second = parks ? "lm_logits" : "out2";
        String label = route + (viewOfBias ? " under a view" : "");
        float[] biasValues = new float[WIDTH];
        for (int i = 0; i < WIDTH; i++) biasValues[i] = 0.25f * (i + 1);
        SameDiff sd = null;
        List<INDArray> owned = new ArrayList<>();
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            // MEMORY records the native plan cache's lease events.
            DspDiagnostics.setCategories(diagMask | DspDiagnostics.MEMORY);
            DspDiagnostics.clear();
            // The bias constant lives on device 1; every slot executes on device 0.
            Nd4j.getAffinityManager().setDeviceForCurrentThread(1);
            INDArray bias = Nd4j.create(biasValues,
                    viewOfBias ? new long[]{WIDTH} : new long[]{1, WIDTH}, DataType.FLOAT);
            owned.add(bias);
            nativeOps.dbSyncToSpecial(bias.data().opaqueBuffer());
            assertEquals(1, nativeOps.dbDeviceId(bias.data().opaqueBuffer()));
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            Nd4j.getRandom().setSeed(42);
            INDArray weight = Nd4j.rand(DataType.FLOAT, WIDTH, WIDTH).muli(0.1);
            INDArray x = Nd4j.rand(DataType.FLOAT, 8, WIDTH);
            INDArray localBias = Nd4j.create(biasValues, new long[]{1, WIDTH}, DataType.FLOAT);
            INDArray product = x.mmul(weight);
            INDArray expectedFirst = product.dup().addiRowVector(localBias);
            INDArray expectedSecond = product.dup().subiRowVector(localBias);
            owned.addAll(List.of(weight, x, localBias, product, expectedFirst, expectedSecond));
            sd = SameDiff.create();
            SDVariable in = sd.placeHolder("x", DataType.FLOAT, -1, WIDTH);
            SDVariable b = sd.constant("b", bias);
            SDVariable rowBias = viewOfBias ? b.reshape(1, WIDTH) : b;
            SDVariable h = in.mmul(sd.constant("w", weight));
            // Distinct ops: plans that serialize identically are adopted without a plan change.
            h.add(first, rowBias);
            h.sub(second, rowBias);
            for (String output : List.of(first, second)) {
                DynamicShapePlan plan = sd.compileDynamicShapePlan(output);
                if (viewOfBias) {
                    assertTrue(Arrays.stream(plan.getSlots()).anyMatch(s -> "reshape".equals(s.getOpName())),
                            "the bias must feed a reshape slot of " + output);
                }
                for (var slot : plan.getSlots()) slot.setTargetDeviceId(0);
            }
            sd.compileNativeDynamicShapePlan(first);

            List<String> leaked = new ArrayList<>();
            List<INDArray> retired = new ArrayList<>();
            WarmPlan last = warm(sd, nativeOps, bias, first, x, expectedFirst, label + ": " + first, retired, null);
            DynamicShapePlanExecutor executor = sd.getOrCreateSession().getDynamicShapePlanExecutor();
            switch (route) {
                case PLAN_CHANGE:
                case PARKED_PLAN_CHANGE:
                case CLOSE_WHILE_PARKED: {
                    WarmPlan outgoing = last;
                    if (parks) {
                        assertTrue(pinnedPlanHandlesByIdentity(executor).containsValue(outgoing.handle),
                                label + ": the prefill plan must hold a lease to be parked");
                    }
                    retired.add(outgoing.replica);
                    last = warm(sd, nativeOps, bias, second, x, expectedSecond, label + ": " + second, retired, null);
                    if (!outgoing.replica.wasClosed()) leaked.add("PLAN_CHANGED to " + second);
                    assertEquals(parks ? 1 : 0, retainedFrozenPlanCount(executor),
                            label + ": only the prefill plan is parked when the executor leaves it");
                    assertTrue(allRetainedFrozenPlansIndependent(executor),
                            label + ": a parked plan must hold a lease of its own");
                    if (route == Route.CLOSE_WHILE_PARKED) break;
                    WarmPlan other = last;
                    retired.add(other.replica);
                    last = warm(sd, nativeOps, bias, first, x, expectedFirst, label + ": back to " + first,
                            retired, outgoing);
                    if (!other.replica.wasClosed()) leaked.add("PLAN_CHANGED back to " + first);
                    assertEquals(outgoing.handle, last.handle, label + ": " + first
                            + " must resume its cached native plan, whose captures saw the retired replica");
                    assertEquals(0, retainedFrozenPlanCount(executor),
                            label + ": resuming a parked plan must consume its parked record");
                    break;
                }
                case SESSION_RESET:
                case PAGE_RESET: {
                    WarmPlan reset = last;
                    retired.add(reset.replica);
                    if (route == Route.SESSION_RESET) {
                        executor.initialize(executor.getCurrentPlan());
                    } else {
                        executor.resetForNextPage();
                    }
                    if (!reset.replica.wasClosed()) leaked.add(route.name());
                    last = warm(sd, nativeOps, bias, first, x, expectedFirst, label + ": after the reset",
                            retired, reset);
                    break;
                }
                case EXECUTOR_CLOSE:
                    break;
            }
            DspPlanAssertions.assertNoCaptureFailures(sd, label);
            String beforeClose = DspDiagnostics.getJsonReport();
            DspDiagnostics.clear();
            SameDiff closing = sd;
            sd = null;
            closing.close();
            if (!last.replica.wasClosed()) leaked.add("executor close");
            String atClose = DspDiagnostics.getJsonReport();
            assertAll(label,
                    () -> assertEquals(List.of(), leaked, "every route that retires a replica must free it"),
                    () -> assertFalse(beforeClose.contains("event=UNPIN_NOT_PINNED"),
                            "a plan lease was returned twice"),
                    () -> assertLeasesReturned(atClose));
        } finally {
            try {
                if (sd != null) sd.close();
            } finally {
                for (INDArray array : owned) SameDiffMemoryUtils.safeClose(array);
                InferenceSession.setDynamicShapePlanEnabled(originalDsp);
                Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
                DspDiagnostics.setCategories(diagMask);
                DspDiagnostics.setLevel(diagLevel);
                SameDiffMemoryUtils.reclaimClosedGraphResources();
            }
        }
    }

    /**
     * Runs {@code output} until it replays a live capture, then checks the replica bound for it.
     * {@code resumed} is an earlier state of the same native plan whose captures saw a replica
     * retired since: the first call must not replay them.
     */
    private static WarmPlan warm(SameDiff sd, NativeOps nativeOps, INDArray bias, String output, INDArray x,
                                 INDArray expected, String label, List<INDArray> retired, WarmPlan resumed) {
        for (int call = 0; call < REPLAY_ITERATIONS; call++) {
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            INDArray got = sd.output(Map.of("x", x), output).get(output);
            try {
                assertTrue(expected.equalsWithEps(got, 1e-4), label + " call " + call);
            } finally {
                SameDiffMemoryUtils.safeClose(got);
            }
            if (call > 0 || resumed == null || handleAddress(sd) != resumed.handle) continue;
            // A segment's replay count belongs to its current capture, so it restarts once the
            // capture is invalidated, even when the fresh replica landed at the freed addresses.
            for (int s = 0; s < resumed.segmentReplays.length; s++) {
                int now = DspPlanAssertions.getSegmentReplayCount(sd, s);
                assertTrue(resumed.segmentReplays[s] == 0 || now <= resumed.segmentReplays[s],
                        label + ": segment " + s + " replayed a capture taken over the retired replica ("
                                + resumed.segmentReplays[s] + " -> " + now + " replays)");
            }
        }
        DynamicShapePlanExecutor executor = sd.getOrCreateSession().getDynamicShapePlanExecutor();
        assertTrue(executor.isShapesFrozen(), label + " must reach the frozen fast path");
        int biasIndex = Arrays.asList(executor.getCurrentPlan().getExternalInputKeys()).indexOf("b");
        assertTrue(biasIndex >= 0, label + ": the bias constant must be an external input");
        INDArray replica = nativeConstantReplicas(executor).get(biasIndex);
        assertNotNull(replica, label + " must migrate the device-1 bias");
        assertNotSame(bias, replica);
        assertFalse(replica.wasClosed());
        for (INDArray old : retired) assertNotSame(old, replica, label + " kept a retired replica");
        assertEquals(0, nativeOps.dbDeviceId(replica.data().opaqueBuffer()));
        assertEquals(1, nativeOps.dbDeviceId(bias.data().opaqueBuffer()),
                "migration must copy the caller's constant, not move it");
        INDArray[] inputs = executor.getExternalInputsSnapshot();
        assertTrue(DynamicShapePlanExecutor.areExternalInputsReusable(inputs),
                label + ": every bound external input must be open");
        assertSame(replica, inputs[biasIndex]);
        OpaqueContext ctx = executor.getCachedOpContext();
        // Borrowed from the context: no deallocator, so never close it.
        OpaqueNDArray bound = nativeOps.getInputArrayNative(ctx, biasIndex);
        assertEquals(nativeArray(replica.getOrCreateOpaqueNDArray()), nativeArray(bound),
                label + ": the native context must bind the live replica");
        int[] segmentReplays = new int[nativeOps.getPlanSegmentCount(DspPlanAssertions.getPlanHandleForQuery(sd))];
        for (int s = 0; s < segmentReplays.length; s++) {
            segmentReplays[s] = DspPlanAssertions.getSegmentReplayCount(sd, s);
        }
        assertTrue(Arrays.stream(segmentReplays).anyMatch(r -> r > 0), label + " must end on a live capture");
        return new WarmPlan(replica, handleAddress(sd), segmentReplays);
    }

    /** Closing the graph clears its plan cache, which must find no plan still leased. */
    private static void assertLeasesReturned(String report) {
        Matcher clear = PLAN_CACHE_CLEAR.matcher(report);
        List<String> leasedRemaining = new ArrayList<>();
        while (clear.find()) leasedRemaining.add(clear.group(1));
        assertFalse(leasedRemaining.isEmpty(), "closing the graph must clear its plan cache");
        assertTrue(leasedRemaining.stream().allMatch("0"::equals),
                "plan leases outstanding at each cache clear: " + leasedRemaining);
        assertFalse(report.contains("freeNativePlanCache: refused"), "the plan cache outlived a leaked lease");
        assertFalse(report.contains("event=UNPIN_NOT_PINNED"), "a plan lease was returned twice at close");
    }

    private static long handleAddress(SameDiff sd) {
        Pointer handle = sd.getOrCreateSession().getDynamicShapePlanExecutor().getNativePlanHandle();
        return handle == null || handle.isNull() ? 0 : handle.address();
    }

    /**
     * The {@code sd::NDArray*} behind a wrapper. OpaqueNDArray is a JavaCPP {@code @ByVal}
     * handle: {@code address()} is the cell holding the pointer, and every native call that
     * returns one allocates a new cell.
     */
    private static long nativeArray(OpaqueNDArray handle) {
        return handle == null || handle.isNull() ? 0 : new LongPointer(handle).get(0L);
    }
}
