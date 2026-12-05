/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.function.Predicate;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * A pool trim on one thread must not host-synchronize a stream another thread has begun capturing: the sync is an
 * illegal operation on a capturing stream and invalidates the owner's capture, and the pool swallowed the error
 * (INC-d7726c13d4fd). The hook body (dtmControl operation 23) and the claim API land together, so there is no hook-only
 * tree; the pre-fix behaviour is pinned by CudaPoolCaptureClaimSourcePinTest (source reading). Every case below is a
 * GREEN check on the fixed tree. There is no switch that disables the claim.
 *
 * <p>What each case asserts on the fixed tree:
 * <pre>
 *   holdWithoutForeignTrimSurvives (control)      the hook is sound: an untouched capture ends cleanly
 *   foreignTrimDoesNotInvalidateOwnersCapture     survived == 1 (the trim does not sync a capturing stream)
 *   ownerReclaimsItsPendingFreeAfterForeignTrim   same, plus the owner's reclaim returns the pending free
 *   case 4  reclaimDecidedBeforeTheBeginNeverOverlapsIt (the window)
 *                                                 the claim blocks until A's sync returned; the capture survives;
 *                                                  counters (claimed, in-flight) read as modelled
 *   case 5  claimedForeignCaptureIsNotSyncedByTheFreeingThread (x2: reclaimed afterwards by the freeing / capturing thread)
 *                                                 survived == 1, and the claim path is pinned: skippedClaimed +1,
 *                                                  skippedCapturing +0, entry tracked, depth 0, reclaimed
 * </pre>
 * Case 4 is the TOCTOU: A's reclaim decision (admission, capture query negative) precedes B's begin and A's sync is still in
 * flight when B begins, held there by the stream gate. The begin must not return while that sync is in flight: the first
 * assertion reports it through the host-side observation (the begin returned while the gate was blocking).
 * Case 5 is the schedule of ruling D1's text: the capture is already open when A trims.
 *
 * <p>Case 4 schedule (deterministic through the gate; on the fixed tree through the in-flight counter):
 * <pre>
 *   A: freeShared; armGate (S: pool free, then a host function that blocks)
 *   A: trimMemoryPool            -> its sync of S is in flight (gate blocking)
 *   B: beginGuarded              -> claims first; must NOT return while A's sync is in flight
 *   test: openGate               -> A's sync returns -> B's claim returns -> B's capture opens
 * </pre>
 * Case 5 schedule:
 * <pre>
 *   A: freeShared                      B: await freed; beginGuarded (claim S, then capture S)
 *   A: await captureOpen; trimMemoryPool   B: await trimmed; end hold; then A or B reclaims
 * </pre>
 * Every hold goes through {@code dtmControl} operation 23, the only hook that returns with a capture still open.
 */
@Tag("cuda-only")
@Isolated("Changes native thread device and owns a stream capture")
public class CudaPoolForeignTrimCaptureTest {
    private static final int POOL_CAPTURE_HOLD = 23;
    private static final int BEGIN_OWN = 0;
    private static final int END = 1;
    private static final int ABANDON = 2;
    private static final int FREE_SHARED = 3;
    private static final int BEGIN_GUARDED = 4;
    private static final int STATS = 5;
    private static final int DESTROY_SHARED = 6;
    private static final int ARM_GATE = 7;
    private static final int OPEN_GATE = 8;
    private static final int NO_SCOPE = 0;
    // END slots
    private static final int SURVIVED = 0;
    private static final int END_CAPTURE_CODE = 1;
    private static final int USED_BEFORE = 2;
    private static final int USED_AFTER_OWNER_RECLAIM = 3;
    private static final int CLAIM_DEPTH_LEFT = 5;
    // BEGIN_GUARDED slots
    private static final int BEGIN_GATE_BLOCKING = 1;
    // STATS slots (slot 0 is unused)
    private static final int ST_TRACKED = 1;
    private static final int ST_CLAIMED = 2;
    private static final int ST_IN_FLIGHT = 3;
    private static final int ST_SKIPPED_CLAIMED = 4;
    private static final int ST_SKIPPED_CAPTURING = 5;
    private static final int ST_GATE_BLOCKING = 6;
    private static final int ST_CLAIM_FAULTS = 8;
    private static final long FREED_BYTES = 1L << 20;
    private static final long WAIT_SECONDS = 60;
    // How long a begin that should be blocked is observed.
    private static final long OBSERVE_MILLIS = 500;

    private NativeOps ops;
    private int device;
    private ExecutorService threadA;
    private ExecutorService threadB;
    private volatile boolean holdMayBeOpenOnA;
    private volatile boolean holdMayBeOpenOnB;
    private volatile boolean sharedMayExist;

    @BeforeEach
    void setUp() {
        assumeTrue("CUDA".equalsIgnoreCase(Nd4j.getExecutioner().getEnvironmentInformation().getProperty("backend")));
        ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assumeTrue(ops.getAvailableDevices() >= 1, "Needs a CUDA device");
        // Whatever device is current for the test thread; the hook and the trim both receive it explicitly.
        double[] slots = new double[16];
        assertEquals("", ops.dtmControl(19, 0, 0, 0, NO_SCOPE, slots));
        device = (int) slots[0];
        threadA = Executors.newSingleThreadExecutor(runnable -> new Thread(runnable, "pool-thread-a"));
        threadB = Executors.newSingleThreadExecutor(runnable -> new Thread(runnable, "pool-thread-b"));
    }

    @AfterEach
    void tearDown() throws Exception {
        // The gate must open before anything waits for a stream, and a hold is thread-local state: abandon it on the
        // thread that opened it.
        if (ops != null && sharedMayExist) hook(OPEN_GATE);
        if (threadA != null && holdMayBeOpenOnA) {
            threadA.submit(() -> hook(ABANDON)).get(WAIT_SECONDS, TimeUnit.SECONDS);
        }
        if (threadB != null && holdMayBeOpenOnB) {
            threadB.submit(() -> hook(ABANDON)).get(WAIT_SECONDS, TimeUnit.SECONDS);
        }
        if (ops != null && sharedMayExist) hook(DESTROY_SHARED);
        // A hook call that threw (a refused claim, or any failed step) leaves the native error state of the thread that
        // made it set (code 1 plus the message). That state lives in the thread's ContextBuffers (thread_local,
        // LaunchContext.cu:62), so it is cleared on every thread this test used, before the executors stop; otherwise
        // it leaks into the next op's pre-check on that thread (InferenceSession.consumeNativeErrorAfterFailure exists
        // for the same reason). NativeOps.clearLastError(), NativeOps.java:637.
        if (ops != null) {
            if (threadA != null) threadA.submit(() -> ops.clearLastError()).get(WAIT_SECONDS, TimeUnit.SECONDS);
            if (threadB != null) threadB.submit(() -> ops.clearLastError()).get(WAIT_SECONDS, TimeUnit.SECONDS);
            ops.clearLastError();
        }
        if (threadA != null) threadA.shutdownNow();
        if (threadB != null) threadB.shutdownNow();
    }

    /** Control: the hook itself is sound. No foreign thread acts, so the capture survives before and after the fix. */
    @Test
    void holdWithoutForeignTrimSurvives() throws Exception {
        double[] slots = runOwnedSchedule(false);
        assertEquals(1.0, slots[SURVIVED], "an untouched capture must end cleanly, EndCapture code " + slots[END_CAPTURE_CODE]);
    }

    /** The foreign trim must not synchronize the owner's capturing stream, which would invalidate the capture. */
    @Test
    void foreignTrimDoesNotInvalidateOwnersCapture() throws Exception {
        double[] slots = runOwnedSchedule(true);
        assertEquals(1.0, slots[SURVIVED],
                "a trim on another thread invalidated the owner's capture; cudaStreamEndCapture returned code "
                        + (int) slots[END_CAPTURE_CODE]);
        assertEquals(0.0, slots[END_CAPTURE_CODE], "cudaStreamEndCapture code");
    }

    /**
     * Nothing is dropped: after a foreign trim that left the owner's entry alone, the owner's own reclaim at its
     * boundary still returns the freed megabyte to the pool.
     */
    @Test
    void ownerReclaimsItsPendingFreeAfterForeignTrim() throws Exception {
        double[] slots = runOwnedSchedule(true);
        assertEquals(1.0, slots[SURVIVED], "capture survived");
        assertTrue(slots[USED_AFTER_OWNER_RECLAIM] < slots[USED_BEFORE] + FREED_BYTES,
                "the owner's reclaim must give the pending free back: used before=" + (long) slots[USED_BEFORE]
                        + " after=" + (long) slots[USED_AFTER_OWNER_RECLAIM]);
    }

    /**
     * Case 4 (ruling D1, the window). A frees on S and its trim is deciding to sync S: the sync is in flight, held there by
     * the stream gate, when B begins the capture. The begin (claim first) must not return before A's sync returned;
     * afterwards the capture survives. A begin that returns while the gate is still blocking is the failure the first
     * assertion reports.
     */
    @Test
    void reclaimDecidedBeforeTheBeginNeverOverlapsIt() throws Exception {
        final double faultsBefore = hook(STATS)[ST_CLAIM_FAULTS];
        Future<?> freed = threadA.submit(() -> {
            hook(FREE_SHARED);
            sharedMayExist = true;
            hook(ARM_GATE);
        });
        freed.get(WAIT_SECONDS, TimeUnit.SECONDS);

        // A's trim blocks in cudaStreamSynchronize(S) once S's earlier work (the pool free) ran into the gate.
        awaitStats(s -> s[ST_GATE_BLOCKING] == 1.0, "the host function to hold S");
        Future<?> trim = threadA.submit(() -> ops.trimMemoryPool(device));
        awaitStats(s -> s[ST_IN_FLIGHT] >= 1, "A's host sync of S to be in flight");
        assertFalse(trim.isDone(), "A's trim must be blocked behind the gate");

        holdMayBeOpenOnB = true;
        Future<double[]> begin = threadB.submit(() -> hook(BEGIN_GUARDED));
        double[] early = tryGet(begin, OBSERVE_MILLIS);
        assertNull(early, () -> "BeginCapture of S returned while a pool host sync of S was still in flight (gate blocking at"
                + " return: " + (early[BEGIN_GATE_BLOCKING] == 1.0) + ", A's trim done: " + trim.isDone() + ")");

        double[] stats = hook(STATS);
        assertEquals(1.0, stats[ST_CLAIMED], "the claim registers first and then waits");
        assertTrue(stats[ST_IN_FLIGHT] >= 1, "A's sync must still be in flight while the claim waits");
        assertEquals(faultsBefore, stats[ST_CLAIM_FAULTS], "no re-entrant claim was refused");

        hook(OPEN_GATE);
        trim.get(WAIT_SECONDS, TimeUnit.SECONDS);
        begin.get(WAIT_SECONDS, TimeUnit.SECONDS);
        double[] settled = hook(STATS);
        assertEquals(0.0, settled[ST_IN_FLIGHT], "no pool sync may be in flight once the claim returned");
        assertEquals(1.0, settled[ST_CLAIMED], "the claim is held while B captures");
        assertEquals(0.0, settled[ST_TRACKED], "A's reclaim, which synced S before the claim took effect, untracked it");
        double[] end = threadB.submit(() -> hook(END)).get(WAIT_SECONDS, TimeUnit.SECONDS);
        holdMayBeOpenOnB = false;
        assertEquals(1.0, end[SURVIVED], "B's capture was invalidated, EndCapture code " + (int) end[END_CAPTURE_CODE]);
        assertEquals(0.0, end[END_CAPTURE_CODE], "cudaStreamEndCapture code");
        assertEquals(0.0, end[CLAIM_DEPTH_LEFT], "the claim must be fully released after EndCapture");
    }

    /**
     * Case 5 (ruling D1's text). Thread A frees on S, thread B claims S and begins capturing it, and A (the owner of the
     * entry) trims. A must not synchronize S: B's capture survives; the skip is a CLAIM skip and not a capture-query skip
     * (a claimed stream is neither synchronized nor queried), the entry stays tracked, and once B ended the capture the
     * entry is reclaimed by whichever thread reclaims.
     */
    @ParameterizedTest(name = "reclaimed afterwards by the {0}")
    @ValueSource(strings = {"freeing thread", "capturing thread"})
    void claimedForeignCaptureIsNotSyncedByTheFreeingThread(String reclaimer) throws Exception {
        CountDownLatch freed = new CountDownLatch(1);
        CountDownLatch captureOpen = new CountDownLatch(1);
        CountDownLatch trimmed = new CountDownLatch(1);
        double[][] before = new double[1][];
        double[][] duringCapture = new double[1][];

        Future<?> freeingThread = threadA.submit(() -> {
            hook(FREE_SHARED);
            sharedMayExist = true;
            before[0] = hook(STATS);
            freed.countDown();
            await(captureOpen, "the capture to open");
            ops.trimMemoryPool(device);  // A owns the entry; B is capturing the stream
            duringCapture[0] = hook(STATS);
            trimmed.countDown();
        });
        Future<double[]> capturingThread = threadB.submit(() -> {
            await(freed, "the free on the shared stream");
            holdMayBeOpenOnB = true;
            hook(BEGIN_GUARDED);
            captureOpen.countDown();
            await(trimmed, "the freeing thread's trim");
            double[] end = hook(END);
            holdMayBeOpenOnB = false;
            return end;
        });
        double[] end = join(freeingThread, capturingThread);

        assertEquals(1.0, end[SURVIVED], "B's capture was invalidated by A's trim, EndCapture code " + (int) end[END_CAPTURE_CODE]);
        assertEquals(0.0, end[END_CAPTURE_CODE], "cudaStreamEndCapture code");
        assertEquals(1.0, before[0][ST_TRACKED], "the free on S is tracked before the capture");
        assertEquals(1.0, duringCapture[0][ST_TRACKED], "the trim must keep the claimed stream's entry tracked");
        assertEquals(1.0, duringCapture[0][ST_CLAIMED], "S is claimed while B captures it");
        assertTrue(duringCapture[0][ST_SKIPPED_CLAIMED] - before[0][ST_SKIPPED_CLAIMED] >= 1,
                "the reclaim must refuse S as CLAIMED");
        assertEquals(before[0][ST_SKIPPED_CAPTURING], duringCapture[0][ST_SKIPPED_CAPTURING],
                "no capture-query skip: a claimed stream is neither synchronized nor queried");
        assertEquals(0.0, end[CLAIM_DEPTH_LEFT], "the claim must be fully released after EndCapture");

        // The claim is gone: the entry is reclaimable, by its owner A or by B (the release handed B the entry).
        ExecutorService reclaimThread = reclaimer.startsWith("freeing") ? threadA : threadB;
        double[] after = reclaimThread.submit(() -> {
            ops.trimMemoryPool(device);
            return hook(STATS);
        }).get(WAIT_SECONDS, TimeUnit.SECONDS);
        assertEquals(0.0, after[ST_TRACKED], "the " + reclaimer + " must reclaim S's pending free once the capture ended");
        assertEquals(0.0, after[ST_CLAIMED], "no claim may outlive the capture");
    }

    private double[] runOwnedSchedule(boolean foreignTrim) throws Exception {
        CountDownLatch captureOpen = new CountDownLatch(1);
        CountDownLatch trimmed = new CountDownLatch(1);

        Future<double[]> ownerResult = threadA.submit(() -> {
            holdMayBeOpenOnA = true;
            hook(BEGIN_OWN);
            captureOpen.countDown();
            await(trimmed, "foreign trim");
            double[] slots = hook(END);
            holdMayBeOpenOnA = false;
            return slots;
        });

        Future<?> trimResult = threadB.submit(() -> {
            await(captureOpen, "capture open");
            if (foreignTrim) ops.trimMemoryPool(device);
            trimmed.countDown();
        });

        try {
            trimResult.get(WAIT_SECONDS, TimeUnit.SECONDS);
            return ownerResult.get(WAIT_SECONDS, TimeUnit.SECONDS);
        } catch (ExecutionException | TimeoutException e) {
            captureOpen.countDown();
            trimmed.countDown();
            throw e;
        }
    }

    private double[] hook(int action) {
        double[] slots = new double[16];
        assertEquals("", ops.dtmControl(POOL_CAPTURE_HOLD, action, device, 0, NO_SCOPE, slots));
        return slots;
    }

    private double[] awaitStats(Predicate<double[]> condition, String what) throws Exception {
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(WAIT_SECONDS);
        while (System.nanoTime() < deadline) {
            double[] stats = hook(STATS);
            if (condition.test(stats)) return stats;
            Thread.sleep(5);
        }
        throw new AssertionError("timed out waiting for " + what);
    }

    /** The future's value, or null when it is still running after {@code millis}. */
    private static <T> T tryGet(Future<T> future, long millis) throws Exception {
        try {
            return future.get(millis, TimeUnit.MILLISECONDS);
        } catch (TimeoutException e) {
            return null;
        }
    }

    /** Waits for the freeing thread, then returns the capturing thread's END slots; cancels both on failure. */
    private static double[] join(Future<?> freeing, Future<double[]> capturing) throws Exception {
        try {
            freeing.get(WAIT_SECONDS, TimeUnit.SECONDS);
            return capturing.get(WAIT_SECONDS, TimeUnit.SECONDS);
        } catch (ExecutionException | TimeoutException e) {
            freeing.cancel(true);
            capturing.cancel(true);
            throw e;
        }
    }

    private static void await(CountDownLatch latch, String what) {
        try {
            assertTrue(latch.await(WAIT_SECONDS, TimeUnit.SECONDS), "timed out waiting for " + what);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("interrupted waiting for " + what, e);
        }
    }
}
