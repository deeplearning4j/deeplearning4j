/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.bytedeco.javacpp.FloatPointer;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.OpaqueDataBuffer;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Deterministic repro for the libcuda thread-exit deadlock fixed by the retire()/drain()
 * facility in {@code helpers/cuda/ThreadCudaHandleRetirement.h}.
 *
 * <p>Root cause: several CUDA backend {@code thread_local} objects (DataBuffer.cu's
 * {@code ThreadDspCompletionEvent}/{@code ThreadStreamOrderEvents}/{@code MigrateStageScratch},
 * CudaMemoryPool.cu's {@code FreeOrderEvents}, NativeDynamicShapePlan_cuda.cu's
 * {@code CrossDeviceOrderEvents}/{@code CrossDeviceRelayScratch}, and PointersManager.cu's
 * {@code PinnedUploadRing}) used to call CUDA driver APIs ({@code cudaEventDestroy},
 * {@code cudaStreamDestroy}, pool frees) directly from their own destructors. Those destructors run
 * during glibc's {@code __call_tls_dtors} step of an exiting thread's TLS teardown, which runs
 * BEFORE glibc invokes libcuda's own pthread-key destructor ({@code __nptl_deallocate_tsd}). Calling
 * into the driver from inside {@code __call_tls_dtors} can leave libcuda's per-thread bookkeeping in a
 * state that libcuda's own, later-running pthread-key destructor then deadlocks on — wedging a
 * process-wide libcuda lock that every other CUDA-touching thread piles up behind. This was confirmed
 * live via gdb against a hung process in the original investigation: the exiting thread's stack was
 * {@code __nptl_deallocate_tsd} -> an unsymbolized libcuda per-thread destructor -> {@code sem_wait},
 * blocked on a second libcuda worker thread spinning in {@code sched_yield}, with both GPUs idle at
 * 0% utilization (a host-side driver deadlock, not a stuck kernel).
 *
 * <p>The fix defers every actual CUDA API call to {@code drainRetiredThreadCudaHandles()}, invoked
 * only from hot, always-live call sites — never from a thread_local destructor. Destructors instead
 * call {@code retireEvent}/{@code retireStream}/{@code retirePinnedHostPointer}, which are plain
 * mutex+vector pushes with zero CUDA calls.
 *
 * <p>This test spawns many short-lived threads that each allocate a buffer, copy it to another
 * device, run a small mmul, delete both buffers, then exit — so whichever thread_local above
 * actually recorded a handle during that thread's lifetime fires its retiring destructor for real
 * during this thread's own TLS teardown. Before the fix this hung indefinitely (confirmed via
 * gdb); after the fix every spawned thread must join within the shared deadline below.
 *
 * <p><b>Precisely what this test reaches</b> (see {@code DataBuffer::copyBufferFrom} in
 * array/cuda/DataBuffer.cu for the call chain): {@code ThreadStreamOrderEvents} — via
 * {@code tryOrderOn}/{@code order} in the copy's fork/join, exercised on the cross-device
 * {@code CsvSource} rows where source and target devices differ — and {@code FreeOrderEvents}
 * (CudaMemoryPool.cu) — via {@code orderStreamAfter} inside {@code CudaMemoryPool::free} when the
 * two buffers are freed on different devices. {@code ThreadDspCompletionEvent} is read on every
 * device-to-device row ({@code waitForLastDspCompletionIfNeeded}), but this test never runs a DSP
 * plan, so there is never a completion event for it to retire.
 *
 * <p>This test does <b>not</b> reach {@code CrossDeviceOrderEvents} or
 * {@code CrossDeviceRelayScratch} (NativeDynamicShapePlan_cuda.cu): those only fire inside the
 * DSP's non-peer-access cross-device relay-copy path, which requires executing a compiled
 * {@code DynamicShapePlan}, not a plain {@code NativeOps.copyBuffer} call. It also does not reach
 * {@code PinnedUploadRing} (PointersManager.cu), which only stages pointer-table uploads (e.g.
 * shape-info tables) that this test's small, fixed-shape buffers never trigger. Thread-exit
 * safety for those three rests on the retire()/drain() pattern being structurally identical to the
 * ones proven here, backed by the DSP regression gate (DspConcurrentPlanSharingTest and friends).
 */
@Tag("cuda-only")
@Isolated("Changes native thread device and spawns many short-lived CUDA threads")
public class CudaThreadExitHandleRetirementTest {

    // Large enough to make a reintroduced thread-exit deadlock hang reliably (the original
    // investigation reproduced with ordinary request/decode thread churn well under this count),
    // small enough to keep this test's wall-clock cost reasonable in CI.
    private static final int THREADS = 64;
    private static final long JOIN_TIMEOUT_MS = 60_000L;
    private static final int BUFFER_LENGTH = 1024;

    @ParameterizedTest
    @CsvSource({"0,0,false", "0,0,true", "0,1,false", "0,1,true", "1,0,false", "1,0,true"})
    void manyShortLivedThreadsExitWithoutDeadlock(int sourceDevice, int targetDevice, boolean hostActual)
            throws InterruptedException {
        assumeTrue("CUDA".equalsIgnoreCase(Nd4j.getExecutioner()
                .getEnvironmentInformation().getProperty("backend")));
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assumeTrue(ops.getAvailableDevices() > Math.max(sourceDevice, targetDevice),
                "Needs the requested source and target CUDA devices");
        int original = ops.getDevice();

        List<Thread> workers = new ArrayList<>(THREADS);
        List<AtomicReference<Throwable>> failures = new ArrayList<>(THREADS);
        try {
            for (int i = 0; i < THREADS; i++) {
                AtomicReference<Throwable> failure = new AtomicReference<>();
                failures.add(failure);
                Thread worker = new Thread(
                        () -> runOneLifecycle(ops, sourceDevice, targetDevice, hostActual, failure),
                        "cuda-thread-exit-retirement-" + i);
                workers.add(worker);
            }
            for (Thread worker : workers) worker.start();
            // One overall deadline for the whole cohort rather than THREADS sequential
            // JOIN_TIMEOUT_MS waits: a single reintroduced deadlock would otherwise cost up to
            // THREADS * JOIN_TIMEOUT_MS before the first assertion even runs.
            long deadline = System.currentTimeMillis() + JOIN_TIMEOUT_MS;
            for (Thread worker : workers) {
                long remaining = deadline - System.currentTimeMillis();
                worker.join(Math.max(0, remaining));
            }
            for (Thread worker : workers) {
                assertFalse(worker.isAlive(), () -> worker.getName() + " did not exit within "
                        + JOIN_TIMEOUT_MS + "ms of the whole cohort starting — a reintroduced "
                        + "thread-exit deadlock would hang here");
            }
            for (int i = 0; i < THREADS; i++) {
                Throwable failure = failures.get(i).get();
                if (failure != null) throw new AssertionError("worker " + i + " failed", failure);
            }
        } finally {
            ops.setDevice(original);
        }
    }

    /**
     * One short-lived thread's full lifecycle: set device, allocate a source buffer, copy it
     * cross-device, run a small mmul (forces per-thread cuBLAS handle creation in cublasHelper.cu),
     * delete both buffers, then return — letting whichever thread_local destructors this thread
     * actually populated (see the "Precisely what this test reaches" note in the class Javadoc
     * above) fire for real as this thread's TLS tears down.
     */
    private static void runOneLifecycle(NativeOps ops, int sourceDevice, int targetDevice,
                                         boolean hostActual, AtomicReference<Throwable> failure) {
        OpaqueDataBuffer source = null;
        OpaqueDataBuffer target = null;
        try {
            ops.setDevice(sourceDevice);
            source = ops.allocateDataBuffer(BUFFER_LENGTH, DataType.FLOAT.toInt(), true);
            assertNotNull(source);
            new FloatPointer(ops.dbPrimaryBuffer(source)).put(ramp(BUFFER_LENGTH));
            ops.dbTickHostWrite(source);
            if (!hostActual) ops.dbSyncToSpecial(source);

            ops.setDevice(targetDevice);
            target = ops.allocateDataBuffer(BUFFER_LENGTH, DataType.FLOAT.toInt(), true);
            assertNotNull(target);
            new FloatPointer(ops.dbPrimaryBuffer(target)).put(new float[BUFFER_LENGTH]);
            ops.dbTickHostWrite(target);
            ops.dbSyncToSpecial(target);

            ops.copyBuffer(target, BUFFER_LENGTH, source, 0, 0);
            assertEquals(0, ops.lastErrorCode(), ops::lastErrorMessage);

            // Small mmul on the current (target) device: forces cublasHelper.cu to lazily create
            // this thread's cuBLAS handle (tl_handles / tl_ltHandles), the other fixed-site family.
            try (INDArray a = Nd4j.create(new float[]{1f, 2f, 3f, 4f}, new int[]{2, 2});
                 INDArray b = Nd4j.create(new float[]{1f, 0f, 0f, 1f}, new int[]{2, 2});
                 INDArray c = a.mmul(b)) {
                assertFalse(Double.isNaN(c.sumNumber().doubleValue()));
            }

            ops.setDevice(sourceDevice);
            ops.deleteDataBuffer(source);
            source = null;
            ops.setDevice(targetDevice);
            ops.deleteDataBuffer(target);
            target = null;
        } catch (Throwable t) {
            failure.set(t);
        } finally {
            // Best-effort: even if an assertion fired above, let the thread exit normally so its
            // thread_local destructors run and the join()/isAlive() check above is meaningful.
            if (source != null) ops.deleteDataBuffer(source);
            if (target != null) ops.deleteDataBuffer(target);
        }
    }

    private static float[] ramp(int length) {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) values[i] = i - 8.25f;
        return values;
    }

    // Large enough to force the multi-block legacy reduction path, which needs LaunchContext's
    // _allocationPointer/_reductionPointer scratch (see ContextBuffers::initialize()'s tc[16384]
    // last-block-ticket comment) -- i.e. forces ContextBuffers::initialize() for this thread's
    // device slot, not just a per-thread cuBLAS/cuSOLVER handle. Small arrays can take a
    // single-block or host-side fast path that never touches ContextBuffers at all, which is why
    // this is a separate, explicit test rather than relying on manyShortLivedThreadsExitWithoutDeadlock's
    // incidental mmul/sumNumber call above.
    private static final int REDUCTION_LENGTH = 1_000_000;

    /**
     * Deterministic repro for {@code ContextBuffers::release()} specifically (execution/cuda/
     * ContextBuffers.cu) -- the one thread_local-destructor CUDA-call site that was, until this
     * test started failing, deliberately left unconverted (see LaunchContext.cu's historical
     * comment) pending exactly this kind of reproduction. {@code ContextBuffers::release()} used to
     * call cudaGetDevice/cudaSetDevice/CudaMemoryPool::free()/cudaFreeHost directly from
     * {@code ~ContextBuffers()}, which runs during this thread's own TLS teardown -- the same
     * libcuda thread-exit hazard documented on {@link #manyShortLivedThreadsExitWithoutDeadlock}.
     * {@code ContextBuffers::release()} is now converted to
     * {@code sd::memory::retireDevicePoolPointer}/{@code retireRawPinnedHostPointer} (zero CUDA
     * calls from the destructor), and this test (which deliberately forces
     * {@code ContextBuffers::initialize()} via the large-reduction scratch path below) passes.
     *
     * <p><b>Correction, read before assuming this closes the related investigation below:</b> an
     * earlier version of this comment claimed {@code CudaDataBufferCopyTest
     * #asyncCopyFromViewSurvivesSourceOwnerClose}'s row [6] (device 1 source, device 0 target,
     * hostActual=true) hangs because its "cuda-copy-source-owner-close" closer thread lazily
     * initializes ContextBuffers via {@code prepareSpecialFree}/{@code threadStreamForDevice}. That
     * is wrong: {@code threadStreamForDevice} (array/cuda/DataBuffer.cu:1772-1790) returns
     * {@code cudaStreamPerThread} directly at line 1781, WITHOUT ever touching ContextBuffers,
     * precisely when {@code contextBuffersForCurrentDevice().isInitialized()} is false -- exactly
     * that closer thread's situation (it does nothing before the free but {@code setDevice} +
     * {@code deleteDataBuffer}). Row [6]'s hang is therefore a separate, still-open mechanism:
     * {@code cudaStreamPerThread} itself (CUDA's own implicit per-thread stream, torn down by
     * libcuda's pthread-key destructor after this thread's C++ TLS teardown) accumulates
     * cross-device ordering work from {@code DataBuffer::prepareSpecialFree}
     * (array/cuda/DataBuffer.cu:1905) -- see {@code CudaDataBufferCopyTest}'s
     * {@code closeMatrixVariantsCtoF} matrix (variant f reproduces row [6]'s shape; variants a-e
     * are controls) for the deterministic isolation of that mechanism. This test's own fix (above)
     * remains correct and necessary for the distinct hazard class it targets -- a thread that
     * genuinely initializes ContextBuffers (e.g. via a large reduction) before exiting -- it simply
     * is not row [6]'s cause.
     */
    @ParameterizedTest
    @CsvSource({"0", "1"})
    void manyShortLivedThreadsWithContextBuffersExitWithoutDeadlock(int device) throws InterruptedException {
        assumeTrue("CUDA".equalsIgnoreCase(Nd4j.getExecutioner()
                .getEnvironmentInformation().getProperty("backend")));
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assumeTrue(ops.getAvailableDevices() > device, "Needs CUDA device " + device);
        int original = ops.getDevice();

        List<Thread> workers = new ArrayList<>(THREADS);
        List<AtomicReference<Throwable>> failures = new ArrayList<>(THREADS);
        try {
            for (int i = 0; i < THREADS; i++) {
                AtomicReference<Throwable> failure = new AtomicReference<>();
                failures.add(failure);
                Thread worker = new Thread(
                        () -> runContextBuffersLifecycle(ops, device, failure),
                        "cuda-contextbuffers-exit-retirement-" + i);
                workers.add(worker);
            }
            for (Thread worker : workers) worker.start();
            // Same single shared-deadline rationale as manyShortLivedThreadsExitWithoutDeadlock
            // above: a single reintroduced ContextBuffers::release() deadlock must not cost up to
            // THREADS * JOIN_TIMEOUT_MS before the first assertion runs.
            long deadline = System.currentTimeMillis() + JOIN_TIMEOUT_MS;
            for (Thread worker : workers) {
                long remaining = deadline - System.currentTimeMillis();
                worker.join(Math.max(0, remaining));
            }
            for (Thread worker : workers) {
                assertFalse(worker.isAlive(), () -> worker.getName() + " did not exit within "
                        + JOIN_TIMEOUT_MS + "ms of the whole cohort starting — a reintroduced "
                        + "ContextBuffers::release() thread-exit deadlock would hang here");
            }
            for (int i = 0; i < THREADS; i++) {
                Throwable failure = failures.get(i).get();
                if (failure != null) throw new AssertionError("worker " + i + " failed", failure);
            }
        } finally {
            ops.setDevice(original);
        }
    }

    /**
     * One short-lived thread that forces this thread's ContextBuffers slot for {@code device} to
     * lazily allocate (via a multi-block reduction big enough to require the allocation/reduction
     * scratch buffers), then exits immediately -- so {@code ContextBuffers::release()} runs for
     * real against a populated ({@code _allocated=true}) slot as this thread's TLS tears down.
     */
    private static void runContextBuffersLifecycle(NativeOps ops, int device, AtomicReference<Throwable> failure) {
        try {
            ops.setDevice(device);
            try (INDArray big = Nd4j.ones(DataType.FLOAT, REDUCTION_LENGTH)) {
                double sum = big.sumNumber().doubleValue();
                assertFalse(Double.isNaN(sum));
                assertEquals((double) REDUCTION_LENGTH, sum, 1.0);
            }
        } catch (Throwable t) {
            failure.set(t);
        }
    }
}
