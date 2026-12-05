/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.bytedeco.javacpp.PointerPointer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.linalg.api.blas.impl.BaseLapack;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.AddOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.OpaqueDataBuffer;

import java.lang.reflect.Method;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Stream-ordered paths must not host-wait for the GPU work they order after. Each case parks this thread's launch stream
 * at a host function (dtmControl operation 23, action 9) before the work under test is queued, so that work cannot run
 * until the test opens the gate. A call that returns while the gate is still blocking provably did not wait on the host
 * for it; a call that host-waits can only return after the watchdog opens the gate, and the case then fails naming the
 * step. After the gate opens each case checks the values, so the GPU-side ordering is also exercised.
 *
 * <p>The arrays are small on purpose. Uploads are queued on the parked stream, like every other piece of work; a copy
 * from pageable host memory returns once the driver has staged it, but once that staging is full the next copy blocks
 * until the stream moves. That is driver backpressure, not a synchronize call: a synchronize call blocks for any size,
 * so small transfers isolate what these cases are for.
 *
 * <pre>
 *   freeOfAnArrayStillInUseIsStreamOrdered        DataBuffer::deleteSpecial -> prepareSpecialFree: the free stream
 *                                                  waits on the GPU for the queued reader, never on the host
 *   hostWrittenArrayUploadsWithoutWaitingFor...   a host write only ticks the host (no readback, no eager copy); the
 *                                                  consumer's syncToSpecial uploads on the launch stream, ahead of
 *                                                  the kernel that reads it
 *   reductionIsQueuedWithoutWaitingFor...         CudaExecutioner#invoke(ReduceOp): no stream drain after the reduction
 *   customOpThroughAnOpContextIsQueued...         exec(CustomOp, OpContext): no drain before the op; closing the
 *                                                  context orders its release on the GPU
 *   gemmIsQueuedWithoutWaitingForTheStream        JcublasLevel3 hgemm/sgemm/dgemm queue the GEMM and record C's write
 *                                                  (registerAction); no stream synchronize before or after it
 *   luFactorizationIsQueuedWithoutWaitingFor...   JcublasLapack getrf: the workspace size lands in plain host memory,
 *                                                  the solver is queued, no stream synchronize after it
 *   batchUploadJoinsTheLaunchStreamOnTheGpu       batchSyncToSpecialAsync uploads each buffer through syncToSpecial
 *                                                  on the launch stream, ahead of the kernels that read them
 * </pre>
 *
 * <p><b>warmUpBeforeTheGate:</b> every probe that launches kernels runs its operation once before arming the gate.
 * The first launch of a kernel loads its module (CUDA lazy loading), and the first BLAS or solver call creates its
 * handle and workspace; those one-time steps wait for kernels already running, so behind the gate they would look
 * like a host wait the operation itself does not have. A probe that still blocks after its warm-up found a real
 * per-call wait.</p>
 */
@Tag("cuda-only")
@Isolated("Parks this thread's CUDA launch stream at a host function")
public class CudaStreamOrderedNoHostWaitTest {
    private static final int CURRENT_DEVICE = 19;
    private static final int POOL_CAPTURE_HOLD = 23;
    private static final int ARM_LAUNCH_GATE = 9;
    private static final int OPEN_LAUNCH_GATE = 10;
    private static final int LAUNCH_GATE_BLOCKING = 11;
    private static final int NO_SCOPE = 0;
    // A host wait for gated work returns only after the watchdog opens the gate. A longer window
    // (-Dnd4j.test.launchGate.watchdogSeconds) leaves time to take a mixed native stack of the blocked thread.
    private static final long WATCHDOG_SECONDS = Long.getLong("nd4j.test.launchGate.watchdogSeconds", 20L);
    private static final long PARK_SECONDS = 10;
    // 4 KB per array: every case together stays far below the driver's pageable staging (see the class note).
    private static final int LENGTH = 1 << 10;

    private NativeOps ops;
    private int device;
    private ScheduledExecutorService watchdog;
    private ScheduledFuture<?> watchdogRelease;
    private volatile StackTraceElement[] blockedAt;

    @BeforeEach
    void setUp() {
        assumeTrue("CUDA".equalsIgnoreCase(Nd4j.getExecutioner().getEnvironmentInformation().getProperty("backend")));
        ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assumeTrue(ops.getAvailableDevices() >= 1, "Needs a CUDA device");
        double[] slots = new double[16];
        assertEquals("", ops.dtmControl(CURRENT_DEVICE, 0, 0, 0, NO_SCOPE, slots));
        device = (int) slots[0];
        watchdog = Executors.newSingleThreadScheduledExecutor(runnable -> new Thread(runnable, "launch-gate-watchdog"));
        // Contexts, kernels and the pool are initialised before any gate, so first-use setup is not what is measured.
        INDArray warm = Nd4j.createFromArray(values(LENGTH));
        assertEquals(3.0f, warm.add(1.0f).getFloat(1), 0.0f);  // element 1 holds 2
        warm.close();
    }

    @AfterEach
    void tearDown() {
        if (ops != null) hook(OPEN_LAUNCH_GATE);
        if (watchdog != null) watchdog.shutdownNow();
    }

    @Test
    void freeOfAnArrayStillInUseIsStreamOrdered() {
        INDArray source = Nd4j.createFromArray(values(LENGTH));
        source.addi(0.0f);  // device-actual before the gate: nothing below needs a host-to-device upload

        armGate();
        INDArray result = source.add(1.0f);  // queued behind the gate: reads source
        assertStillBlocking("add(1) on the gated launch stream");
        source.close();  // the free must order after the queued reader without waiting for it
        assertStillBlocking("close() of an array a queued kernel still reads");
        INDArray reuse = Nd4j.createUninitialized(DataType.FLOAT, LENGTH);
        reuse.assign(-7.0f);  // may receive the freed block; ordered after the reader on the GPU
        assertStillBlocking("allocation and assign after the free");
        openGate();

        for (int i = 0; i < LENGTH; i += LENGTH / 64) {
            assertEquals(i + 2.0f, result.getFloat(i), 0.0f, "the reader saw the freed block overwritten at " + i);
            assertEquals(-7.0f, reuse.getFloat(i), 0.0f);
        }
        result.close();
        reuse.close();
    }

    @Test
    void hostWrittenArrayUploadsWithoutWaitingForTheLaunchStream() {
        armGate();
        INDArray written = Nd4j.createFromArray(values(LENGTH));  // host write: nothing is read back or uploaded yet
        assertStillBlocking("creating a host-written array");
        INDArray tripled = written.mul(3.0f);  // its upload is queued on the gated stream, ahead of the kernel
        assertStillBlocking("uploading a host-written array for a kernel on the gated launch stream");
        openGate();

        for (int i = 0; i < LENGTH; i += LENGTH / 64)
            assertEquals(3.0f * (i + 1.0f), tripled.getFloat(i), 0.0f, "the kernel read element " + i + " before its upload");
        written.close();
        tripled.close();
    }

    @Test
    void reductionIsQueuedWithoutWaitingForTheStream() {
        // CudaExecutioner#invoke(ReduceOp): the result's host read syncs it through its own counters, so the
        // reduction itself must not drain the stream.
        INDArray x = Nd4j.createFromArray(values(LENGTH));
        x.addi(0.0f);  // device-current before the gate
        x.sum().close();  // warm-up: see warmUpBeforeTheGate

        armGate();
        INDArray sum = x.sum();
        assertStillBlocking("sum() on the gated launch stream");
        openGate();

        assertEquals(LENGTH * (LENGTH + 1.0) / 2.0, sum.getDouble(0), 0.0);
        x.close();
        sum.close();
    }

    @Test
    void customOpThroughAnOpContextIsQueuedWithoutWaitingForTheStream() throws Exception {
        // CudaExecutioner#exec(CustomOp, OpContext) and the context's release: the op is queued after its operands'
        // writers, and closing the context frees nothing a queued kernel needs without ordering on the GPU.
        INDArray x = Nd4j.createFromArray(values(LENGTH));
        INDArray y = Nd4j.createFromArray(values(LENGTH));
        INDArray z = Nd4j.create(DataType.FLOAT, LENGTH);
        x.addi(0.0f);
        y.addi(0.0f);
        try (OpContext warmUp = Nd4j.getExecutioner().buildContext()) {  // see warmUpBeforeTheGate
            warmUp.setInputArrays(x, y);
            warmUp.setOutputArrays(z);
            Nd4j.getExecutioner().exec(new AddOp(x, y, z), warmUp);
        }
        z.assign(0.0f);  // the gated add below has to write every element again

        armGate();
        try (OpContext context = Nd4j.getExecutioner().buildContext()) {
            context.setInputArrays(x, y);
            context.setOutputArrays(z);
            Nd4j.getExecutioner().exec(new AddOp(x, y, z), context);
            assertStillBlocking("add through an OpContext on the gated launch stream");
        }
        assertStillBlocking("closing the OpContext of a queued op");
        openGate();

        for (int i = 0; i < LENGTH; i += LENGTH / 64)
            assertEquals(2.0f * (i + 1.0f), z.getFloat(i), 0.0f, "element " + i);
        x.close();
        y.close();
        z.close();
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"HALF", "FLOAT", "DOUBLE"})
    void gemmIsQueuedWithoutWaitingForTheStream(DataType type) {
        // hgemm / sgemm / dgemm: the operands are device-current before the gate, so only the GEMM itself is queued
        // behind it. registerAction records C's device write; nothing reads C on the host until getDouble below.
        INDArray a = Nd4j.createFromArray(new double[][] {{1, 2}, {3, 4}}).castTo(type).dup('f');
        INDArray b = Nd4j.createFromArray(new double[][] {{2, 0}, {0, 3}}).castTo(type).dup('f');
        INDArray c = Nd4j.create(type, new long[] {2, 2}, 'f');  // gemm requires an f-order result
        c.assign(1.0);
        INDArray warmUp = Nd4j.create(type, new long[] {2, 2}, 'f');  // see warmUpBeforeTheGate
        Nd4j.gemm(a, b, warmUp, false, false, 1.0, 0.0);
        warmUp.close();

        armGate();
        Nd4j.gemm(a, b, c, false, false, 1.0, 1.0);  // c = a * b + c
        assertStillBlocking(type + " gemm on the gated launch stream");
        openGate();

        double[][] expected = {{3, 7}, {7, 13}};
        for (int row = 0; row < 2; row++)
            for (int col = 0; col < 2; col++)
                assertEquals(expected[row][col], c.getDouble(row, col), 0.0, type + " element (" + row + ", " + col + ")");
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    void luFactorizationIsQueuedWithoutWaitingForTheStream(DataType type) {
        // JcublasLapack sgetrf / dgetrf: cuSOLVER writes its workspace size into plain host memory during the call (no
        // device buffer, nothing to download), then the factorization is queued behind the gate.
        INDArray a = Nd4j.createFromArray(new double[][] {{4, 3}, {6, 3}}).castTo(type).dup('f');
        INDArray ipiv = Nd4j.create(DataType.INT, 2);
        INDArray info = Nd4j.create(DataType.INT, 1);
        BaseLapack lapack = (BaseLapack) Nd4j.getNDArrayFactory().lapack();
        INDArray warmUpA = a.dup('f');  // see warmUpBeforeTheGate
        if (type == DataType.FLOAT)
            lapack.sgetrf(2, 2, warmUpA, Nd4j.create(DataType.INT, 2), Nd4j.create(DataType.INT, 1));
        else
            lapack.dgetrf(2, 2, warmUpA, Nd4j.create(DataType.INT, 2), Nd4j.create(DataType.INT, 1));

        armGate();
        if (type == DataType.FLOAT)
            lapack.sgetrf(2, 2, a, ipiv, info);
        else
            lapack.dgetrf(2, 2, a, ipiv, info);
        assertStillBlocking(type + " getrf on the gated launch stream");
        openGate();

        // Partial pivoting takes row 2: P*A = L*U with L21 = 4/6 and U = [[6, 3], [0, 1]], stored in place.
        double eps = type == DataType.FLOAT ? 1e-5 : 1e-12;
        assertEquals(6.0, a.getDouble(0, 0), eps);
        assertEquals(3.0, a.getDouble(0, 1), eps);
        assertEquals(4.0 / 6.0, a.getDouble(1, 0), eps);
        assertEquals(1.0, a.getDouble(1, 1), eps);
        assertEquals(2, ipiv.getInt(0));
        assertEquals(0, info.getInt(0));
    }

    @Test
    void batchUploadJoinsTheLaunchStreamOnTheGpu() throws Exception {
        INDArray[] arrays = new INDArray[4];
        for (int a = 0; a < arrays.length; a++) {
            float[] data = values(LENGTH);
            for (int i = 0; i < LENGTH; i++) data[i] += a * 1000.0f;
            arrays[a] = Nd4j.createFromArray(data);
        }

        // Not on the common NativeOps interface: the generated CUDA binding is reached the way ModelLoadingContext
        // (its production caller) reaches it.
        Method batchSync = ops.getClass().getMethod("batchSyncToSpecialAsync", PointerPointer.class, int.class, int.class);

        armGate();
        try (PointerPointer<OpaqueDataBuffer> buffers = new PointerPointer<>(arrays.length)) {
            for (int a = 0; a < arrays.length; a++) buffers.put(a, arrays[a].data().opaqueBuffer());
            batchSync.invoke(ops, buffers, arrays.length, 2);
        }
        assertEquals(0, ops.lastErrorCode(), ops::lastErrorMessage);
        assertStillBlocking("batchSyncToSpecialAsync");
        INDArray[] doubled = new INDArray[arrays.length];
        for (int a = 0; a < arrays.length; a++) doubled[a] = arrays[a].mul(2.0f);  // device reads of the uploads
        assertStillBlocking("kernels reading the uploaded buffers");
        openGate();

        for (int a = 0; a < arrays.length; a++) {
            for (int i = 0; i < LENGTH; i += LENGTH / 64) {
                assertEquals(2.0f * (i + 1.0f + a * 1000.0f), doubled[a].getFloat(i), 0.0f,
                        "array " + a + " element " + i + " was read before its upload landed");
            }
            doubled[a].close();
            arrays[a].close();
        }
    }

    // Parks the launch stream and waits until the host function is actually holding it. When the watchdog fires, the
    // test thread is inside the host wait: its stack (the Java frame names the native call) is kept for the failure.
    private void armGate() {
        hook(ARM_LAUNCH_GATE);
        Thread testThread = Thread.currentThread();
        blockedAt = null;
        watchdogRelease = watchdog.schedule(() -> {
            blockedAt = testThread.getStackTrace();
            hook(OPEN_LAUNCH_GATE);
        }, WATCHDOG_SECONDS, TimeUnit.SECONDS);
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(PARK_SECONDS);
        while (!gateBlocking()) {
            assertTrue(System.nanoTime() < deadline, "the launch stream never reached the gate");
            Thread.onSpinWait();
        }
    }

    private void openGate() {
        hook(OPEN_LAUNCH_GATE);
        if (watchdogRelease != null) watchdogRelease.cancel(false);
    }

    private void assertStillBlocking(String step) {
        if (gateBlocking()) return;
        StringBuilder where = new StringBuilder();
        StackTraceElement[] stack = blockedAt;
        if (stack != null) {
            for (int i = 0; i < Math.min(stack.length, 40); i++) where.append("\n    at ").append(stack[i]);
        }
        fail(step + " host-waited for work queued behind the gate (it returned only after the watchdog opened it); "
                + "the test thread was blocked at:" + where);
    }

    private boolean gateBlocking() {
        return hook(LAUNCH_GATE_BLOCKING)[0] == 1.0;
    }

    private double[] hook(int action) {
        double[] slots = new double[16];
        assertEquals("", ops.dtmControl(POOL_CAPTURE_HOLD, action, device, 0, NO_SCOPE, slots));
        return slots;
    }

    private static float[] values(int length) {
        float[] data = new float[length];
        for (int i = 0; i < length; i++) data[i] = i + 1.0f;
        return data;
    }
}
