/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.nd4j.linalg.workspace;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.memory.MultiBackendWorkspaceSessionMemMgr;
import org.nd4j.autodiff.samediff.internal.memory.MultiGpuWorkspaceSessionMemMgr;
import org.nd4j.autodiff.samediff.internal.memory.WorkspaceSessionMemMgr;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.memory.abstracts.NativeMultiBackendWorkspace;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

@NativeTag
@Tag(TagNames.SAMEDIFF)
@Tag(TagNames.WORKSPACES)
public class MultiBackendWorkspaceIntegrationTest extends BaseNd4jTestWithBackends {

    // Every cross-thread wait is bounded: a worker stuck in native code fails the test instead of
    // hanging the fork. Workers are daemons so a stuck one cannot keep the JVM alive.
    private static final long WORKER_WAIT_SECONDS = 300;

    @Override
    public char ordering() {
        return 'c';
    }

    @BeforeEach
    public void setUp() {
        Nd4j.getWorkspaceManager().destroyAllWorkspacesForCurrentThread();
    }

    @AfterEach
    public void tearDown() {
        Nd4j.getMemoryManager().setCurrentWorkspace(null);
        Nd4j.getWorkspaceManager().destroyAllWorkspacesForCurrentThread();
    }

    // ========================================================================
    // Multi-thread workspace isolation
    // ========================================================================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMultiThreadWorkspaceIsolation(Nd4jBackend backend) throws Exception {
        // N threads each with own workspace, verify no cross-contamination
        // Use 2 threads and smaller workspace to avoid CUDA memory pressure
        int numThreads = 2;
        int iterations = 20;
        CyclicBarrier barrier = new CyclicBarrier(numThreads);
        CountDownLatch latch = new CountDownLatch(numThreads);
        AtomicBoolean failed = new AtomicBoolean(false);
        StringBuilder errors = new StringBuilder();

        for (int t = 0; t < numThreads; t++) {
            final int threadIdx = t;
            final float threadValue = (float) (threadIdx + 1) * 10.0f;
            Thread worker = new Thread(() -> {
                WorkspaceSessionMemMgr mgr = null;
                try {
                    mgr = new WorkspaceSessionMemMgr(256 * 1024);
                    barrier.await(WORKER_WAIT_SECONDS, TimeUnit.SECONDS);
                    for (int i = 0; i < iterations; i++) {
                        mgr.scopeIn();

                        // Each thread uses a unique value
                        INDArray arr = mgr.allocate(false, DataType.FLOAT, 16, 16);
                        arr.assign(threadValue);

                        // Small delay to increase chance of cross-thread interference
                        Thread.yield();

                        // Verify our value wasn't overwritten by another thread
                        float actual = arr.getFloat(0, 0);
                        if (Math.abs(actual - threadValue) > 1e-5f) {
                            failed.set(true);
                            synchronized (errors) {
                                errors.append("Thread ").append(threadIdx)
                                        .append(" iter ").append(i)
                                        .append(": expected ").append(threadValue)
                                        .append(" got ").append(actual).append("\n");
                            }
                        }

                        INDArray output = mgr.allocate(true, DataType.FLOAT, 1);
                        output.assign(arr.sumNumber());
                        mgr.scopeOut();

                        float expectedSum = threadValue * 16.0f * 16.0f;
                        if (Math.abs(output.getFloat(0) - expectedSum) > 1.0f) {
                            failed.set(true);
                            synchronized (errors) {
                                errors.append("Thread ").append(threadIdx)
                                        .append(" sum mismatch at iter ").append(i).append("\n");
                            }
                        }
                    }
                } catch (Throwable e) {
                    failed.set(true);
                    synchronized (errors) {
                        errors.append("Thread ").append(threadIdx)
                                .append(": ").append(e).append("\n");
                    }
                } finally {
                    if (mgr != null) {
                        mgr.close();
                    }
                    latch.countDown();
                }
            }, "mbw-isolation-" + threadIdx);
            worker.setDaemon(true);
            worker.start();
        }

        assertTrue(latch.await(WORKER_WAIT_SECONDS, TimeUnit.SECONDS),
                "Workers did not finish within " + WORKER_WAIT_SECONDS + " s:\n" + errors);
        assertFalse(failed.get(), "Multi-thread workspace isolation failed:\n" + errors);
    }

    // ========================================================================
    // Multi-GPU round-robin distribution
    // ========================================================================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMultiGpuRoundRobinDistribution(Nd4jBackend backend) throws Exception {
        int numDevices = Nd4j.getAffinityManager().getNumberOfDevices();
        assumeTrue(numDevices >= 2, "Needs two devices, found " + numDevices);

        SameDiff sd = SameDiff.create();
        try {
            SDVariable input = sd.placeHolder("input", DataType.FLOAT, -1, 16);
            SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, 16, 16));
            SDVariable out = sd.mmul("out", input, w);

            sd.enableMultiGpuWorkspaceMode(4 * 1024 * 1024);

            int numThreads = Math.min(numDevices * 2, 8);
            CountDownLatch latch = new CountDownLatch(numThreads);
            AtomicBoolean failed = new AtomicBoolean(false);
            StringBuilder errors = new StringBuilder();

            for (int t = 0; t < numThreads; t++) {
                final int threadIdx = t;
                Thread worker = new Thread(() -> {
                    try {
                        for (int i = 0; i < 10; i++) {
                            Map<String, INDArray> ph = new HashMap<>();
                            ph.put("input", Nd4j.randn(DataType.FLOAT, 4, 16));
                            Map<String, INDArray> result = sd.output(ph, "out");
                            INDArray output = result.get("out");

                            if (output == null || output.wasClosed()) {
                                failed.set(true);
                                synchronized (errors) {
                                    errors.append("Thread ").append(threadIdx)
                                            .append(" iter ").append(i)
                                            .append(": output null or closed\n");
                                }
                            }
                        }
                    } catch (Throwable e) {
                        failed.set(true);
                        synchronized (errors) {
                            errors.append("Thread ").append(threadIdx)
                                    .append(": ").append(e).append("\n");
                        }
                    } finally {
                        latch.countDown();
                    }
                }, "mbw-round-robin-" + threadIdx);
                worker.setDaemon(true);
                worker.start();
            }

            assertTrue(latch.await(WORKER_WAIT_SECONDS, TimeUnit.SECONDS),
                    "Workers did not finish within " + WORKER_WAIT_SECONDS + " s:\n" + errors);
            assertFalse(failed.get(), "Multi-GPU round-robin test failed:\n" + errors);
        } finally {
            // SameDiff.close() tears down the DynamicShapePlanExecutor (releasing every
            // native DSP plan's frozen refs on external inputs like "w") BEFORE explicitly
            // closing the constant/variable DataBuffers themselves (isConstant=true buffers
            // are otherwise skipped by DeallocatorService). Without this, "sd" and its
            // DynamicShapePlanExecutor both become unreachable at the same point (end of
            // test), so the JVM's phantom-reference deallocation queue can close "w"'s
            // DataBuffer (via BaseND4JTest.reclaimGpuMemory()'s forceFlushAll()) before the
            // plan(s) that still hold frozen refs on it (one per device/lease generated
            // across this test's round-robin executions) ever release them -- tripping
            // DataBuffer::throwIfFrozen's LIFECYCLE VIOLATION guard on an unrelated, later
            // deallocation pass. Explicit close() enforces the correct teardown order, same
            // as the established pattern in WorkspaceInferenceSessionTest.
            sd.close();
        }
    }

    // ========================================================================
    // CPU fallback when no GPU
    // ========================================================================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCpuFallbackWhenNoGpu(Nd4jBackend backend) {
        // On CPU-only system, MultiGpuWorkspaceSessionMemMgr should gracefully fall back
        // by assigning GPU 0 (which on CPU means CPU execution)
        MultiGpuWorkspaceSessionMemMgr mgr = new MultiGpuWorkspaceSessionMemMgr(
                256 * 1024, 1);  // 1 "device" = CPU, smaller workspace
        try {
            mgr.scopeIn();

            INDArray arr = mgr.allocate(false, DataType.FLOAT, 10, 10);
            arr.assign(5.0f);
            assertEquals(5.0f, arr.getFloat(0, 0), 1e-5f);

            INDArray output = mgr.allocate(true, DataType.FLOAT, 1);
            output.assign(arr.sumNumber());

            mgr.scopeOut();

            assertEquals(500.0f, output.getFloat(0), 1e-3f);
        } finally {
            mgr.close();
        }
    }

    // ========================================================================
    // NativeMultiBackendWorkspace coherence tests
    // ========================================================================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNativeMultiBackendWorkspaceCpuAllocation(Nd4jBackend backend) {
        // Test basic CPU allocation via NativeMultiBackendWorkspace
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(
                1024 * 1024, NativeMultiBackendWorkspace.DEVICE_TYPE_CPU, 0)) {

            ws.scopeIn();

            org.bytedeco.javacpp.Pointer ptr = ws.allocateBytes(1024);
            assertNotNull(ptr, "CPU allocation should succeed");

            long totalSize = ws.getTotalAllocatedSize();
            assertTrue(totalSize > 0, "Total allocated size should be > 0");

            ws.scopeOut();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNativeMultiBackendWorkspaceCudaAllocation(Nd4jBackend backend) {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA, "Needs the CUDA backend");

        // Test CUDA device allocation
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(
                1024 * 1024, NativeMultiBackendWorkspace.DEVICE_TYPE_CUDA, 0)) {

            ws.scopeIn();

            org.bytedeco.javacpp.Pointer ptr = ws.allocateBytes(1024);
            assertNotNull(ptr, "CUDA allocation should succeed");

            int coherence = ws.getCoherenceState(
                    NativeMultiBackendWorkspace.DEVICE_TYPE_CUDA, 0);
            assertTrue(coherence == NativeMultiBackendWorkspace.COHERENCE_EXCLUSIVE ||
                            coherence == NativeMultiBackendWorkspace.COHERENCE_MODIFIED,
                    "CUDA coherence should be EXCLUSIVE or MODIFIED after allocation");

            ws.scopeOut();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCoherenceTransferGpuToCpu(Nd4jBackend backend) {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA, "Needs the CUDA backend");

        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(
                1024 * 1024, NativeMultiBackendWorkspace.DEVICE_TYPE_CUDA, 0)) {

            ws.scopeIn();
            ws.allocateBytes(1024);

            // Transfer from GPU to CPU
            ws.transferTo(
                    NativeMultiBackendWorkspace.DEVICE_TYPE_CUDA, 0,
                    NativeMultiBackendWorkspace.DEVICE_TYPE_CPU, 0);

            // Both should be SHARED after transfer
            int gpuCoherence = ws.getCoherenceState(
                    NativeMultiBackendWorkspace.DEVICE_TYPE_CUDA, 0);
            int cpuCoherence = ws.getCoherenceState(
                    NativeMultiBackendWorkspace.DEVICE_TYPE_CPU, 0);

            assertEquals(NativeMultiBackendWorkspace.COHERENCE_SHARED, gpuCoherence,
                    "GPU should be SHARED after transfer");
            assertEquals(NativeMultiBackendWorkspace.COHERENCE_SHARED, cpuCoherence,
                    "CPU should be SHARED after transfer");

            ws.scopeOut();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSpillMetrics(Nd4jBackend backend) {
        // Verify getTotalAllocatedSize() reflects spill allocations
        try (NativeMultiBackendWorkspace ws = new NativeMultiBackendWorkspace(
                256, NativeMultiBackendWorkspace.DEVICE_TYPE_CPU, 0)) {

            ws.scopeIn();

            // Allocate more than the initial 256 bytes to force a spill
            ws.allocateBytes(1024);

            long totalSize = ws.getTotalAllocatedSize();
            assertTrue(totalSize >= 1024,
                    "Total allocated size should include spill: " + totalSize);

            ws.scopeOut();
        }
    }

    // ========================================================================
    // MultiBackendWorkspaceSessionMemMgr tests
    // ========================================================================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMultiBackendWorkspaceSessionMemMgrBasic(Nd4jBackend backend) {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA, "Needs the CUDA backend");

        MultiBackendWorkspaceSessionMemMgr mgr =
                new MultiBackendWorkspaceSessionMemMgr(4 * 1024 * 1024, 0);
        try {
            assertTrue(mgr.isWorkspaceBacked());

            mgr.scopeIn();

            assertNotNull(mgr.getNativeWorkspacePointer(),
                    "Should have native workspace pointer after scopeIn");

            INDArray arr = mgr.allocate(false, DataType.FLOAT, 32, 32);
            arr.assign(1.0f);
            assertEquals(1.0f, arr.getFloat(0, 0), 1e-5f);

            INDArray output = mgr.allocate(true, DataType.FLOAT, 1);
            output.assign(arr.sumNumber());

            mgr.scopeOut();

            assertEquals(1024.0f, output.getFloat(0), 1e-3f);
        } finally {
            mgr.close();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMultiBackendWorkspaceDescriptorLayoutPreservation(Nd4jBackend backend) {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA, "Needs the CUDA backend");

        INDArray fTemplate = Nd4j.createUninitialized(DataType.FLOAT, new long[]{3, 4}, 'f');
        INDArray emptyTemplate = Nd4j.emptyWithShape(new long[]{2, 0, 3}, DataType.FLOAT);
        MultiBackendWorkspaceSessionMemMgr mgr =
                new MultiBackendWorkspaceSessionMemMgr(4 * 1024 * 1024, 0);
        mgr.scopeIn();
        try {
            INDArray fromLongDescriptor = mgr.allocate(false, fTemplate.shapeDescriptor());
            assertArrayEquals(fTemplate.shape(), fromLongDescriptor.shape(), "Long descriptor shape");
            assertArrayEquals(fTemplate.stride(), fromLongDescriptor.stride(), "Long descriptor strides");
            assertEquals('f', fromLongDescriptor.ordering(), "Long descriptor ordering");

            INDArray fromShapeInfo = mgr.allocateFromDescriptor(
                    false, fTemplate.shapeInfoDataBuffer(), true);
            assertArrayEquals(fTemplate.shape(), fromShapeInfo.shape(), "Shape-info descriptor shape");
            assertArrayEquals(fTemplate.stride(), fromShapeInfo.stride(), "Shape-info descriptor strides");
            assertEquals('f', fromShapeInfo.ordering(), "Shape-info descriptor ordering");
            assertEquals(0.0, fromShapeInfo.sumNumber().doubleValue(), 0.0,
                    "requiresZeroed must still apply while preserving layout");

            INDArray emptyFromLong = mgr.allocate(false, emptyTemplate.shapeDescriptor());
            assertTrue(emptyFromLong.isEmpty(), "Long descriptor must preserve ARRAY_EMPTY");
            assertArrayEquals(emptyTemplate.shape(), emptyFromLong.shape(), "Empty long descriptor shape");

            INDArray emptyFromShapeInfo = mgr.allocateFromDescriptor(
                    false, emptyTemplate.shapeInfoDataBuffer(), true);
            assertTrue(emptyFromShapeInfo.isEmpty(), "Shape-info descriptor must preserve ARRAY_EMPTY");
            assertArrayEquals(emptyTemplate.shape(), emptyFromShapeInfo.shape(),
                    "Empty shape-info descriptor shape");
        } finally {
            mgr.scopeOut();
            mgr.close();
            fTemplate.close();
            emptyTemplate.close();
        }
    }
}
