/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.workspace;

import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.memory.Deallocatable;
import org.nd4j.linalg.api.memory.Deallocator;
import org.nd4j.linalg.api.memory.MemoryManager;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.memory.conf.WorkspaceConfiguration;
import org.nd4j.linalg.api.memory.deallocation.DeallocatableReference;
import org.nd4j.linalg.api.memory.deallocation.DeallocatorService;
import org.nd4j.linalg.api.memory.enums.AllocationPolicy;
import org.nd4j.linalg.api.memory.enums.LearningPolicy;
import org.nd4j.linalg.api.memory.enums.MemoryKind;
import org.nd4j.linalg.api.memory.pointers.PagedPointer;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.lang.ref.ReferenceQueue;
import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Set;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * A workspace's memory has exactly one owner on the deallocator service, that owner frees it at most
 * once, and a CUDA free or pinned allocation that fails reports the failure at the call that caused it
 * instead of leaving it pending for the next unrelated checked call.
 */
@Tag(TagNames.WORKSPACES)
@NativeTag
@Isolated("Registers deallocator service listeners and changes the native thread device")
public class WorkspaceDeallocationTest {
    private static final long MIB = 1L << 20;

    @Test
    void concurrentDeallocateCallsRunTheDeallocatorOnce() throws Exception {
        AtomicInteger runs = new AtomicInteger();
        // The deallocator holds its caller long enough for the others to arrive while it runs
        DeallocatableReference reference = reference(() -> {
            runs.incrementAndGet();
            sleep(50);
        });
        int callers = 8;
        CountDownLatch start = new CountDownLatch(1);
        ExecutorService pool = Executors.newFixedThreadPool(callers);
        try {
            List<Future<?>> calls = new ArrayList<>();
            for (int i = 0; i < callers; i++) {
                calls.add(pool.submit(() -> {
                    start.await();
                    reference.deallocate();
                    return null;
                }));
            }
            start.countDown();
            for (Future<?> call : calls) {
                call.get(30, TimeUnit.SECONDS);
            }
        } finally {
            pool.shutdownNow();
        }
        reference.deallocate();
        assertEquals(1, runs.get(), "deallocate() ran the deallocator " + runs.get() + " times");
        assertTrue(reference.isDeallocated());
    }

    @Test
    void aFailedDeallocationIsRetried() {
        AtomicInteger runs = new AtomicInteger();
        DeallocatableReference reference = reference(() -> {
            if (runs.incrementAndGet() == 1) {
                throw new IllegalStateException("first attempt fails");
            }
        });
        assertThrows(IllegalStateException.class, reference::deallocate);
        assertFalse(reference.isDeallocated(), "a failed deallocation must stay retryable");
        reference.deallocate();
        reference.deallocate();
        assertEquals(2, runs.get(), "expected the failed attempt and one retry");
        assertTrue(reference.isDeallocated());
    }

    @Test
    void aWorkspaceIsRegisteredUnderItsOneId() {
        MemoryWorkspace first = Nd4j.getWorkspaceManager().createNewWorkspace(config(), "dealloc-id-first");
        MemoryWorkspace second = Nd4j.getWorkspaceManager().createNewWorkspace(config(), "dealloc-id-second");
        try {
            long id = first.getUniqueId();
            assertEquals(id, first.getUniqueId(), "getUniqueId() returned a different id on the second call");
            assertNotEquals(id, second.getUniqueId(), "two workspaces share id " + id);
            DeallocatableReference reference = Nd4j.getDeallocatorService().getReferenceMap().get(id);
            assertNotNull(reference, "the deallocator service holds no reference under the workspace's id " + id);
            assertEquals(id, reference.getId());
        } finally {
            Nd4j.getWorkspaceManager().destroyWorkspace(first);
            Nd4j.getWorkspaceManager().destroyWorkspace(second);
        }
    }

    @Test
    void theManagerRegistersEachWorkspaceOnce() {
        DeallocatorService service = Nd4j.getDeallocatorService();
        RecordingListener recorder = new RecordingListener(service);
        service.addListener(recorder);
        MemoryWorkspace workspace;
        try {
            workspace = Nd4j.getWorkspaceManager().createNewWorkspace(config(), "dealloc-registered-once");
        } finally {
            service.getListeners().remove(recorder);
        }
        try {
            long id = workspace.getUniqueId();
            List<DeallocatableReference> registered = recorder.registered();
            List<DeallocatableReference> forWorkspace = registered.stream()
                    .filter(r -> r.getId() == id)
                    .collect(Collectors.toList());
            assertEquals(1, forWorkspace.size(), () -> "creating one workspace registered " + forWorkspace.size()
                    + " deallocators for its id " + id + "; ids registered meanwhile: "
                    + registered.stream().map(r -> String.valueOf(r.getId())).collect(Collectors.joining(", ")));
            assertSame(forWorkspace.get(0), service.getReferenceMap().get(id));

            // Its memory is freed once, by the destroy, without an error
            try (MemoryWorkspace scope = workspace.notifyScopeEntered()) {
                INDArray inside = Nd4j.create(DataType.FLOAT, 1024).assign(1);
                assertEquals(1024.0, inside.sumNumber().doubleValue(), 0.0);
            }
        } finally {
            Nd4j.getWorkspaceManager().destroyWorkspace(workspace);
        }
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertEquals(0, ops.lastErrorCode(), ops::lastErrorMessage);
    }

    @Test
    void listenersCanChangeWhileTheServiceNotifiesThem() throws Exception {
        DeallocatorService service = Nd4j.getDeallocatorService();
        DeallocatableReference reference = reference(() -> { });
        ExecutorService pool = Executors.newFixedThreadPool(2);
        try {
            Future<?> churn = pool.submit(() -> {
                for (int i = 0; i < 20_000; i++) {
                    RecordingListener listener = new RecordingListener(service);
                    service.addListener(listener);
                    service.getListeners().remove(listener);
                }
            });
            Future<?> notifier = pool.submit(() -> {
                while (!churn.isDone()) {
                    service.registerDeallocatbleToListener(reference);
                }
            });
            churn.get(60, TimeUnit.SECONDS);
            notifier.get(60, TimeUnit.SECONDS);
        } finally {
            pool.shutdownNow();
        }
        assertTrue(service.getListeners().stream().noneMatch(l -> l instanceof RecordingListener));
    }

    @Test
    @Tag("cuda-only")
    void deviceMemoryReleasedFromAnotherDeviceReturnsToItsOwnersPool() {
        NativeOps ops = cudaOps();
        assumeTrue(ops.getAvailableDevices() >= 2, "Needs two CUDA devices");
        assumeTrue(ops.isMemoryPoolEnabled(), "Needs the CUDA memory pool to count device allocations");
        MemoryManager memory = Nd4j.getMemoryManager();
        int caller = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        int owner = caller == 0 ? 1 : 0;
        long before = poolUsed(ops, owner);
        Pointer block;
        Nd4j.getAffinityManager().setDeviceForCurrentThread(owner);
        try {
            block = memory.allocate(16 * MIB, MemoryKind.DEVICE, false);
        } finally {
            Nd4j.getAffinityManager().setDeviceForCurrentThread(caller);
        }
        long held = poolUsed(ops, owner) - before;
        // Released from another device, as deallocator threads and workspace teardown can be
        memory.release(block, MemoryKind.DEVICE);
        long left = awaitPoolUsedBelow(ops, owner, before + MIB) - before;
        System.out.println("WorkspaceDeallocationTest: a 16 MiB DEVICE allocation moved device " + owner
                + "'s pool by " + held + " bytes, " + left + " after a release from device " + caller);
        assertTrue(held >= 16 * MIB, "pool statistics missed a 16 MiB allocation on device " + owner + ": +" + held);
        assertTrue(left < MIB, "device " + owner + "'s pool still counts the released block: +" + left + " bytes");
        assertEquals(0, ops.lastErrorCode(), ops::lastErrorMessage);
    }

    @Test
    @Tag("cuda-only")
    void aFailedPinnedAllocationThrowsTheCudaErrorAndClearsIt() {
        NativeOps ops = cudaOps();
        long impossible = 1L << 50;
        RuntimeException failure = assertThrows(RuntimeException.class,
                () -> Nd4j.getMemoryManager().allocate(impossible, MemoryKind.HOST, false));
        assertTrue(failure.getMessage().contains("Failed to allocate " + impossible + " bytes from HOST memory"),
                failure::getMessage);
        assertTrue(failure.getMessage().contains("cudaHostAlloc failed"), failure::getMessage);
        assertEquals(0, ops.lastErrorCode(), () -> "the failed allocation is still pending: " + ops.lastErrorMessage());

        // The next checked call must not report the allocation failure as its own
        INDArray after = Nd4j.ones(DataType.FLOAT, 16).addi(1);
        assertEquals(32.0, after.sumNumber().doubleValue(), 0.0);
        assertEquals(0, ops.lastErrorCode(), ops::lastErrorMessage);
    }

    @Test
    @Tag("cuda-only")
    void aFailedPinnedFreeThrowsAndClearsTheError() {
        NativeOps ops = cudaOps();
        MemoryManager memory = Nd4j.getMemoryManager();
        Pointer block = memory.allocate(4096, MemoryKind.HOST, false);
        try {
            // cudaFreeHost frees only the base of a pinned allocation, so this pointer into the block fails the
            // way a second free of a block does, without freeing anything
            Pointer interior = new PagedPointer(block.address() + 64);
            long address = interior.address();
            IllegalStateException failure = assertThrows(IllegalStateException.class,
                    () -> memory.release(interior, MemoryKind.HOST));
            assertTrue(failure.getMessage().contains("Failed to release HOST memory at 0x" + Long.toHexString(address)),
                    failure::getMessage);
            assertTrue(failure.getMessage().contains("cudaFreeHost failed"), failure::getMessage);
            assertEquals(0, ops.lastErrorCode(), () -> "the failed free is still pending: " + ops.lastErrorMessage());
            assertTrue(interior.isNull(), "a failed release must still drop the pointer");
            memory.release(interior, MemoryKind.HOST);
        } finally {
            memory.release(block, MemoryKind.HOST);
        }
        assertEquals(0, ops.lastErrorCode(), ops::lastErrorMessage);
    }

    private static WorkspaceConfiguration config() {
        return WorkspaceConfiguration.builder()
                .initialSize(MIB)
                .policyAllocation(AllocationPolicy.STRICT)
                .policyLearning(LearningPolicy.NONE)
                .build();
    }

    private static DeallocatableReference reference(Runnable deallocation) {
        return new DeallocatableReference(new Resource(deallocation), new ReferenceQueue<>(),
                Nd4j.getDeallocatorService());
    }

    private static NativeOps cudaOps() {
        assumeTrue("CUDA".equalsIgnoreCase(Nd4j.getExecutioner()
                .getEnvironmentInformation().getProperty("backend")));
        return NativeOpsHolder.getInstance().getDeviceNativeOps();
    }

    /** Bytes the device's pool has handed out, once this thread's work on its execution stream has run. */
    private static long poolUsed(NativeOps ops, int device) {
        int caller = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        Nd4j.getAffinityManager().setDeviceForCurrentThread(device);
        try {
            ops.streamSynchronize(ops.lcExecutionStream(ops.defaultLaunchContext()));
            assertEquals(0, ops.lastErrorCode(), () -> "stream sync failed: " + ops.lastErrorMessage());
            try (LongPointer used = new LongPointer(1); LongPointer reserved = new LongPointer(1)) {
                ops.getMemoryPoolStats(device, used, reserved);
                return used.get();
            }
        } finally {
            Nd4j.getAffinityManager().setDeviceForCurrentThread(caller);
        }
    }

    /**
     * A free from another device is queued on a stream of the owning device that this thread cannot
     * synchronize, so the pool is read until it drops below the limit or five seconds pass.
     */
    private static long awaitPoolUsedBelow(NativeOps ops, int device, long limit) {
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
        long used = poolUsed(ops, device);
        while (used >= limit && System.nanoTime() < deadline) {
            sleep(10);
            used = poolUsed(ops, device);
        }
        return used;
    }

    private static void sleep(long millis) {
        try {
            Thread.sleep(millis);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException(e);
        }
    }

    /** Owns nothing native: its deallocator just runs the given action. */
    private static final class Resource implements Deallocatable {
        private final long id = Nd4j.getDeallocatorService().nextValue();
        private final Runnable deallocation;

        Resource(Runnable deallocation) {
            this.deallocation = deallocation;
        }

        @Override
        public long getUniqueId() {
            return id;
        }

        @Override
        public Deallocator deallocator() {
            return new Deallocator() {
                @Override
                public void deallocate() {
                    deallocation.run();
                }

                @Override
                public boolean isConstant() {
                    return false;
                }
            };
        }

        @Override
        public int targetDevice() {
            return 0;
        }
    }

    /**
     * Records every reference the service constructs or deallocates while it is registered. While any
     * listener is registered the service's worker threads hand collected references to the listeners
     * instead of freeing them, so this one frees and forgets them as the worker otherwise would.
     */
    private static final class RecordingListener implements DeallocatorService.CustomDeallocatorListener {
        private final DeallocatorService service;
        private final Set<DeallocatableReference> registered =
                Collections.synchronizedSet(Collections.newSetFromMap(new IdentityHashMap<>()));

        RecordingListener(DeallocatorService service) {
            this.service = service;
        }

        List<DeallocatableReference> registered() {
            synchronized (registered) {
                return new ArrayList<>(registered);
            }
        }

        @Override
        public void registerDataBuffer(DataBuffer reference) {
        }

        @Override
        public void registerDeallocatable(DeallocatableReference reference) {
            registered.add(reference);
        }

        @Override
        public void addForDeallocation(DeallocatableReference reference) {
            reference.deallocate();
            service.getReferenceMap().remove(reference.getId(), reference);
        }
    }
}
