/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.OpaqueDataBuffer;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Predicate;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The CUDA workspace storage ledger hands bytes out again only once every GPU access of an earlier scope is
 * ordered before the new user on the GPU, and never hands out bytes a captured graph still addresses: that
 * storage is leased to the graph and the workspace continues on fresh storage. Each test checks the values the
 * GPU delivered and the ledger's own MEMORY and STREAM_SYNC diagnostics, so a correct result reached by luck
 * of timing does not pass.
 */
@Tag("cuda-only")
@Isolated("Changes native thread device and the diagnostic ring")
public class CudaWorkspaceLedgerTest {
    // DspDiagCategory bits and the DETAILED level (DspDiagnostics.h).
    private static final int MEMORY = 1 << 4;
    private static final int STREAM_SYNC = 1 << 14;
    private static final int DETAILED = 1;
    // dbCaptureAndReplay workspace scenarios (NativeOps.dbCaptureAndReplay).
    private static final int DEVICE_REUSE_AFTER_HELD_READ = 9;
    private static final int DEVICE_LEASED_BY_CAPTURE = 10;
    private static final int PINNED_REUSE_AFTER_HELD_READ = 11;
    private static final int PINNED_LEASED_BY_CAPTURE = 12;
    // DeviceType::CUDA_GPU for createNativeMultiBackendWorkspace.
    private static final int CUDA_GPU = 1;
    // Workspace::CANARY_SIZE: pinned workspace storage is registered with its canary.
    private static final long CANARY_SIZE = 4096;
    private static final int LENGTH = (1 << 16) + 7;
    private static final long BYTES = LENGTH * 4L;
    // Larger than REGION, so the allocation spills into the pool.
    private static final int LARGE_LENGTH = (1 << 22) + 19;
    private static final long REGION = 1 << 16;
    private static final long HEAD = 256;
    private static final int QUEUED_COPIES = 8;
    private static final float PRESSURE = 8765f;

    private static final String GENERATION_WAIT = "WORKSPACE_GENERATION_WAIT";
    private static final String GENERATION_END = "WORKSPACE_GENERATION_END";
    private static final String STORAGE_REGISTER = "WORKSPACE_STORAGE_REGISTER";
    private static final String STORAGE_SWAP = "WORKSPACE_STORAGE_SWAP";
    private static final String STORAGE_PARKED = "WORKSPACE_STORAGE_PARKED";
    private static final String STORAGE_RELEASE = "WORKSPACE_STORAGE_RELEASE";
    private static final String CAPTURE_LEASE = "WORKSPACE_CAPTURE_LEASE";
    private static final String MARK = "LEDGER_TEST_MARK";
    private static final Pattern MESSAGE = Pattern.compile("\"message\": \"((?:[^\"\\\\]|\\\\.)*)\"");

    /**
     * Device storage read on another stream that the scenario holds at a host function, then reused by the next
     * scope: the reusing stream waits on the GPU for the held read, so the overwrite cannot land first.
     */
    @ParameterizedTest
    @ValueSource(ints = {0, 1})
    void deviceReuseWaitsForHeldRead(int device) {
        NativeOps ops = deviceOps(device);
        int original = ops.getDevice();
        List<OpaqueDataBuffer> buffers = new ArrayList<>();
        try {
            assertEquals(1, ops.setDevice(device));
            OpaqueDataBuffer source = track(buffers, deviceBuffer(ops, ramp(LENGTH)));
            OpaqueDataBuffer target = track(buffers, deviceBuffer(ops, filled(LENGTH, -99f)));
            OpaqueDataBuffer refill = track(buffers, deviceBuffer(ops, refillValues(LENGTH)));
            List<LedgerEvent> events = recordLedger(ops,
                    () -> runScenario(ops, target, source, refill, device, DEVICE_REUSE_AFTER_HELD_READ, 1));
            assertArrayEquals(ramp(LENGTH), readSpecial(ops, target, LENGTH), 0f,
                    "the reusing scope overwrote the storage before the held read delivered it");

            long base = registration(events, "device", BYTES).address("base");
            LedgerEvent end = find(events, 0,
                    e -> e.is(GENERATION_END, "base", base) && e.number("generation") >= 2,
                    "the scope holding the read did not end a generation of the storage");
            LedgerEvent wait = find(events, end.index + 1, e -> e.is(GENERATION_WAIT, "base", base),
                    "the reusing allocation did not wait for the earlier generation");
            assertEquals(end.number("generation"), wait.number("generation"), wait::toString);
            assertEquals(0, wait.number("offset"), wait::toString);
            assertEquals(0, wait.number("capture"), wait::toString);
            // The held read's stream and the scope's own stream.
            assertTrue(wait.number("fences") >= 2, wait::toString);
            assertEquals(0, count(events, e -> e.is(STORAGE_SWAP, "old", base)),
                    "storage no graph addresses is reused in place");
            LedgerEvent released = find(events, wait.index + 1, e -> e.is(STORAGE_RELEASE, "base", base),
                    "destroying the workspace did not release its storage");
            assertEquals("device", released.text("kind"), released::toString);
        } finally {
            ops.clearLastError();
            releaseAll(ops, buffers, device);
            ops.setDevice(original);
        }
    }

    /**
     * Device storage whose address a captured read bakes: the pin leases it, the next scope end moves the
     * workspace to fresh storage, and the leased storage is released only after the graph's lease is.
     */
    @ParameterizedTest
    @CsvSource({"0,false", "0,true", "1,false", "1,true"})
    void deviceStorageLeasedByCaptureMovesTheWorkspace(int device, boolean overwrite) {
        NativeOps ops = deviceOps(device);
        int original = ops.getDevice();
        List<OpaqueDataBuffer> buffers = new ArrayList<>();
        try {
            assertEquals(1, ops.setDevice(device));
            OpaqueDataBuffer source = track(buffers, deviceBuffer(ops, ramp(LENGTH)));
            OpaqueDataBuffer target = track(buffers, deviceBuffer(ops, filled(LENGTH, -99f)));
            OpaqueDataBuffer refill = overwrite ? track(buffers, deviceBuffer(ops, refillValues(LENGTH))) : null;
            List<LedgerEvent> events = recordLedger(ops,
                    () -> runScenario(ops, target, source, refill, device, DEVICE_LEASED_BY_CAPTURE, 3));
            assertArrayEquals(ramp(LENGTH), readSpecial(ops, target, LENGTH), 0f,
                    "a replay read storage the workspace had handed out again");
            long base = registration(events, "device", BYTES).address("base");
            assertLeasedStorageLifecycle(events, base, "device");
        } finally {
            ops.clearLastError();
            releaseAll(ops, buffers, device);
            ops.setDevice(original);
        }
    }

    /**
     * Pinned host storage an upload behind a held stream still reads: the scope end cannot prove the bytes free
     * without a host wait, so the workspace moves to fresh pinned storage and the old storage stays parked until
     * the upload has completed.
     */
    @ParameterizedTest
    @ValueSource(ints = {0, 1})
    void pinnedReuseAfterHeldReadMovesTheWorkspace(int device) {
        NativeOps ops = deviceOps(device);
        int original = ops.getDevice();
        List<OpaqueDataBuffer> buffers = new ArrayList<>();
        try {
            assertEquals(1, ops.setDevice(device));
            OpaqueDataBuffer source = track(buffers, deviceBuffer(ops, ramp(LENGTH)));
            OpaqueDataBuffer target = track(buffers, deviceBuffer(ops, filled(LENGTH, -99f)));
            List<LedgerEvent> events = recordLedger(ops,
                    () -> runScenario(ops, target, source, null, device, PINNED_REUSE_AFTER_HELD_READ, 1));
            assertArrayEquals(ramp(LENGTH), readSpecial(ops, target, LENGTH), 0f,
                    "the host overwrote pinned storage the held upload still read");

            long base = registration(events, "pinned-host", BYTES + CANARY_SIZE).address("base");
            LedgerEvent end = find(events, 0, e -> e.is(GENERATION_END, "base", base),
                    "the scope holding the upload did not end a generation of the pinned storage");
            assertTrue(end.number("fences") >= 1, end::toString);
            assertEquals(0, end.number("leases"), end::toString);
            LedgerEvent swap = find(events, end.index + 1, e -> e.is(STORAGE_SWAP, "old", base),
                    "pinned storage a pending upload reads was kept for host reuse");
            assertEquals("pinned-host", swap.text("kind"), swap::toString);
            assertEquals(0, swap.number("leased"), swap::toString);
            long replacement = swap.address("new");
            assertNotEquals(base, replacement, swap::toString);
            LedgerEvent parked = find(events, swap.index + 1, e -> e.is(STORAGE_PARKED, "base", base),
                    "the swapped-out storage was not parked behind its pending upload");
            assertEquals(0, parked.number("leases"), parked::toString);
            assertTrue(parked.number("fences") >= 1, parked::toString);
            long workspace = swap.address("workspace");
            assertEquals(1, count(events, e -> e.is(STORAGE_SWAP, "workspace", workspace)),
                    "only the scope with the pending upload moves the workspace");
            LedgerEvent released = find(events, parked.index + 1, e -> e.is(STORAGE_RELEASE, "base", base),
                    "the parked storage was not released once its upload completed");
            assertEquals("pinned-host", released.text("kind"), released::toString);
            LedgerEvent replacementReleased = find(events, swap.index + 1,
                    e -> e.is(STORAGE_RELEASE, "base", replacement),
                    "destroying the workspace did not release its replacement storage");
            assertEquals("pinned-host", replacementReleased.text("kind"), replacementReleased::toString);
        } finally {
            ops.clearLastError();
            releaseAll(ops, buffers, device);
            ops.setDevice(original);
        }
    }

    /** As the device lease, for pinned host storage a captured upload bakes. */
    @ParameterizedTest
    @ValueSource(ints = {0, 1})
    void pinnedStorageLeasedByCaptureMovesTheWorkspace(int device) {
        NativeOps ops = deviceOps(device);
        int original = ops.getDevice();
        List<OpaqueDataBuffer> buffers = new ArrayList<>();
        try {
            assertEquals(1, ops.setDevice(device));
            OpaqueDataBuffer source = track(buffers, deviceBuffer(ops, ramp(LENGTH)));
            OpaqueDataBuffer target = track(buffers, deviceBuffer(ops, filled(LENGTH, -99f)));
            List<LedgerEvent> events = recordLedger(ops,
                    () -> runScenario(ops, target, source, null, device, PINNED_LEASED_BY_CAPTURE, 3));
            assertArrayEquals(ramp(LENGTH), readSpecial(ops, target, LENGTH), 0f,
                    "a replay uploaded pinned storage the host had overwritten");
            long base = registration(events, "pinned-host", BYTES + CANARY_SIZE).address("base");
            assertLeasedStorageLifecycle(events, base, "pinned-host");
        } finally {
            ops.clearLastError();
            releaseAll(ops, buffers, device);
            ops.setDevice(original);
        }
    }

    /**
     * A scope queues reads of workspace storage on its thread's stream and ends without a barrier; another
     * thread's next scope reuses the same bytes on its own stream and overwrites them. The reuse waits for the
     * queued reads on the GPU (write after read).
     */
    @ParameterizedTest
    @ValueSource(ints = {0, 1})
    void reuseOnAnotherThreadWaitsForQueuedReads(int device) {
        NativeOps ops = deviceOps(device);
        int original = ops.getDevice();
        List<OpaqueDataBuffer> buffers = new ArrayList<>();
        Pointer[] workspace = new Pointer[1];
        try {
            assertEquals(1, ops.setDevice(device));
            OpaqueDataBuffer filler = track(buffers, deviceBuffer(ops, ramp(LENGTH)));
            OpaqueDataBuffer pressure = track(buffers, deviceBuffer(ops, filled(LENGTH, PRESSURE)));
            OpaqueDataBuffer target = track(buffers, deviceBuffer(ops, filled(LENGTH, -99f)));
            workspace[0] = createWorkspace(ops, BYTES, device);
            long[] storage = new long[1];
            List<LedgerEvent> events = recordLedger(ops, () -> {
                ops.nativeMbwScopeIn(workspace[0]);
                Pointer staged = allocate(ops, workspace[0], BYTES);
                storage[0] = staged.address();
                OpaqueDataBuffer borrowed = borrow(ops, staged, LENGTH);
                try {
                    copy(ops, borrowed, filler, LENGTH);
                    for (int i = 0; i < QUEUED_COPIES; i++) copy(ops, target, borrowed, LENGTH);
                } finally {
                    ops.deleteDataBuffer(borrowed);
                }
                ops.nativeMbwScopeOut(workspace[0]);
                Pointer owner = handOver(workspace);
                mark(ops, "reuse");
                runOnThread("cuda-ledger-read-reuser", () -> {
                    try {
                        assertEquals(1, ops.setDevice(device));
                        ops.nativeMbwScopeIn(owner);
                        Pointer reused = allocate(ops, owner, BYTES);
                        assertEquals(storage[0], reused.address(), "the next scope reuses the same bytes");
                        OpaqueDataBuffer replacement = borrow(ops, reused, LENGTH);
                        try {
                            copy(ops, replacement, pressure, LENGTH);
                        } finally {
                            ops.deleteDataBuffer(replacement);
                        }
                        ops.nativeMbwScopeOut(owner);
                    } finally {
                        retire(ops, owner);
                    }
                });
            });
            assertArrayEquals(ramp(LENGTH), readSpecial(ops, target, LENGTH), 0f,
                    "the other thread's overwrite reached the storage before the queued reads");
            assertReuseOrderedAfterScope(events, storage[0]);
        } finally {
            ops.clearLastError();
            if (workspace[0] != null) ops.destroyNativeMultiBackendWorkspace(workspace[0]);
            releaseAll(ops, buffers, device);
            ops.setDevice(original);
        }
    }

    /**
     * As the read case, with queued writes: the other thread's write and its read back of the reused bytes
     * wait for the earlier scope's writes, so they cannot land on top of its result (write after write).
     */
    @ParameterizedTest
    @ValueSource(ints = {0, 1})
    void reuseOnAnotherThreadWaitsForQueuedWrites(int device) {
        NativeOps ops = deviceOps(device);
        int original = ops.getDevice();
        List<OpaqueDataBuffer> buffers = new ArrayList<>();
        Pointer[] workspace = new Pointer[1];
        try {
            assertEquals(1, ops.setDevice(device));
            OpaqueDataBuffer filler = track(buffers, deviceBuffer(ops, ramp(LENGTH)));
            OpaqueDataBuffer pressure = track(buffers, deviceBuffer(ops, filled(LENGTH, PRESSURE)));
            OpaqueDataBuffer target = track(buffers, deviceBuffer(ops, filled(LENGTH, -99f)));
            workspace[0] = createWorkspace(ops, BYTES, device);
            long[] storage = new long[1];
            List<LedgerEvent> events = recordLedger(ops, () -> {
                ops.nativeMbwScopeIn(workspace[0]);
                Pointer staged = allocate(ops, workspace[0], BYTES);
                storage[0] = staged.address();
                OpaqueDataBuffer borrowed = borrow(ops, staged, LENGTH);
                try {
                    for (int i = 0; i < QUEUED_COPIES; i++) copy(ops, borrowed, filler, LENGTH);
                } finally {
                    ops.deleteDataBuffer(borrowed);
                }
                ops.nativeMbwScopeOut(workspace[0]);
                Pointer owner = handOver(workspace);
                mark(ops, "reuse");
                runOnThread("cuda-ledger-write-reuser", () -> {
                    try {
                        assertEquals(1, ops.setDevice(device));
                        ops.nativeMbwScopeIn(owner);
                        Pointer reused = allocate(ops, owner, BYTES);
                        assertEquals(storage[0], reused.address(), "the next scope reuses the same bytes");
                        OpaqueDataBuffer replacement = borrow(ops, reused, LENGTH);
                        try {
                            copy(ops, replacement, pressure, LENGTH);
                            copy(ops, target, replacement, LENGTH);
                        } finally {
                            ops.deleteDataBuffer(replacement);
                        }
                        ops.nativeMbwScopeOut(owner);
                    } finally {
                        retire(ops, owner);
                    }
                });
            });
            assertArrayEquals(filled(LENGTH, PRESSURE), readSpecial(ops, target, LENGTH), 0f,
                    "an earlier scope's queued write landed after the other thread's write");
            assertReuseOrderedAfterScope(events, storage[0]);
        } finally {
            ops.clearLastError();
            if (workspace[0] != null) ops.destroyNativeMultiBackendWorkspace(workspace[0]);
            releaseAll(ops, buffers, device);
            ops.setDevice(original);
        }
    }

    /**
     * A spill the earlier scope still reads, and the region the next scope regrows, return to the pool on the
     * reusing thread's stream ordered after those reads, so the regrown region's overwrite cannot reach them
     * even when the pool hands the spill's bytes straight back.
     */
    @ParameterizedTest
    @ValueSource(ints = {0, 1})
    void spillAndRegrowthReleaseAfterQueuedReads(int device) {
        NativeOps ops = deviceOps(device);
        int original = ops.getDevice();
        List<OpaqueDataBuffer> buffers = new ArrayList<>();
        Pointer[] workspace = new Pointer[1];
        long spillBytes = LARGE_LENGTH * 4L;
        try {
            assertEquals(1, ops.setDevice(device));
            OpaqueDataBuffer filler = track(buffers, deviceBuffer(ops, ramp(LARGE_LENGTH)));
            OpaqueDataBuffer pressure = track(buffers, deviceBuffer(ops, filled(LARGE_LENGTH, PRESSURE)));
            OpaqueDataBuffer target = track(buffers, deviceBuffer(ops, filled(LARGE_LENGTH, -99f)));
            workspace[0] = createWorkspace(ops, REGION, device);
            long[] region = new long[1];
            long[] spill = new long[1];
            long[] regrown = new long[1];
            List<LedgerEvent> events = recordLedger(ops, () -> {
                ops.nativeMbwScopeIn(workspace[0]);
                region[0] = allocate(ops, workspace[0], HEAD).address();
                Pointer spilled = allocate(ops, workspace[0], spillBytes);
                spill[0] = spilled.address();
                assertFalse(spill[0] >= region[0] && spill[0] - region[0] < REGION,
                        "an allocation larger than the region must spill outside it");
                OpaqueDataBuffer borrowed = borrow(ops, spilled, LARGE_LENGTH);
                try {
                    copy(ops, borrowed, filler, LARGE_LENGTH);
                    for (int i = 0; i < QUEUED_COPIES; i++) copy(ops, target, borrowed, LARGE_LENGTH);
                } finally {
                    ops.deleteDataBuffer(borrowed);
                }
                ops.nativeMbwScopeOut(workspace[0]);
                Pointer owner = handOver(workspace);
                mark(ops, "reuse");
                runOnThread("cuda-ledger-spill-reuser", () -> {
                    try {
                        assertEquals(1, ops.setDevice(device));
                        // Frees the spill and regrows the region to the previous scope's total.
                        ops.nativeMbwScopeIn(owner);
                        regrown[0] = allocate(ops, owner, HEAD).address();
                        Pointer reused = allocate(ops, owner, spillBytes);
                        assertEquals(regrown[0] + HEAD, reused.address(),
                                "the regrown region holds the previous scope's total without spilling");
                        OpaqueDataBuffer replacement = borrow(ops, reused, LARGE_LENGTH);
                        try {
                            copy(ops, replacement, pressure, LARGE_LENGTH);
                        } finally {
                            ops.deleteDataBuffer(replacement);
                        }
                        ops.nativeMbwScopeOut(owner);
                    } finally {
                        retire(ops, owner);
                    }
                });
            });
            assertArrayEquals(ramp(LARGE_LENGTH), readSpecial(ops, target, LARGE_LENGTH), 0f,
                    "the regrown region's overwrite reached the spill before the queued reads");

            LedgerEvent mark = find(events, 0, e -> e.is(MARK), "the test marker is missing");
            LedgerEvent spillRegistered = find(events, 0, e -> e.is(STORAGE_REGISTER, "base", spill[0]),
                    "the spill was not registered with the ledger");
            assertTrue(spillRegistered.index < mark.index, spillRegistered::toString);
            assertEquals(spillBytes, spillRegistered.number("bytes"), spillRegistered::toString);
            assertEquals("device", spillRegistered.text("kind"), spillRegistered::toString);
            LedgerEvent spillReleased = find(events, mark.index + 1, e -> e.is(STORAGE_RELEASE, "base", spill[0]),
                    "the next scope did not release the spill");
            assertEquals("device", spillReleased.text("kind"), spillReleased::toString);
            LedgerEvent regionReleased = find(events, mark.index + 1,
                    e -> e.is(STORAGE_RELEASE, "base", region[0]),
                    "regrowing did not release the outgrown region");
            assertEquals("device", regionReleased.text("kind"), regionReleased::toString);
            LedgerEvent grown = find(events, regionReleased.index + 1,
                    e -> e.is(STORAGE_REGISTER, "base", regrown[0]),
                    "the regrown region was not registered after the outgrown one was released");
            assertEquals(HEAD + spillBytes, grown.number("bytes"), grown::toString);
            assertEquals("device", grown.text("kind"), grown::toString);
        } finally {
            ops.clearLastError();
            if (workspace[0] != null) ops.destroyNativeMultiBackendWorkspace(workspace[0]);
            releaseAll(ops, buffers, device);
            ops.setDevice(original);
        }
    }

    /**
     * The lease of storage a captured graph addresses: acquired by the pin, the storage is swapped out at the
     * next scope end and parked, the workspace moves only once, and the storage is released only after the
     * lease is, while the replacement is released with the workspace.
     */
    private static void assertLeasedStorageLifecycle(List<LedgerEvent> events, long base, String kind) {
        LedgerEvent acquire = find(events, 0, e -> e.is(CAPTURE_LEASE, "base", base) && e.has("acquire"),
                "the captured graph's pin did not lease the storage");
        assertEquals(1, acquire.number("leases"), acquire::toString);
        LedgerEvent swap = find(events, acquire.index + 1, e -> e.is(STORAGE_SWAP, "old", base),
                "the next scope end did not move the workspace off the leased storage");
        assertEquals(kind, swap.text("kind"), swap::toString);
        if ("pinned-host".equals(kind)) assertEquals(1, swap.number("leased"), swap::toString);
        long replacement = swap.address("new");
        assertNotEquals(base, replacement, swap::toString);
        LedgerEvent registered = find(events, acquire.index + 1, e -> e.is(STORAGE_REGISTER, "base", replacement),
                "the replacement storage was not registered");
        assertTrue(registered.index < swap.index, registered::toString);
        assertEquals(kind, registered.text("kind"), registered::toString);
        LedgerEvent parked = find(events, swap.index + 1, e -> e.is(STORAGE_PARKED, "base", base),
                "the leased storage was not parked");
        assertEquals(1, parked.number("leases"), parked::toString);
        long workspace = swap.address("workspace");
        assertEquals(1, count(events, e -> e.is(STORAGE_SWAP, "workspace", workspace)),
                "the replacement storage is not leased, so later scope ends reuse it in place");
        LedgerEvent release = find(events, parked.index + 1,
                e -> e.is(CAPTURE_LEASE, "base", base) && e.has("release"),
                "the graph's lease was not released");
        assertEquals(0, release.number("leases"), release::toString);
        for (LedgerEvent event : events.subList(0, release.index))
            assertFalse(event.is(STORAGE_RELEASE, "base", base),
                    () -> "leased storage was released while the graph still addressed it: " + event);
        LedgerEvent released = find(events, release.index + 1, e -> e.is(STORAGE_RELEASE, "base", base),
                "the storage was not released with its last lease");
        assertEquals(kind, released.text("kind"), released::toString);
        LedgerEvent replacementReleased = find(events, swap.index + 1, e -> e.is(STORAGE_RELEASE, "base", replacement),
                "destroying the workspace did not release its replacement storage");
        assertEquals(kind, replacementReleased.text("kind"), replacementReleased::toString);
    }

    /**
     * The first scope ended a generation of the storage before the marker, the other thread's allocation waited
     * for exactly that generation, the storage was reused in place and released with the workspace.
     */
    private static void assertReuseOrderedAfterScope(List<LedgerEvent> events, long base) {
        LedgerEvent mark = find(events, 0, e -> e.is(MARK), "the test marker is missing");
        LedgerEvent end = null;
        for (LedgerEvent event : events.subList(0, mark.index))
            if (event.is(GENERATION_END, "base", base)) end = event;
        assertNotNull(end, () -> "the first scope did not end a generation of the storage\n" + describe(events));
        long generation = end.number("generation");
        assertTrue(generation >= 2, end::toString);
        assertTrue(end.number("fences") >= 1, end::toString);
        LedgerEvent wait = find(events, mark.index + 1, e -> e.is(GENERATION_WAIT, "base", base),
                "the other thread's allocation did not wait for the earlier scope");
        assertEquals(generation, wait.number("generation"), wait::toString);
        assertEquals(0, wait.number("offset"), wait::toString);
        assertEquals(0, wait.number("capture"), wait::toString);
        assertTrue(wait.number("fences") >= 1, wait::toString);
        assertEquals(0, count(events, e -> e.is(STORAGE_SWAP, "old", base)),
                "storage no graph addresses is reused in place");
        LedgerEvent released = find(events, wait.index + 1, e -> e.is(STORAGE_RELEASE, "base", base),
                "destroying the workspace did not release its storage");
        assertEquals("device", released.text("kind"), released::toString);
    }

    /** Device natives of a CUDA backend with the given device. */
    private static NativeOps deviceOps(int device) {
        assumeTrue("CUDA".equalsIgnoreCase(Nd4j.getExecutioner()
                .getEnvironmentInformation().getProperty("backend")));
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assumeTrue(ops.getAvailableDevices() > device, "Needs CUDA device " + device);
        return ops;
    }

    /**
     * Runs {@code body} with only the ledger's categories enabled on an empty diagnostic ring and returns the
     * events it recorded, oldest first. The caller's categories and level are restored.
     */
    private static List<LedgerEvent> recordLedger(NativeOps ops, Runnable body) {
        int mask = ops.dspDiagGetEnabledMask();
        int level = ops.dspDiagGetLevel();
        String report;
        try {
            ops.dspDiagSetCategories(MEMORY | STREAM_SYNC);
            ops.dspDiagSetLevel(DETAILED);
            ops.dspDiagClear();
            body.run();
            report = ops.dspDiagGetJsonReport();
        } finally {
            ops.dspDiagSetCategories(mask);
            ops.dspDiagSetLevel(level);
        }
        assertNotNull(report, "the diagnostic report is missing");
        List<LedgerEvent> events = new ArrayList<>();
        Matcher matcher = MESSAGE.matcher(report);
        while (matcher.find()) events.add(new LedgerEvent(events.size(), unescape(matcher.group(1))));
        return events;
    }

    private static String unescape(String json) {
        StringBuilder text = new StringBuilder(json.length());
        for (int i = 0; i < json.length(); i++) {
            char c = json.charAt(i);
            if (c == '\\' && i + 1 < json.length()) {
                char next = json.charAt(++i);
                text.append(next == 'n' ? '\n' : next);
            } else {
                text.append(c);
            }
        }
        return text.toString();
    }

    /** Separates the events before another thread takes the workspace over from those after. */
    private static void mark(NativeOps ops, String label) {
        ops.dspDiagRecordJavaEvent(MEMORY, -1, -1, "ledger-test", 0, MARK + ": " + label);
    }

    private static LedgerEvent registration(List<LedgerEvent> events, String kind, long bytes) {
        return find(events, 0, e -> e.is(STORAGE_REGISTER) && kind.equals(e.text("kind"))
                && e.number("bytes") == bytes, "the scenario's " + kind + " workspace storage was not registered");
    }

    private static LedgerEvent find(List<LedgerEvent> events, int from, Predicate<LedgerEvent> match, String what) {
        for (int i = Math.max(0, from); i < events.size(); i++)
            if (match.test(events.get(i))) return events.get(i);
        return fail(what + "\n" + describe(events));
    }

    private static long count(List<LedgerEvent> events, Predicate<LedgerEvent> match) {
        return events.stream().filter(match).count();
    }

    private static String describe(List<LedgerEvent> events) {
        return events.stream()
                .filter(e -> e.name.startsWith("WORKSPACE_") || e.is(MARK))
                .map(LedgerEvent::toString)
                .collect(Collectors.joining("\n"));
    }

    private static void runScenario(NativeOps ops, OpaqueDataBuffer target, OpaqueDataBuffer source,
                                    OpaqueDataBuffer refill, int device, int operation, int launches) {
        int caller = ops.getDevice();
        ops.clearLastError();
        ops.dbCaptureAndReplay(target, source, refill, device, operation, launches);
        assertEquals(caller, ops.getDevice(), "the scenario restores the caller's device");
        assertEquals(0, ops.lastErrorCode(), ops::lastErrorMessage);
    }

    private static Pointer createWorkspace(NativeOps ops, long bytes, int device) {
        Pointer workspace = ops.createNativeMultiBackendWorkspace(bytes, CUDA_GPU, device);
        assertNotNull(workspace);
        assertFalse(workspace.isNull());
        return workspace;
    }

    /** Transfers the workspace to another thread: the caller no longer destroys it. */
    private static Pointer handOver(Pointer[] workspace) {
        Pointer owner = workspace[0];
        workspace[0] = null;
        return owner;
    }

    /**
     * Destroys the workspace on the reusing thread, then drains that thread's stream (a test barrier issued after
     * the ledger ordered everything): the main thread frees the buffers the stream still reads.
     */
    private static void retire(NativeOps ops, Pointer workspace) {
        ops.destroyNativeMultiBackendWorkspace(workspace);
        ops.streamSynchronize(ops.lcExecutionStream(ops.defaultLaunchContext()));
    }

    private static Pointer allocate(NativeOps ops, Pointer workspace, long bytes) {
        Pointer storage = ops.nativeMbwAllocateBytes(workspace, bytes);
        assertNotNull(storage);
        assertFalse(storage.isNull());
        return storage;
    }

    /** A buffer over workspace storage it does not own. */
    private static OpaqueDataBuffer borrow(NativeOps ops, Pointer storage, int length) {
        OpaqueDataBuffer buffer = ops.dbCreateExternalDataBuffer(length, DataType.FLOAT.toInt(), null, storage);
        assertNotNull(buffer);
        assertFalse(buffer.isNull());
        return buffer;
    }

    private static void copy(NativeOps ops, OpaqueDataBuffer target, OpaqueDataBuffer source, int length) {
        ops.clearLastError();
        ops.copyBuffer(target, length, source, 0, 0);
        assertEquals(0, ops.lastErrorCode(), ops::lastErrorMessage);
    }

    private interface Body {
        void run() throws Exception;
    }

    /** Runs {@code body} on a new thread, so it uses that thread's own streams, and rethrows its failure. */
    private static void runOnThread(String name, Body body) {
        AtomicReference<Throwable> failure = new AtomicReference<>();
        Thread thread = new Thread(() -> {
            try {
                body.run();
            } catch (Throwable t) {
                failure.set(t);
            }
        }, name);
        thread.start();
        try {
            thread.join(60000);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new AssertionError(e);
        }
        assertFalse(thread.isAlive(), name + " must finish");
        if (failure.get() != null) throw new AssertionError(name + " failed", failure.get());
    }

    private static OpaqueDataBuffer track(List<OpaqueDataBuffer> buffers, OpaqueDataBuffer buffer) {
        buffers.add(buffer);
        return buffer;
    }

    private static void releaseAll(NativeOps ops, List<OpaqueDataBuffer> buffers, int device) {
        for (int i = buffers.size() - 1; i >= 0; i--) release(ops, buffers.get(i), device);
        buffers.clear();
    }

    /** A buffer on the current device whose special copy holds {@code values}. */
    private static OpaqueDataBuffer deviceBuffer(NativeOps ops, float[] values) {
        OpaqueDataBuffer buffer = ops.allocateDataBuffer(values.length, DataType.FLOAT.toInt(), true);
        assertNotNull(buffer);
        assertFalse(ops.dbSpecialBuffer(buffer).isNull());
        new FloatPointer(ops.dbPrimaryBuffer(buffer)).put(values);
        ops.dbTickHostWrite(buffer);
        ops.dbSyncToSpecial(buffer);
        return buffer;
    }

    private static float[] primary(NativeOps ops, OpaqueDataBuffer buffer, int length) {
        float[] values = new float[length];
        new FloatPointer(ops.dbPrimaryBuffer(buffer)).get(values);
        return values;
    }

    private static void release(NativeOps ops, OpaqueDataBuffer buffer, int device) {
        if (buffer == null) return;
        ops.setDevice(device);
        ops.streamSynchronize(ops.lcExecutionStream(ops.defaultLaunchContext()));
        ops.deleteDataBuffer(buffer);
    }

    /** The leading values of the special allocation, marked as the newest write first. */
    private static float[] readSpecial(NativeOps ops, OpaqueDataBuffer buffer, int length) {
        ops.dbTickDeviceWrite(buffer);
        ops.dbSyncToPrimary(buffer);
        return primary(ops, buffer, length);
    }

    private static float[] filled(int length, float value) {
        float[] values = new float[length];
        Arrays.fill(values, value);
        return values;
    }

    private static float[] refillValues(int length) {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) values[i] = 100f + 0.5f * i;
        return values;
    }

    private static float[] ramp(int length) {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) values[i] = i - 8.25f;
        return values;
    }

    /** One diagnostic message: {@code NAME: key=value ... word ...}. */
    private static final class LedgerEvent {
        final int index;
        final String name;
        final String message;
        final Map<String, String> fields = new HashMap<>();
        final Set<String> words = new HashSet<>();

        LedgerEvent(int index, String message) {
            this.index = index;
            this.message = message;
            int colon = message.indexOf(':');
            this.name = colon < 0 ? message : message.substring(0, colon);
            if (colon < 0) return;
            for (String token : message.substring(colon + 1).trim().split("\\s+")) {
                int equals = token.indexOf('=');
                if (equals > 0) fields.put(token.substring(0, equals), token.substring(equals + 1));
                else if (!token.isEmpty()) words.add(token.replace(",", ""));
            }
        }

        boolean is(String expected) {
            return name.equals(expected);
        }

        boolean is(String expected, String key, long address) {
            return is(expected) && fields.containsKey(key) && address(key) == address;
        }

        boolean has(String word) {
            return words.contains(word);
        }

        long address(String key) {
            String value = text(key);
            if ("(nil)".equals(value)) return 0L;
            assertTrue(value.startsWith("0x"), () -> key + " is not an address in " + message);
            return Long.parseUnsignedLong(value.substring(2), 16);
        }

        long number(String key) {
            return Long.parseLong(text(key));
        }

        String text(String key) {
            String value = fields.get(key);
            assertNotNull(value, () -> "no " + key + " in " + message);
            return value;
        }

        @Override
        public String toString() {
            return index + ": " + message;
        }
    }
}
