/* ******************************************************************************
 * Copyright (c) Contributors to the Eclipse Foundation
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Exercises the real native MemoryCounter without GPU allocations, using isolated synthetic
 * charges through the backend-neutral {@link Environment} accounting API.
 */
@Tag("cuda-only")
@Isolated("Temporarily injects native accounting states and restores every counter/limit")
class CudaMemoryCounterTransferTest {
    private static final int HOST = 0;
    private static final int DEVICE = 10;

    @Test
    void corruptChargesThrowBeforeLimitsOrMutation() {
        try (Counters c = new Counters()) {
            for (boolean commit : new boolean[]{false, true}) {
                c.state(0, 0, 8);
                c.reject(0, 8, 1, 8, commit, "source debit exceeds charge");
                c.state(4, 0, 8);
                c.reject(0, 8, 0, 8, commit, "source debit exceeds charge");
                c.state(8, 0, 4);
                c.reject(0, 8, 1, 8, commit, "DEVICE group debit exceeds charge");
                c.reject(0, 8, 0, 8, commit, "DEVICE group debit exceeds charge");
                c.state(-1, 0, 8);
                c.reject(0, 1, 1, 1, commit, "negative source");
                c.state(8, -1, 8);
                c.reject(0, 8, 1, 8, commit, "negative target");
                c.state(8, 0, -1);
                c.reject(0, 8, 1, 8, commit, "negative DEVICE group");
                c.state(8, Long.MAX_VALUE, 8);
                c.reject(0, 8, 1, 8, commit, "target overflow");
                c.state(0, 0, Long.MAX_VALUE);
                c.reject(-1, 0, 1, 1, commit, "DEVICE group overflow");
                c.state(0, 0, 0);
                c.reject(0, -1, 1, 0, commit, "invalid allocation charge or device");
                c.reject(-1, 1, 1, 1, commit, "invalid allocation charge or device");
                c.reject(0, 0, -1, 1, commit, "invalid allocation charge or device");
            }
        }
    }

    @Test
    void capacityRefusalIsUnchangedAndExactNetCapacitySucceeds() {
        try (Counters c = new Counters()) {
            c.state(8, 0, 8);
            c.deviceLimit(0, 8);
            c.deviceLimit(1, 7);
            c.env.setGroupLimit(DEVICE, 8);
            for (boolean commit : new boolean[]{false, true}) {
                assertFalse(c.transfer(0, 8, 1, 8, commit));
                c.assertState(8, 0, 8);
            }
            c.deviceLimit(1, 8);
            assertTrue(c.transfer(0, 8, 1, 8, false));
            c.assertState(8, 0, 8);
            assertTrue(c.transfer(0, 8, 1, 8, true));
            c.assertState(0, 8, 8);
            // Lowering a cap below an existing charge must not prevent releasing it.
            c.deviceLimit(1, 1);
            c.env.setGroupLimit(DEVICE, 1);
            assertTrue(c.transfer(1, 8, 1, 8, true));
            assertTrue(c.transfer(1, 8, 1, 4, true));
            c.assertState(0, 4, 4);
            assertTrue(c.transfer(1, 4, -99, 0, true));
            c.assertState(0, 0, 0);
            assertTrue(c.transfer(-99, 0, -98, 0, true));
            // Group cap rejects positive net growth independently of device caps.
            c.deviceLimit(0, 8);
            assertFalse(c.transfer(-1, 0, 0, 2, true));
            c.assertState(0, 0, 0);
            assertTrue(c.transfer(-1, 0, 0, 1, true));
            c.assertState(1, 0, 1);
        }
    }

    @Test
    void corruptHostChargesThrowBeforeLimitsOrMutation() {
        try (HostCounters c = new HostCounters()) {
            for (boolean commit : new boolean[]{false, true}) {
                c.state(0);
                c.rejectReserve(8, 2, commit, "HOST accounting invariant violated");
                c.state(4);
                c.rejectReserve(8, 1, commit, "HOST accounting invariant violated");
                c.rejectReserve(8, 0, commit, "HOST accounting invariant violated");
                c.state(-1);
                c.rejectReserve(0, 3, commit, "HOST accounting invariant violated");
                c.rejectReserve(0, 0, commit, "HOST accounting invariant violated");
                c.state(Long.MAX_VALUE);
                c.rejectReserve(0, 1, commit, "HOST accounting invariant violated");
            }
        }
    }

    @Test
    void invalidHostArgumentsAndDebitsNeverMutateAccounting() {
        try (HostCounters c = new HostCounters()) {
            c.state(8);
            for (boolean commit : new boolean[]{false, true}) {
                c.rejectReserve(-1, 1, commit, "invalid HOST charge or growth");
                c.rejectReserve(0, -1, commit, "invalid HOST charge or growth");
            }
            c.rejectRelease(-1, "invalid HOST debit");
            c.rejectRelease(9, "HOST accounting invariant violated");
            // A cap lowered below the charge cannot block releasing that charge.
            c.release(8);
            c.assertState(0);
            c.release(0);
            c.assertState(0);
            c.rejectRelease(1, "HOST accounting invariant violated");
            c.state(-1);
            c.rejectRelease(0, "HOST accounting invariant violated");
        }
    }

    @Test
    void hostExactCapacitySucceedsAndOneByteOverIsUnchanged() {
        try (HostCounters c = new HostCounters()) {
            c.state(8);
            c.env.setGroupLimit(HOST, 12);
            for (boolean commit : new boolean[]{false, true}) {
                assertFalse(c.reserve(8, 5, commit));
                c.assertState(8);
            }
            assertTrue(c.reserve(8, 4, false));
            c.assertState(8);
            assertTrue(c.reserve(8, 4, true));
            c.assertState(12);
            c.release(4);
            c.assertState(8);
            c.env.setGroupLimit(HOST, 1);
            for (boolean commit : new boolean[]{false, true}) {
                assertTrue(c.reserve(8, 0, commit));
                c.assertState(8);
            }
        }
    }

    @Test
    void hostReservationsRecheckCapacityAndRollbackExactlyTheirGrowth() {
        try (HostCounters c = new HostCounters()) {
            c.state(8); // Two synthetic owners already charged four bytes each.
            c.env.setGroupLimit(HOST, 14);
            assertTrue(c.reserve(4, 4, false));
            c.assertState(8);
            assertTrue(c.reserve(4, 4, false));
            c.assertState(8);
            assertTrue(c.reserve(4, 4, true));
            c.assertState(12);
            // The second owner's earlier dry-run is not a reservation.
            assertFalse(c.reserve(4, 4, true));
            c.assertState(12);
            c.release(4);
            c.assertState(8);
            // Two successful reservations retain independent rollback deltas.
            assertTrue(c.reserve(4, 2, true));
            c.assertState(10);
            assertTrue(c.reserve(4, 4, true));
            c.assertState(14);
            c.release(4);
            c.assertState(10);
            c.release(2);
            c.assertState(8);
        }
    }

    /** HOST coverage needs the CUDA MemoryCounter binding, but not two physical GPUs. */
    private static final class HostCounters implements AutoCloseable {
        final Environment env;
        final long original;
        final long limit;
        final int softLimit;

        HostCounters() {
            assumeTrue("CUDA".equalsIgnoreCase(Nd4j.getExecutioner()
                    .getEnvironmentInformation().getProperty("backend")), "CUDA MemoryCounter required");
            env = Nd4j.getEnvironment();
            original = snapshot();
            assertTrue(original >= 0, "Pre-existing HOST accounting corruption");
            limit = env.getGroupLimit(HOST);
            softLimit = env.memoryCounterSoftLimitPercent();
            // Make synthetic cap cases independent of the machine's free RAM.
            env.setMemoryCounterSoftLimitPercent(0);
        }

        long snapshot() {
            return env.getGroupCounter(HOST);
        }

        void state(long allocated) {
            // Reset through zero rather than subtracting two extreme signed values.
            // No native allocation/free is performed while synthetic charges are active.
            env.memoryCounterCountOutGroup(HOST, snapshot());
            env.memoryCounterCountInGroup(HOST, allocated);
        }

        boolean reserve(long owned, long growth, boolean commit) {
            return env.memoryCounterReserveHostGrowth(owned, growth, commit);
        }

        void release(long bytes) {
            env.memoryCounterReleaseHostGrowth(bytes);
        }

        void rejectReserve(long owned, long growth, boolean commit, String reason) {
            long before = snapshot();
            env.setGroupLimit(HOST, 1);
            RuntimeException error = assertThrows(RuntimeException.class, () -> reserve(owned, growth, commit));
            assertTrue(error.getMessage().contains(reason), error.getMessage());
            assertEquals(before, snapshot(), "Rejected HOST reservation must not change accounting");
        }

        void rejectRelease(long bytes, String reason) {
            long before = snapshot();
            RuntimeException error = assertThrows(RuntimeException.class, () -> release(bytes));
            assertTrue(error.getMessage().contains(reason), error.getMessage());
            assertEquals(before, snapshot(), "Rejected HOST debit must not change accounting");
        }

        void assertState(long allocated) {
            assertEquals(allocated, snapshot(), "HOST accounting");
        }

        @Override
        public void close() {
            try {
                state(original);
                assertEquals(original, snapshot(), "Restore original HOST accounting");
            } finally {
                try {
                    env.setGroupLimit(HOST, limit);
                } finally {
                    env.setMemoryCounterSoftLimitPercent(softLimit);
                }
            }
        }
    }

    /**
     * Synthetic DEVICE accounting over two ledger slots. Slot 0 is the calling thread's device
     * and slot 1 the next device; negative ids pass through unchanged so invalid-device and
     * zero-charge cases still reach the native validation.
     */
    private static final class Counters implements AutoCloseable {
        final Environment env;
        final int[] devices;
        final long[] original;
        final long[] limits;

        Counters() {
            assumeTrue("CUDA".equalsIgnoreCase(Nd4j.getExecutioner()
                    .getEnvironmentInformation().getProperty("backend")), "CUDA MemoryCounter required");
            int numDevices = Nd4j.getAffinityManager().getNumberOfDevices();
            assumeTrue(numDevices >= 2, "Two device counters required");
            env = Nd4j.getEnvironment();
            int first = Nd4j.getAffinityManager().getDeviceForCurrentThread();
            devices = new int[]{first, (first + 1) % numDevices};
            original = snapshot();
            for (long value : original) assertTrue(value >= 0, "Pre-existing accounting corruption");
            limits = new long[]{env.getDeviceLimit(devices[0]), env.getDeviceLimit(devices[1]),
                    env.getGroupLimit(DEVICE)};
        }

        int device(int slot) {
            return slot == 0 || slot == 1 ? devices[slot] : slot;
        }

        void deviceLimit(int slot, long bytes) {
            env.setDeviceLimit(device(slot), bytes);
        }

        long[] snapshot() {
            return new long[]{env.getDeviceCounter(devices[0]), env.getDeviceCounter(devices[1]),
                    env.getGroupCounter(DEVICE)};
        }

        void state(long source, long target, long group) {
            long[] before = snapshot();
            // These legacy counter mutators deliberately inject corrupt states;
            // no real allocation is made or freed while the synthetic state is active.
            env.memoryCounterCountIn(devices[0], source - before[0]);
            env.memoryCounterCountIn(devices[1], target - before[1]);
            env.memoryCounterCountInGroup(DEVICE, group - before[2]);
        }

        boolean transfer(int source, long from, int target, long to, boolean commit) {
            return env.memoryCounterTransferDeviceAllocation(device(source), from, device(target), to, commit);
        }

        void reject(int source, long from, int target, long to, boolean commit, String reason) {
            long[] before = snapshot();
            // Invariant errors must take precedence over ordinary cap rejection.
            deviceLimit(0, 1);
            deviceLimit(1, 1);
            env.setGroupLimit(DEVICE, 1);
            RuntimeException error = assertThrows(RuntimeException.class,
                    () -> transfer(source, from, target, to, commit));
            assertTrue(error.getMessage().contains(reason), error.getMessage());
            assertArrayEquals(before, snapshot(), "Rejected transfer must not change counters");
        }

        void assertState(long source, long target, long group) {
            assertArrayEquals(new long[]{source, target, group}, snapshot());
        }

        @Override
        public void close() {
            try {
                state(original[0], original[1], original[2]);
                assertArrayEquals(original, snapshot(), "Restore all original accounting");
            } finally {
                env.setDeviceLimit(devices[0], limits[0]);
                env.setDeviceLimit(devices[1], limits[1]);
                env.setGroupLimit(DEVICE, limits[2]);
            }
        }
    }
}
