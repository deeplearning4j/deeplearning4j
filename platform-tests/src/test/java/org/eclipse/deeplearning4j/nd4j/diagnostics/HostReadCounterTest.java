/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.nd4j.diagnostics;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Contract of the backend-neutral {@link HostReadCounter}: native {@code sd::DataBuffer::recordHostRead}
 * ticks once per device-to-host refresh of a buffer's host copy ({@code DataBuffer::syncToPrimary}).
 *
 * <ul>
 *   <li>CPU backend: there is no device copy, so no host access of any kind (element reads, vector
 *       reads, scalar views, after any number of ops) ever records a read, byte or wide read.</li>
 *   <li>Device backends (CUDA, Vulkan): the first host read of a device-written buffer records
 *       exactly one read of the WHOLE buffer's bytes; a further host read with no device write in
 *       between transfers nothing and records nothing; a new device write makes the next host read
 *       record one full-buffer read again.</li>
 *   <li>Wide reads: with {@link HostReadCounter#watchReadsOfAtLeast} at N, a read of an N-element
 *       buffer is wide and a read of a smaller buffer is not; after
 *       {@link HostReadCounter#stopWatchingWideReads()} nothing is wide.</li>
 *   <li>{@link HostReadCounter#reset()} zeroes reads, bytes and wide reads and keeps the watch width.</li>
 * </ul>
 *
 * <p>The counters are process-wide: every assertion is on a {@link HostReadCounter.Snapshot#since}
 * delta taken around the code under test (other test threads are idle), except the reset check,
 * which asserts the absolute snapshot right after {@code reset()}. The wide-read watch is always
 * restored in {@link #stopWatching()}.</p>
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class HostReadCounterTest extends BaseNd4jTestWithBackends {

    /** Elements of the buffers read in the device tests: large enough to be unmistakable. */
    private static final int N = 1 << 16;

    @Override
    public char ordering() {
        return 'c';
    }

    @AfterEach
    public void stopWatching() {
        HostReadCounter.stopWatchingWideReads();
    }

    /**
     * A fresh, non-view FLOAT vector of {@code n} elements whose current contents were written on
     * the device: every element is {@code value}. On a device backend its host copy is stale.
     */
    private static INDArray deviceWritten(int n, float value) {
        INDArray a = Nd4j.create(DataType.FLOAT, n);
        a.assign(value - 1.0f);
        a.addi(1.0f);
        return a;
    }

    private static void assertAllEqual(float[] values, float expected, String context) {
        for (int i = 0; i < values.length; i++) {
            if (values[i] != expected) {
                fail(context + ": element " + i + " is " + values[i] + ", expected " + expected);
            }
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // CPU: never records
    // ─────────────────────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(120)
    public void testCpuBackendNeverRecordsAHostRead(Nd4jBackend backend) {
        assumeTrue(Nd4j.getEnvironment().isCPU(), "CPU-backend contract");
        // Even a one-element watch must not produce a wide read: nothing is recorded at all.
        HostReadCounter.watchReadsOfAtLeast(1);
        float[] ramp = new float[256];
        for (int i = 0; i < ramp.length; i++) {
            ramp[i] = (i % 13) - 6;
        }
        HostReadCounter.Snapshot before = HostReadCounter.snapshot();
        double checksum = 0;
        for (int round = 0; round < 20; round++) {
            try (INDArray a = Nd4j.create(ramp, new long[]{16, 16}, DataType.FLOAT);
                 INDArray b = deviceWritten(256, round + 2.0f);
                 INDArray m = a.mmul(a);
                 INDArray s = a.add(round);
                 INDArray r = m.sum(1)) {
                for (int i = 0; i < 16; i++) {
                    checksum += m.getDouble(i, i) + s.getDouble(i, 15 - i) + r.getDouble(i);
                }
                checksum += b.toFloatVector()[round];
                checksum += b.toDoubleVector()[255 - round];
                checksum += r.toFloatVector()[0];
                checksum += a.getScalar(round % 16, 3).getDouble(0);
                checksum += s.getFloat(5L);
            }
        }
        HostReadCounter.Snapshot delta = HostReadCounter.snapshot().since(before);
        assertTrue(Double.isFinite(checksum));
        assertEquals(0, delta.getReads(), "the CPU backend has no device copy to read: " + delta);
        assertEquals(0, delta.getBytes(), "the CPU backend moves no bytes: " + delta);
        assertEquals(0, delta.getWideReads(), "the CPU backend records no wide read: " + delta);

        HostReadCounter.reset();
        HostReadCounter.Snapshot zero = HostReadCounter.snapshot();
        assertEquals(0, zero.getReads(), "after reset: " + zero);
        assertEquals(0, zero.getBytes(), "after reset: " + zero);
        assertEquals(0, zero.getWideReads(), "after reset: " + zero);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Device backends: one full-buffer read per device write
    // ─────────────────────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(120)
    public void testDeviceWrittenBufferReadsOnceUntilWrittenAgain(Nd4jBackend backend) {
        assumeFalse(Nd4j.getEnvironment().isCPU(), "device-backend contract (CUDA, Vulkan)");
        try (INDArray a = deviceWritten(N, 3.0f)) {
            HostReadCounter.Snapshot before = HostReadCounter.snapshot();
            float[] first = a.toFloatVector();
            HostReadCounter.Snapshot firstRead = HostReadCounter.snapshot().since(before);
            assertEquals(1, firstRead.getReads(), "first host read of a device-written buffer: " + firstRead);
            assertEquals((long) N * Float.BYTES, firstRead.getBytes(),
                    "a host read moves the whole buffer: " + firstRead);
            assertAllEqual(first, 3.0f, "first read");

            // The host copy is now actual: further reads transfer nothing.
            before = HostReadCounter.snapshot();
            float[] second = a.toFloatVector();
            double element = a.getDouble(N / 3);
            double[] asDoubles = a.toDoubleVector();
            HostReadCounter.Snapshot again = HostReadCounter.snapshot().since(before);
            assertEquals(0, again.getReads(), "a host-actual buffer must not transfer again: " + again);
            assertEquals(0, again.getBytes(), "a host-actual buffer must not move bytes: " + again);
            assertAllEqual(second, 3.0f, "second read");
            assertEquals(3.0, element, 0.0);
            assertEquals(3.0, asDoubles[N - 1], 0.0);

            // A device write makes the host copy stale: one more full-buffer read, even for one element.
            a.addi(2.0f);
            before = HostReadCounter.snapshot();
            double afterWrite = a.getDouble(7);
            HostReadCounter.Snapshot rewritten = HostReadCounter.snapshot().since(before);
            assertEquals(5.0, afterWrite, 0.0);
            assertEquals(1, rewritten.getReads(), "a one-element read after a device write: " + rewritten);
            assertEquals((long) N * Float.BYTES, rewritten.getBytes(),
                    "a one-element read moves the whole buffer: " + rewritten);

            before = HostReadCounter.snapshot();
            float[] third = a.toFloatVector();
            HostReadCounter.Snapshot settled = HostReadCounter.snapshot().since(before);
            assertEquals(0, settled.getReads(), "the element read already refreshed the host copy: " + settled);
            assertAllEqual(third, 5.0f, "read after device write");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(120)
    public void testWideReadThreshold(Nd4jBackend backend) {
        assumeFalse(Nd4j.getEnvironment().isCPU(), "device-backend contract (CUDA, Vulkan)");
        try (INDArray wide = deviceWritten(N, 4.0f);
             INDArray narrow = deviceWritten(N / 2, 6.0f)) {
            HostReadCounter.watchReadsOfAtLeast(N);
            try {
                HostReadCounter.Snapshot before = HostReadCounter.snapshot();
                assertAllEqual(wide.toFloatVector(), 4.0f, "wide buffer");
                HostReadCounter.Snapshot wideRead = HostReadCounter.snapshot().since(before);
                assertEquals(1, wideRead.getReads(), "wide buffer read: " + wideRead);
                assertEquals(1, wideRead.getWideReads(), "an N-element buffer is at the watch width: " + wideRead);
                assertEquals((long) N * Float.BYTES, wideRead.getBytes(), "wide buffer read: " + wideRead);

                before = HostReadCounter.snapshot();
                assertAllEqual(narrow.toFloatVector(), 6.0f, "narrow buffer");
                HostReadCounter.Snapshot narrowRead = HostReadCounter.snapshot().since(before);
                assertEquals(1, narrowRead.getReads(), "narrow buffer read: " + narrowRead);
                assertEquals(0, narrowRead.getWideReads(), "an N/2-element buffer is below the watch width: " + narrowRead);
                assertEquals((long) (N / 2) * Float.BYTES, narrowRead.getBytes(), "narrow buffer read: " + narrowRead);

                HostReadCounter.stopWatchingWideReads();
                wide.addi(1.0f);
                before = HostReadCounter.snapshot();
                assertAllEqual(wide.toFloatVector(), 5.0f, "wide buffer after stop");
                HostReadCounter.Snapshot unwatched = HostReadCounter.snapshot().since(before);
                assertEquals(1, unwatched.getReads(), "the read itself is still counted: " + unwatched);
                assertEquals(0, unwatched.getWideReads(), "no wide reads once watching stopped: " + unwatched);
            } finally {
                HostReadCounter.stopWatchingWideReads();
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(120)
    public void testResetZeroesCountsAndKeepsWatchWidth(Nd4jBackend backend) {
        assumeFalse(Nd4j.getEnvironment().isCPU(), "device-backend contract (CUDA, Vulkan)");
        try (INDArray a = deviceWritten(N, 2.0f)) {
            HostReadCounter.watchReadsOfAtLeast(N);
            try {
                // Make every counter non-zero first.
                assertAllEqual(a.toFloatVector(), 2.0f, "before reset");
                HostReadCounter.Snapshot nonZero = HostReadCounter.snapshot();
                assertTrue(nonZero.getReads() > 0 && nonZero.getBytes() > 0 && nonZero.getWideReads() > 0,
                        "counters must be non-zero before reset: " + nonZero);

                HostReadCounter.reset();
                HostReadCounter.Snapshot zero = HostReadCounter.snapshot();
                assertEquals(0, zero.getReads(), "after reset: " + zero);
                assertEquals(0, zero.getBytes(), "after reset: " + zero);
                assertEquals(0, zero.getWideReads(), "after reset: " + zero);

                // reset() keeps the watch width: the next N-element read is still wide.
                a.addi(1.0f);
                HostReadCounter.Snapshot before = HostReadCounter.snapshot();
                assertAllEqual(a.toFloatVector(), 3.0f, "after reset");
                HostReadCounter.Snapshot delta = HostReadCounter.snapshot().since(before);
                assertEquals(1, delta.getReads(), "read after reset: " + delta);
                assertEquals(1, delta.getWideReads(), "reset must keep the wide-read watch width: " + delta);
            } finally {
                HostReadCounter.stopWatchingWideReads();
            }
        }
    }
}
