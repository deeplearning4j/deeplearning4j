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

import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

/**
 * The backend-neutral host-read counter: the ONE source of truth for "did this code pull device
 * data to the host".
 *
 * <p>Native {@code sd::DataBuffer::recordHostRead} ticks it where a device-to-host copy actually
 * happens - the refresh of a buffer's host copy from its device copy ({@code syncToPrimary}) on
 * the CUDA and Vulkan backends. A transfer always moves the whole buffer, whatever view
 * triggered it (an {@code INDArray#getDouble} on one element of a vocabulary row transfers the
 * row). The CPU backend has no device copy and never records a read.</p>
 *
 * <p>Wide reads: a read of a buffer of at least {@link #watchReadsOfAtLeast} elements is also
 * counted in {@link Snapshot#getWideReads()}. A caller that must never pull a whole row (a
 * logits row of width V) watches V; scalar and top-k readbacks never reach it.</p>
 *
 * <p>The counters are process-wide. Measure with a {@link #snapshot()} before and
 * {@link Snapshot#since} after the code under test, on a quiet JVM.</p>
 */
public final class HostReadCounter {

    private HostReadCounter() {
    }

    /** Immutable counter values; {@link #since} gives the delta from an earlier snapshot. */
    public static final class Snapshot {
        private final long reads;
        private final long bytes;
        private final long wideReads;

        Snapshot(long reads, long bytes, long wideReads) {
            this.reads = reads;
            this.bytes = bytes;
            this.wideReads = wideReads;
        }

        /** Device-to-host refreshes of a buffer's host copy. */
        public long getReads() {
            return reads;
        }

        /** Bytes those refreshes moved. */
        public long getBytes() {
            return bytes;
        }

        /** Reads of a buffer of at least the watched element count. */
        public long getWideReads() {
            return wideReads;
        }

        /** The counts accumulated since {@code earlier}. */
        public Snapshot since(Snapshot earlier) {
            return new Snapshot(reads - earlier.reads, bytes - earlier.bytes, wideReads - earlier.wideReads);
        }

        @Override
        public String toString() {
            return "HostReads[reads=" + reads + ", bytes=" + bytes + ", wideReads=" + wideReads + "]";
        }
    }

    /** The current process-wide counts. */
    public static Snapshot snapshot() {
        NativeOps ops = Nd4j.getNativeOps();
        return new Snapshot(ops.dbHostReadCount(), ops.dbHostReadBytes(), ops.dbHostWideReadCount());
    }

    /** Zero every count (the wide-read watch width is kept). */
    public static void reset() {
        Nd4j.getNativeOps().dbResetHostReadStats();
    }

    /**
     * Count every following read of a buffer of at least {@code elements} elements as wide.
     * {@code elements <= 0} stops wide counting (the default).
     */
    public static void watchReadsOfAtLeast(long elements) {
        Nd4j.getNativeOps().dbSetHostWideReadThreshold(elements);
    }

    /** Stop counting wide reads. */
    public static void stopWatchingWideReads() {
        watchReadsOfAtLeast(0);
    }
}
