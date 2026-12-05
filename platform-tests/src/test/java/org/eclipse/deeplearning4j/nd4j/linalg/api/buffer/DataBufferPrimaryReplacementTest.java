/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional
 * information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.javacpp.indexer.FloatIndexer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.OpaqueDataBuffer;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Replacing a DataBuffer's host (primary) or device (special) storage must leave libnd4j's memory counters
 * charged with exactly what the buffer discharges when it closes: a replaced owned primary is freed, an
 * adopted pointer is never charged, and a length change moves the owned primary's charge with it. Also
 * covers the Java constructors that feed those paths: the CPU array constructors and the CUDA
 * pointer-adopting constructor.
 */
@NativeTag
@Isolated("Reads process-wide native memory counters and toggles debug mode")
public class DataBufferPrimaryReplacementTest {
    private static final int ELEMENTS = 17;
    private static final long BYTES = ELEMENTS * 4L;
    private static final int SHRUNK = 9;
    private static final long SHRUNK_BYTES = SHRUNK * 4L;
    private static final int HOST_GROUP = 0;    // memory::MemoryType::HOST
    private static final int DEVICE_GROUP = 10; // memory::MemoryType::DEVICE

    @Test
    public void adoptingAnExternalPrimaryFreesTheOwnedOne() {
        boolean cuda = requireCpuOrCuda();
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        Ledger ledger = Ledger.afterWarmUp(ops, cuda);

        try (FloatPointer external = new FloatPointer(ELEMENTS);
             Owned buffer = new Owned(ops, ELEMENTS, true)) {
            ledger.assertDelta("allocated", BYTES, BYTES);

            ops.dbSetPrimaryBuffer(buffer.get(), external, ELEMENTS);
            assertEquals(external.address(), ops.dbPrimaryBuffer(buffer.get()).address());
            assertEquals(ELEMENTS, ops.dbBufferLength(buffer.get()));
            ledger.assertDelta("adopted an external primary", 0, BYTES);

            buffer.close();
            ledger.assertDelta("closed", 0, 0);
        }
    }

    @Test
    public void reassigningTheOwnedPrimaryKeepsOwnership() {
        boolean cuda = requireCpuOrCuda();
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        Ledger ledger = Ledger.afterWarmUp(ops, cuda);

        try (Owned buffer = new Owned(ops, ELEMENTS, true)) {
            Pointer primary = ops.dbPrimaryBuffer(buffer.get());
            ops.dbSetPrimaryBuffer(buffer.get(), primary, ELEMENTS);
            assertEquals(primary.address(), ops.dbPrimaryBuffer(buffer.get()).address());
            ledger.assertDelta("same primary reassigned", BYTES, BYTES);

            if (!cuda) {
                // without a separate device copy, a shorter length shrinks the owned primary in place
                ops.dbSetPrimaryBuffer(buffer.get(), primary, SHRUNK);
                assertEquals(SHRUNK, ops.dbBufferLength(buffer.get()));
                ledger.assertDelta("same primary at a shorter length", SHRUNK_BYTES, SHRUNK_BYTES);
                assertCanaryIntact(ops, buffer.get(), "after shrinking in place");
            }

            buffer.close();
            ledger.assertDelta("closed", 0, 0);
        }
    }

    @Test
    public void primaryLengthChangeBesideAnOwnedSpecialIsRefused() {
        assumeTrue(isBackend("CUDA"), "needs a separately allocated device copy");
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        Ledger ledger = Ledger.afterWarmUp(ops, true);

        try (FloatPointer larger = new FloatPointer(ELEMENTS + 4);
             FloatPointer external = new FloatPointer(ELEMENTS);
             Owned buffer = new Owned(ops, ELEMENTS, true)) {
            long primary = ops.dbPrimaryBuffer(buffer.get()).address();
            ledger.assertDelta("allocated", BYTES, BYTES);

            RuntimeException refused = assertThrows(RuntimeException.class,
                    () -> ops.dbSetPrimaryBuffer(buffer.get(), larger, ELEMENTS + 4));
            assertTrue(String.valueOf(refused.getMessage()).contains("cannot change the length"), refused.getMessage());
            ops.clearLastError();
            assertEquals(primary, ops.dbPrimaryBuffer(buffer.get()).address());
            assertEquals(ELEMENTS, ops.dbBufferLength(buffer.get()));
            ledger.assertDelta("refused", BYTES, BYTES);

            ops.dbSetPrimaryBuffer(buffer.get(), external, ELEMENTS);
            assertEquals(external.address(), ops.dbPrimaryBuffer(buffer.get()).address());
            ledger.assertDelta("adopted a same-length primary", 0, BYTES);

            buffer.close();
            ledger.assertDelta("closed", 0, 0);
        }
    }

    @Test
    public void growingThroughAnAdoptedSpecialMovesThePrimaryCharge() {
        assumeTrue(isBackend("CUDA"), "needs a separately allocated device copy");
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        Ledger ledger = Ledger.afterWarmUp(ops, true);
        // larger than the old primary's padded allocation, so syncToPrimary has to replace it
        int grown = 20_000;
        long grownBytes = grown * 4L;

        try (FloatPointer input = new FloatPointer(grown);
             FloatPointer output = new FloatPointer(grown);
             Owned donor = new Owned(ops, grown, false);
             Owned buffer = new Owned(ops, ELEMENTS, true)) {
            for (int i = 0; i < grown; i++)
                input.put(i, i * 0.25f);
            ledger.assertDelta("allocated", BYTES, BYTES + grownBytes);

            ops.dbSetSpecialBuffer(buffer.get(), ops.dbSpecialBuffer(donor.get()), grown);
            assertEquals(grown, ops.dbBufferLength(buffer.get()));
            // the owned special is freed; the owned primary is now charged the new length it will discharge
            ledger.assertDelta("adopted a larger special", grownBytes, grownBytes);

            // allocateSpecial may allocate asynchronously on the context stream;
            // NativeOps.memcpySync uses the per-thread stream instead.
            assertEquals(1, ops.streamSynchronize(ops.lcExecutionStream(ops.defaultLaunchContext())));
            assertEquals(1, ops.memcpySync(ops.dbSpecialBuffer(buffer.get()), input, grownBytes, 1, null),
                    ops.lastErrorMessage());
            ops.dbTickDeviceWrite(buffer.get());

            ops.dbSyncToPrimary(buffer.get());
            ledger.assertDelta("synced into a replacement primary", grownBytes, grownBytes);
            Pointer.memcpy(output, ops.dbPrimaryBuffer(buffer.get()), grownBytes);
            assertArrayEquals(toArray(input, grown), toArray(output, grown), 0.0f);
            assertCanaryIntact(ops, buffer.get(), "after syncToPrimary replaced the primary");

            buffer.close();
            ledger.assertDelta("adopter closed", 0, grownBytes);
            donor.close();
            ledger.assertDelta("donor closed", 0, 0);
        }
    }

    @Test
    public void shrinkingThroughAnAdoptedSpecialMovesThePrimaryCharge() {
        assumeTrue(isBackend("CUDA"), "needs a separately allocated device copy");
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        Ledger ledger = Ledger.afterWarmUp(ops, true);

        try (Owned donor = new Owned(ops, SHRUNK, false);
             Owned buffer = new Owned(ops, ELEMENTS, true)) {
            ledger.assertDelta("allocated", BYTES, BYTES + SHRUNK_BYTES);

            ops.dbSetSpecialBuffer(buffer.get(), ops.dbSpecialBuffer(donor.get()), SHRUNK);
            assertEquals(SHRUNK, ops.dbBufferLength(buffer.get()));
            ledger.assertDelta("adopted a smaller special", SHRUNK_BYTES, SHRUNK_BYTES);
            // the primary keeps its allocation, so its canary no longer sits at the new length
            assertCanaryIntact(ops, buffer.get(), "after shrinking");

            buffer.close();
            ledger.assertDelta("adopter closed", 0, SHRUNK_BYTES);
            donor.close();
            ledger.assertDelta("donor closed", 0, 0);
        }
    }

    @Test
    public void cpuBufferLengthMayShrinkButNotGrow() {
        assumeTrue(isBackend("CPU"), "on CPU the primary is the only storage");
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        Ledger ledger = Ledger.afterWarmUp(ops, false);

        try (Owned buffer = new Owned(ops, ELEMENTS, true)) {
            ledger.assertDelta("allocated", BYTES, 0);

            RuntimeException refused = assertThrows(RuntimeException.class,
                    () -> ops.dbSetSpecialBuffer(buffer.get(), (Pointer) null, ELEMENTS + 4));
            assertTrue(String.valueOf(refused.getMessage()).contains("cannot grow"), refused.getMessage());
            ops.clearLastError();
            assertEquals(ELEMENTS, ops.dbBufferLength(buffer.get()));
            ledger.assertDelta("refused", BYTES, 0);

            ops.dbSetSpecialBuffer(buffer.get(), (Pointer) null, SHRUNK);
            assertEquals(SHRUNK, ops.dbBufferLength(buffer.get()));
            ledger.assertDelta("shrunk", SHRUNK_BYTES, 0);
            assertCanaryIntact(ops, buffer.get(), "after shrinking");

            buffer.close();
            ledger.assertDelta("closed", 0, 0);
        }
    }

    @Test
    public void arrayBufferCopiesIntoNativeMemoryItOwns() {
        boolean cuda = requireCpuOrCuda();
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertNull(Nd4j.getMemoryManager().getCurrentWorkspace(), "measures a detached buffer");
        float[] values = new float[1 << 20];
        for (int i = 0; i < values.length; i++)
            values[i] = i * 0.5f;
        long bytes = values.length * 4L;
        Nd4j.createBuffer(new float[ELEMENTS]).close();
        Ledger ledger = Ledger.afterWarmUp(ops, cuda);
        long javaCppBytes = Pointer.totalBytes();

        DataBuffer buffer = Nd4j.createBuffer(values);
        try {
            // a JavaCPP copy of the array would be counted here, and nothing frees it under nopointergc
            long javaCppGrowth = Pointer.totalBytes() - javaCppBytes;
            assertTrue(javaCppGrowth < bytes / 2, "JavaCPP memory grew by " + javaCppGrowth + " bytes");
            ledger.assertDelta("created", bytes, bytes);
            assertEquals(DataType.FLOAT, buffer.dataType());
            assertArrayEquals(values, buffer.asFloat(), 0.0f);
        } finally {
            buffer.close();
        }
        ledger.assertDelta("closed", 0, 0);
    }

    @Test
    public void cudaPointerBufferAdoptsTheCallersHostMemory() {
        assumeTrue(isBackend("CUDA"), "the CPU constructor allocates no native memory for a pointer");
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        int length = 1024;
        long bytes = length * 4L;
        Ledger ledger = Ledger.afterWarmUp(ops, true);

        try (FloatPointer host = new FloatPointer(length)) {
            for (int i = 0; i < length; i++)
                host.put(i, i - 0.75f);

            DataBuffer buffer = Nd4j.createBuffer(host, DataType.FLOAT, length, FloatIndexer.create(host));
            try {
                // the caller's pointer is the host copy, so only the device copy is native memory
                ledger.assertDelta("created", 0, bytes);
                assertEquals(host.address(), ops.dbPrimaryBuffer(buffer.opaqueBuffer()).address());
                for (int i = 0; i < length; i++)
                    assertEquals(i - 0.75f, buffer.getFloat(i), 0.0f, "host element " + i);
                // The first device consumer uploads the host copy on its own stream (no eager upload at
                // construction). Act as that consumer, then give the device copy authority so the host read
                // below downloads it over the caller's memory: the values survive only if the upload landed.
                OpaqueDataBuffer opaque = buffer.opaqueBuffer();
                ops.dbSyncToSpecial(opaque);
                ops.dbTickDeviceWrite(opaque);
                for (int i = 0; i < length; i++)
                    assertEquals(i - 0.75f, buffer.getFloat(i), 0.0f, "device element " + i);
            } finally {
                buffer.close();
            }
            ledger.assertDelta("closed", 0, 0);
        }
    }

    private static boolean isBackend(String name) {
        return name.equalsIgnoreCase(Nd4j.getExecutioner().getEnvironmentInformation().getProperty("backend"));
    }

    /** The counter expectations follow the CPU and CUDA allocation conventions; returns whether this is CUDA. */
    private static boolean requireCpuOrCuda() {
        boolean cuda = isBackend("CUDA");
        assumeTrue(cuda || isBackend("CPU"), "CPU or CUDA backend");
        return cuda;
    }

    private static float[] toArray(FloatPointer pointer, int length) {
        float[] values = new float[length];
        pointer.get(values);
        return values;
    }

    /**
     * In debug mode dbSetConstant runs DataBuffer::validateIntegrity, which throws when the primary's canary
     * is damaged; marking the buffer non-constant changes nothing else.
     */
    private static void assertCanaryIntact(NativeOps ops, OpaqueDataBuffer buffer, String step) {
        Environment env = Nd4j.getEnvironment();
        boolean debug = env.isDebug();
        env.setDebug(true);
        try {
            ops.clearLastError();
            assertTrue(ops.dbSetConstant(buffer, false), step);
            assertEquals(0, ops.lastErrorCode(), step + ": " + ops.lastErrorMessage());
        } finally {
            env.setDebug(debug);
        }
    }

    /** A raw native buffer. Nothing else frees these, so it is deleted exactly once. */
    private static final class Owned implements AutoCloseable {
        private final NativeOps ops;
        private OpaqueDataBuffer buffer;

        Owned(NativeOps ops, long elements, boolean allocateBoth) {
            this.ops = ops;
            this.buffer = ops.allocateDataBuffer(elements, DataType.FLOAT.toInt(), allocateBoth);
            assertNotNull(buffer, ops.lastErrorMessage());
            assertFalse(buffer.isNull(), ops.lastErrorMessage());
        }

        OpaqueDataBuffer get() {
            assertNotNull(buffer, "buffer already deleted");
            return buffer;
        }

        @Override
        public void close() {
            OpaqueDataBuffer deleting = buffer;
            buffer = null;
            if (deleting != null)
                ops.deleteDataBuffer(deleting);
        }
    }

    /**
     * Counter values taken after one allocate/delete cycle, so lazy backend setup cannot land inside a step.
     * Per-device counters are summed because each device's share is not what these tests are about.
     */
    private static final class Ledger {
        private final Environment env = Nd4j.getEnvironment();
        private final boolean cuda;
        private final int devices;
        private final long host;
        private final long deviceGroup;
        private final long perDevice;

        private Ledger(boolean cuda, int devices) {
            this.cuda = cuda;
            this.devices = devices;
            this.host = env.getGroupCounter(HOST_GROUP);
            this.deviceGroup = env.getGroupCounter(DEVICE_GROUP);
            this.perDevice = perDeviceSum();
        }

        static Ledger afterWarmUp(NativeOps ops, boolean cuda) {
            if (cuda)
                assertEquals(1, ops.streamSynchronize(ops.lcExecutionStream(ops.defaultLaunchContext())));
            new Owned(ops, ELEMENTS, true).close();
            return new Ledger(cuda, cuda ? ops.getAvailableDevices() : 1);
        }

        private long perDeviceSum() {
            long sum = 0;
            for (int device = 0; device < devices; device++)
                sum += env.getDeviceCounter(device);
            return sum;
        }

        /** On CPU the primary is the device's memory, so the per-device counters follow the host bytes. */
        void assertDelta(String step, long hostBytes, long deviceBytes) {
            assertEquals(hostBytes, env.getGroupCounter(HOST_GROUP) - host, step + ": HOST group counter");
            assertEquals(cuda ? deviceBytes : 0, env.getGroupCounter(DEVICE_GROUP) - deviceGroup,
                    step + ": DEVICE group counter");
            assertEquals(cuda ? deviceBytes : hostBytes, perDeviceSum() - perDevice, step + ": per-device counters");
        }
    }
}
