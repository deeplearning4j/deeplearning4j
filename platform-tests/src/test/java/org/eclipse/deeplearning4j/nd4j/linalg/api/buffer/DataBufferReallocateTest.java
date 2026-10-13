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

package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.bytedeco.javacpp.indexer.Indexer;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.memory.conf.WorkspaceConfiguration;
import org.nd4j.linalg.api.memory.enums.AllocationPolicy;
import org.nd4j.linalg.api.memory.enums.LearningPolicy;
import org.nd4j.linalg.api.memory.enums.MirroringPolicy;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import static org.junit.jupiter.api.Assertions.*;

/**
 * {@link DataBuffer#reallocate(long)} must keep the elements it retains, from whichever side (host or device)
 * holds the current copy, and must zero every element it adds. Neither comes for free: libnd4j's expand keeps
 * the old allocation whenever the new length fits in it, and a workspace hands out memory an earlier cycle
 * left dirty. Also covers the array buffers these paths start from: typed workspace buffers and a double
 * buffer built from floats.
 */
@NativeTag
public class DataBufferReallocateTest extends BaseNd4jTestWithBackends {

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void shrinkingThenGrowingZeroesTheRegrownTail(Nd4jBackend backend) {
        DataBuffer buffer = Nd4j.createBuffer(new float[] {1, 2, 3, 4, 5, 6, 7, 8});
        buffer.reallocate(4);
        assertEquals(4, buffer.length());
        assertHostView(buffer, 4);
        assertArrayEquals(new float[] {1, 2, 3, 4}, buffer.asFloat(), 0f);

        // The shrink kept the 8-element allocation, so 5..8 are still in it when the buffer grows back
        buffer.reallocate(8);
        assertHostView(buffer, 8);
        assertArrayEquals(new float[] {1, 2, 3, 4, 0, 0, 0, 0}, buffer.asFloat(), 0f);
        assertEquals(10.0, Nd4j.create(buffer, 8L).sumNumber().doubleValue(), 0.0);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void growingKeepsComputedValuesAndZeroesTheTail(Nd4jBackend backend) {
        // On CUDA the add leaves the device copy current and the host copy stale
        INDArray array = Nd4j.createFromArray(1f, 2f, 3f, 4f).addi(10);
        DataBuffer buffer = array.data();
        buffer.reallocate(8);
        assertHostView(buffer, 8);
        assertArrayEquals(new float[] {11, 12, 13, 14, 0, 0, 0, 0}, buffer.asFloat(), 0f);

        INDArray grown = Nd4j.create(buffer, 8L).addi(1);
        assertArrayEquals(new float[] {12, 13, 14, 15, 1, 1, 1, 1}, grown.toFloatVector(), 0f);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void attachedGrowZeroesTheTailOverReusedWorkspaceMemory(Nd4jBackend backend) {
        WorkspaceConfiguration config = workspaceConfig(MirroringPolicy.FULL);
        // Leave non-zero values on both sides of the workspace for the next cycle to hand out again
        try (MemoryWorkspace ws = Nd4j.getWorkspaceManager().getAndActivateWorkspace(config, "REALLOCATE_DIRTY_WS")) {
            INDArray dirty = Nd4j.create(DataType.FLOAT, 1L << 16).assign(7);
            assertEquals(7f, dirty.getFloat(0), 0f);
            dirty.assign(9);
            Nd4j.getExecutioner().commit();
        }

        try (MemoryWorkspace ws = Nd4j.getWorkspaceManager().getAndActivateWorkspace(config, "REALLOCATE_DIRTY_WS")) {
            DataBuffer hostCurrent = Nd4j.createBuffer(new float[] {1, 2, 3, 4});
            assertTrue(hostCurrent.isAttached());
            hostCurrent.reallocate(1024);
            assertGrown(hostCurrent, new float[] {1, 2, 3, 4}, 1024);
            assertEquals(10.0, Nd4j.create(hostCurrent, 1024L).sumNumber().doubleValue(), 0.0);

            DataBuffer deviceCurrent = Nd4j.createBuffer(new float[] {1, 2, 3, 4});
            Nd4j.create(deviceCurrent, 4L).addi(10);
            deviceCurrent.reallocate(1024);
            assertGrown(deviceCurrent, new float[] {11, 12, 13, 14}, 1024);
            assertEquals(50.0, Nd4j.create(deviceCurrent, 1024L).sumNumber().doubleValue(), 0.0);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void hostOnlyWorkspaceGrowKeepsComputedValues(Nd4jBackend backend) {
        // A HOST_ONLY workspace hands out no device memory, so on CUDA the add runs on a special the native
        // allocator created outside the workspace
        try (MemoryWorkspace ws = Nd4j.getWorkspaceManager()
                .getAndActivateWorkspace(workspaceConfig(MirroringPolicy.HOST_ONLY), "REALLOCATE_HOST_ONLY_WS")) {
            DataBuffer buffer = Nd4j.createBuffer(new float[] {1, 2, 3, 4});
            assertTrue(buffer.isAttached());
            Nd4j.create(buffer, 4L).addi(10);
            buffer.reallocate(8);
            assertHostView(buffer, 8);
            assertArrayEquals(new float[] {11, 12, 13, 14, 0, 0, 0, 0}, buffer.asFloat(), 0f);

            INDArray grown = Nd4j.create(buffer, 8L).addi(1);
            assertArrayEquals(new float[] {12, 13, 14, 15, 1, 1, 1, 1}, grown.toFloatVector(), 0f);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void unsignedValuesSurviveReallocation(Nd4jBackend backend) {
        DataBuffer ubyte = Nd4j.createBuffer(DataType.UBYTE, 4L, true);
        ubyte.put(0, 200);
        assertKeptAfterGrow(ubyte, 200.0);

        DataBuffer uint16 = Nd4j.createBuffer(DataType.UINT16, 4L, true);
        uint16.put(0, 65000);
        assertKeptAfterGrow(uint16, 65000.0);

        DataBuffer uint32 = Nd4j.createBuffer(DataType.UINT32, 4L, true);
        uint32.put(0, 4000000000L);
        assertKeptAfterGrow(uint32, 4.0e9);

        DataBuffer uint64 = Nd4j.createBuffer(DataType.UINT64, 4L, true);
        uint64.put(0, -1L);
        // 2^64 - 1 has no exact double; it rounds to 2^64
        assertKeptAfterGrow(uint64, Math.pow(2, 64));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void movingGrowRefreshesTheHostAddress(Nd4jBackend backend) {
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        DataBuffer buffer = Nd4j.createBuffer(new float[] {1, 2, 3, 4});
        long before = ops.dbPrimaryBuffer(buffer.opaqueBuffer()).address();
        // Read the address once so a backend that caches it has something to go stale
        assertEquals(before, buffer.addressPointer().address());

        buffer.reallocate(1L << 16);
        long after = ops.dbPrimaryBuffer(buffer.opaqueBuffer()).address();
        assertNotEquals(before, after, "growing 4 -> 65536 elements must move the host allocation");
        assertEquals(after, buffer.addressPointer().address());
        assertGrown(buffer, new float[] {1, 2, 3, 4}, 1 << 16);
        assertEquals(10.0, Nd4j.create(buffer, 1L << 16).sumNumber().doubleValue(), 0.0);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void workspaceArrayBuffersKeepTypeAndValues(Nd4jBackend backend) {
        try (MemoryWorkspace ws = Nd4j.getWorkspaceManager()
                .getAndActivateWorkspace(workspaceConfig(MirroringPolicy.FULL), "REALLOCATE_ARRAY_WS")) {
            DataBuffer floats = Nd4j.createBuffer(new float[] {1.5f, -2f, 3f});
            assertTrue(floats.isAttached());
            assertEquals(DataType.FLOAT, floats.dataType());
            assertArrayEquals(new float[] {1.5f, -2f, 3f}, floats.asFloat(), 0f);

            DataBuffer doubles = Nd4j.createBuffer(new double[] {1.25, -2.5});
            assertTrue(doubles.isAttached());
            assertEquals(DataType.DOUBLE, doubles.dataType());
            assertArrayEquals(new double[] {1.25, -2.5}, doubles.asDouble(), 0.0);

            DataBuffer ints = Nd4j.createBuffer(new int[] {7, -8, Integer.MAX_VALUE});
            assertTrue(ints.isAttached());
            assertEquals(DataType.INT, ints.dataType());
            assertArrayEquals(new int[] {7, -8, Integer.MAX_VALUE}, ints.asInt());

            DataBuffer longs = Nd4j.createBuffer(new long[] {Long.MIN_VALUE, 9L});
            assertTrue(longs.isAttached());
            assertEquals(DataType.LONG, longs.dataType());
            assertArrayEquals(new long[] {Long.MIN_VALUE, 9L}, longs.asLong());

            assertEquals(0, Nd4j.createBuffer(new float[0]).length());
            assertEquals(0, Nd4j.createBuffer(new double[0]).length());
            assertEquals(0, Nd4j.createBuffer(new int[0]).length());
            assertEquals(0, Nd4j.createBuffer(new long[0]).length());
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void doubleBufferFromFloatsWidensTheValues(Nd4jBackend backend) {
        DataBuffer buffer = Nd4j.getDataBufferFactory().createDouble(new float[] {1.5f, -2.25f}, true);
        assertEquals(DataType.DOUBLE, buffer.dataType());
        assertArrayEquals(new double[] {1.5, -2.25}, buffer.asDouble(), 0.0);
        assertEquals(-0.75, Nd4j.create(buffer, 2L).sumNumber().doubleValue(), 0.0);
    }

    private static WorkspaceConfiguration workspaceConfig(MirroringPolicy mirroring) {
        return WorkspaceConfiguration.builder().initialSize(10 * 1024L * 1024L)
                .policyAllocation(AllocationPolicy.STRICT).policyLearning(LearningPolicy.NONE)
                .policyMirroring(mirroring).build();
    }

    private static void assertGrown(DataBuffer buffer, float[] kept, int length) {
        assertEquals(length, buffer.length());
        assertHostView(buffer, length);
        float[] values = buffer.asFloat();
        for (int i = 0; i < kept.length; i++)
            assertEquals(kept[i], values[i], 0f, "kept element " + i);
        for (int i = kept.length; i < length; i++)
            assertEquals(0f, values[i], 0f, "added element " + i);
    }

    private static void assertKeptAfterGrow(DataBuffer buffer, double first) {
        assertEquals(first, buffer.getDouble(0), 0.0, buffer.dataType() + " before reallocate");
        buffer.reallocate(8);
        assertEquals(8, buffer.length());
        assertHostView(buffer, 8);
        assertEquals(first, buffer.getDouble(0), 0.0, buffer.dataType() + " after reallocate");
        for (int i = 1; i < 8; i++)
            assertEquals(0.0, buffer.getDouble(i), 0.0, buffer.dataType() + " element " + i);
    }

    /**
     * {@link DataBuffer#indexer()} hands out the host view reallocate left behind; unlike the getters it never
     * rebuilds it, and the getters only notice a moved address, so the view must already cover the current
     * primary at the new length.
     */
    private static void assertHostView(DataBuffer buffer, long length) {
        Indexer view = buffer.indexer();
        assertNotNull(view, "host view");
        assertEquals(length, view.size(0), "host view length");
        long primary = NativeOpsHolder.getInstance().getDeviceNativeOps().dbPrimaryBuffer(buffer.opaqueBuffer()).address();
        assertEquals(primary, view.pointer().address(), "host view address");
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
