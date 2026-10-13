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

import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * CUDA buffer uploads stage host data in a JavaCPP pointer. Serving JVMs run with
 * org.bytedeco.javacpp.nopointergc=true, where a staging pointer nobody closes is never freed, so
 * every weight upload leaked its own size in native memory. The ByteBuffer constructor also staged
 * an empty pointer for BFLOAT16 and the unsigned types and uploaded uninitialized memory, and staged
 * a heap ByteBuffer through a typed view, which JavaCPP turns into a null pointer.
 */
@Tag("cuda-only")
@Isolated("Measures the process-wide JavaCPP Pointer.totalBytes() counter")
public class CudaDataBufferStagingPointerTest {
    private static final int ELEMENTS = 1 << 20;

    @Test
    void arrayUploadsFreeTheirStagingPointer() {
        assumeCuda();
        float[] floats = new float[ELEMENTS];
        double[] doubles = new double[ELEMENTS];
        int[] ints = new int[ELEMENTS];
        long[] longs = new long[ELEMENTS];
        for (int i = 0; i < ELEMENTS; i++) {
            // Small integers are exact in HALF and BFLOAT16 too.
            floats[i] = (i % 251) - 125;
            doubles[i] = i * 0.5 - 3.25;
            ints[i] = i * 3 - 7;
            longs[i] = (1L << 40) + i;
        }

        assertUploadFreesStaging("createBuffer(float[])", ELEMENTS * 4L, () -> Nd4j.createBuffer(floats),
                (buffer, i) -> assertEquals(floats[i], buffer.getFloat(i)));
        assertUploadFreesStaging("createBuffer(double[])", ELEMENTS * 8L, () -> Nd4j.createBuffer(doubles),
                (buffer, i) -> assertEquals(doubles[i], buffer.getDouble(i)));
        assertUploadFreesStaging("createBuffer(int[])", ELEMENTS * 4L, () -> Nd4j.createBuffer(ints),
                (buffer, i) -> assertEquals(ints[i], buffer.getInt(i)));
        assertUploadFreesStaging("createBuffer(long[])", ELEMENTS * 8L, () -> Nd4j.createBuffer(longs),
                (buffer, i) -> assertEquals(longs[i], buffer.getLong(i)));
        assertUploadFreesStaging("HALF setData(float[])", ELEMENTS * 2L,
                () -> Nd4j.createTypedBuffer(floats, DataType.HALF),
                (buffer, i) -> assertEquals(floats[i], buffer.getFloat(i)));
        assertUploadFreesStaging("BFLOAT16 setData(float[])", ELEMENTS * 2L,
                () -> Nd4j.createTypedBuffer(floats, DataType.BFLOAT16),
                (buffer, i) -> assertEquals(floats[i], buffer.getFloat(i)));
        assertUploadFreesStaging("DOUBLE setData(float[])", ELEMENTS * 8L,
                () -> Nd4j.createTypedBuffer(floats, DataType.DOUBLE),
                (buffer, i) -> assertEquals(floats[i], buffer.getDouble(i)));
    }

    @Test
    void byteBufferUploadsCarryBfloat16AndUnsignedValues() {
        assumeCuda();
        for (boolean cpuOnly : new boolean[] {false, true}) {
            for (DataType type : new DataType[] {DataType.BFLOAT16, DataType.UINT16, DataType.UINT32, DataType.UINT64}) {
                ByteBuffer bytes = ByteBuffer.allocateDirect(ELEMENTS * type.width()).order(ByteOrder.nativeOrder());
                for (int i = 0; i < ELEMENTS; i++) putValue(bytes, type, i);
                String label = type + (cpuOnly ? " createBufferCpuOnly(ByteBuffer)" : " createBuffer(ByteBuffer)");
                try (DataBuffer buffer = cpuOnly ? Nd4j.createBufferCpuOnly(bytes, type, ELEMENTS)
                                                 : Nd4j.createBuffer(bytes, type, ELEMENTS)) {
                    for (int i = 0; i < ELEMENTS; i += 4093) assertValue(label, buffer, type, i);
                    assertValue(label, buffer, type, ELEMENTS - 1);
                }
            }
        }
    }

    @Test
    void heapByteBufferUploadsCopyFromThePosition() {
        assumeCuda();
        for (boolean cpuOnly : new boolean[] {false, true}) {
            for (DataType type : new DataType[] {DataType.FLOAT, DataType.BFLOAT16, DataType.UINT32, DataType.BYTE}) {
                // The values start 8 bytes into the backing array, after bytes that are no element.
                ByteBuffer bytes = ByteBuffer.allocate(8 + ELEMENTS * type.width()).order(ByteOrder.nativeOrder());
                for (int i = 0; i < 8; i++) bytes.put(i, (byte) 0x5A);
                ByteBuffer values = bytes.duplicate();
                values.position(8);
                values = values.slice().order(ByteOrder.nativeOrder());
                for (int i = 0; i < ELEMENTS; i++) putValue(values, type, i);
                bytes.position(8);
                String label = "heap " + type + (cpuOnly ? " createBufferCpuOnly(ByteBuffer)" : " createBuffer(ByteBuffer)");
                assertUploadFreesStaging(label, (long) ELEMENTS * type.width(),
                        () -> cpuOnly ? Nd4j.createBufferCpuOnly(bytes, type, ELEMENTS)
                                      : Nd4j.createBuffer(bytes, type, ELEMENTS),
                        (buffer, i) -> assertValue(label, buffer, type, i));
            }
        }
    }

    private interface ValueCheck {
        void check(DataBuffer buffer, int index);
    }

    private static void assertUploadFreesStaging(String label, long stagingBytes, Supplier<DataBuffer> upload,
                                                 ValueCheck check) {
        long before = Pointer.totalBytes();
        try (DataBuffer buffer = upload.get()) {
            long retained = Pointer.totalBytes() - before;
            // Only the staging pointer is JavaCPP-allocated; the buffer's own host and device
            // memory come from libnd4j and are not counted.
            assertTrue(retained < stagingBytes / 2,
                    label + " kept " + retained + " bytes of its " + stagingBytes + "-byte staging pointer");
            for (int i = 0; i < ELEMENTS; i += 4093) check.check(buffer, i);
            check.check(buffer, ELEMENTS - 1);
        }
    }

    private static void putValue(ByteBuffer bytes, DataType type, int i) {
        switch (type) {
            case FLOAT:
                bytes.putFloat(i * 4, (i % 251) - 125);
                break;
            case BYTE:
                bytes.put(i, (byte) ((i % 251) - 125));
                break;
            case BFLOAT16:
                // The upper half of the float bits; small integers are exact.
                bytes.putShort(i * 2, (short) (Float.floatToIntBits((i % 251) - 125) >>> 16));
                break;
            case UINT16:
                bytes.putShort(i * 2, (short) (i % 30011 + 1));
                break;
            case UINT32:
                bytes.putInt(i * 4, i * 7 + 1);
                break;
            case UINT64:
                bytes.putLong(i * 8, (1L << 40) + i);
                break;
            default:
                throw new IllegalArgumentException(type.toString());
        }
    }

    private static void assertValue(String label, DataBuffer buffer, DataType type, int i) {
        switch (type) {
            case FLOAT:
                assertEquals((i % 251) - 125, buffer.getFloat(i), label + " element " + i);
                break;
            case BYTE:
                assertEquals((i % 251) - 125, buffer.getInt(i), label + " element " + i);
                break;
            case BFLOAT16:
                assertEquals((i % 251) - 125, buffer.getFloat(i), label + " element " + i);
                break;
            case UINT16:
                assertEquals(i % 30011 + 1, buffer.getLong(i), label + " element " + i);
                break;
            case UINT32:
                assertEquals(i * 7L + 1, buffer.getLong(i), label + " element " + i);
                break;
            case UINT64:
                assertEquals((1L << 40) + i, buffer.getLong(i), label + " element " + i);
                break;
            default:
                throw new IllegalArgumentException(type.toString());
        }
    }

    private static void assumeCuda() {
        assumeTrue("CUDA".equalsIgnoreCase(Nd4j.getExecutioner()
                .getEnvironmentInformation().getProperty("backend")), "CUDA-only staging pointer test");
    }
}
