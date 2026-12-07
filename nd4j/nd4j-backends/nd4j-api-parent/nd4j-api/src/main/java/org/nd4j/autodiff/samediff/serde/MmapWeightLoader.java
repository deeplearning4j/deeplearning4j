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

package org.nd4j.autodiff.samediff.serde;

import lombok.NonNull;
import org.bytedeco.javacpp.BytePointer;
import org.nd4j.common.util.ArrayUtil;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.buffer.HybridDataBuffer;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.OpaqueDataBuffer;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Path;

/**
 * Zero-copy OS {@code mmap} weight loader for CPU-resident overflow weights ({@code llama.cpp}-style).
 *
 * <p>Maps a tensor slice directly from disk via {@link FileChannel#map} and wraps the mapped
 * address into a zero-VRAM, CPU-owned {@link INDArray} across CPU, CUDA, and Vulkan backends.
 * The underlying {@link MappedByteBuffer} is strongly retained by {@link OpaqueDataBuffer}'s
 * deallocator so closing the {@link FileChannel} immediately after mapping is safe and the OS
 * mapping stays valid until the {@link INDArray}/{@link DataBuffer} is closed or collected.</p>
 *
 * <p>Because the resulting {@link INDArray} reports {@code ownerDevice = DeviceDescriptor.cpu()},
 * {@code DynamicShapePlanCompiler} automatically classifies ops consuming it into CPU spillover
 * stages (which either execute directly on {@code libnd4jcpu} with zero copy or stream H2D via
 * {@code SpilloverExecutionCostModel}).</p>
 */
public final class MmapWeightLoader {

    private MmapWeightLoader() {
    }

    /**
     * Maps a raw little-endian / native-order tensor file as a zero-copy CPU-resident {@link INDArray}.
     *
     * @param file     path to the raw binary weight file
     * @param shape    tensor shape
     * @param dataType tensor element data type
     * @param order    memory ordering ('c' or 'f')
     * @param readOnly if true uses {@link FileChannel.MapMode#READ_ONLY}; otherwise copy-on-write
     *                 {@link FileChannel.MapMode#PRIVATE}
     * @return zero-copy mmap-backed CPU-resident {@link INDArray}
     */
    public static INDArray mapFile(@NonNull Path file, @NonNull long[] shape,
                                   @NonNull DataType dataType, char order, boolean readOnly) throws IOException {
        return mapFileSlice(file, 0L, shape, dataType, order,
                readOnly ? FileChannel.MapMode.READ_ONLY : FileChannel.MapMode.PRIVATE);
    }

    /**
     * Maps a byte slice of a file as a zero-copy CPU-resident {@link INDArray}.
     */
    public static INDArray mapFileSlice(@NonNull Path file, long fileOffsetBytes,
                                        @NonNull long[] shape, @NonNull DataType dataType,
                                        char order, @NonNull FileChannel.MapMode mapMode) throws IOException {
        String rafMode = mapMode == FileChannel.MapMode.READ_ONLY ? "r" : "rw";
        try (RandomAccessFile raf = new RandomAccessFile(file.toFile(), rafMode);
             FileChannel channel = raf.getChannel()) {
            return mapTensor(channel, fileOffsetBytes, shape, dataType, order, mapMode);
        }
    }

    /**
     * Maps a byte slice from an open {@link FileChannel} as a zero-copy, zero-VRAM, CPU-resident
     * {@link INDArray}. The channel may be closed immediately after this method returns.
     */
    public static INDArray mapTensor(@NonNull FileChannel channel, long fileOffsetBytes,
                                     @NonNull long[] shape, @NonNull DataType dataType,
                                     char order, @NonNull FileChannel.MapMode mapMode) throws IOException {
        if (fileOffsetBytes < 0) {
            throw new IllegalArgumentException("fileOffsetBytes must be >= 0, got " + fileOffsetBytes);
        }
        long numElements = ArrayUtil.prodLong(shape);
        long lengthBytes = Math.multiplyExact(numElements, (long) dataType.width());
        if (lengthBytes > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("Single mmap tensor slice exceeds 2 GiB ByteBuffer limit: "
                    + lengthBytes + " bytes");
        }
        long fileSize = channel.size();
        if (fileOffsetBytes > fileSize || lengthBytes > fileSize - fileOffsetBytes) {
            throw new IOException("Requested mmap range [" + fileOffsetBytes + ", "
                    + (fileOffsetBytes + lengthBytes) + ") exceeds channel size " + fileSize);
        }

        if (lengthBytes == 0) {
            try (MemoryWorkspace ignored = Nd4j.getMemoryManager().scopeOutOfWorkspaces();
                 OpaqueDataBuffer.CpuSpilloverScope spill = OpaqueDataBuffer.enterCpuSpilloverAllocationScope()) {
                return Nd4j.create(dataType, shape, Nd4j.getStrides(shape, order), order);
            }
        }

        MappedByteBuffer mapping = channel.map(mapMode, fileOffsetBytes, lengthBytes);
        mapping.order(ByteOrder.nativeOrder());
        return wrapMapping(mapping, shape, dataType, order);
    }

    /**
     * Wraps an existing {@link MappedByteBuffer} as a zero-copy, zero-VRAM, CPU-resident {@link INDArray}.
     */
    public static INDArray wrapMapping(@NonNull MappedByteBuffer mapping, @NonNull long[] shape,
                                       @NonNull DataType dataType, char order) {
        long numElements = ArrayUtil.prodLong(shape);
        long lengthBytes = Math.multiplyExact(numElements, (long) dataType.width());
        if (mapping.capacity() < lengthBytes) {
            throw new IllegalArgumentException("MappedByteBuffer capacity (" + mapping.capacity()
                    + ") < required bytes (" + lengthBytes + ")");
        }

        try (MemoryWorkspace ignored = Nd4j.getMemoryManager().scopeOutOfWorkspaces();
             OpaqueDataBuffer.MmapHostScope mmapScope = OpaqueDataBuffer.enterMmapHostScope(mapping)) {
            DataBuffer mappedBuffer = Nd4j.createBuffer(new BytePointer(mapping), numElements, dataType);
            try {
                if (mappedBuffer.isHybrid()) {
                    HybridDataBuffer hybrid = mappedBuffer.asHybrid();
                    hybrid.setOwnerDevice(DeviceDescriptor.cpu());
                }
                return Nd4j.create(mappedBuffer, shape, Nd4j.getStrides(shape, order), 0L, order);
            } catch (RuntimeException | Error failure) {
                mappedBuffer.close();
                throw failure;
            }
        }
    }
}
