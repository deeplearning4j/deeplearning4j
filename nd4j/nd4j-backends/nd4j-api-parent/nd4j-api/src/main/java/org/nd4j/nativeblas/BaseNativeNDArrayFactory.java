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

package org.nd4j.nativeblas;

import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.*;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.performance.PerformanceTracker;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.api.shape.options.ArrayOptionsHelper;
import org.nd4j.linalg.factory.BaseNDArrayFactory;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.api.memory.MemcpyDirection;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.Buffer;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.Charset;
import java.util.Enumeration;
import java.util.HashMap;
import java.util.Map;
import java.util.zip.ZipEntry;
import java.util.zip.ZipException;
import java.util.zip.ZipFile;

@Slf4j
public abstract class BaseNativeNDArrayFactory extends BaseNDArrayFactory {

    /** The npy magic string, version and little-endian header length that precede the header. */
    private static final int NPY_PREAMBLE_BYTES = 10;

    /** The bytes {@link #writeNpy(INDArray, OutputStream)} stages through the heap per write. */
    private static final int NPY_WRITE_CHUNK_BYTES = 1 << 20;

    protected NativeOps nativeOps =Nd4j.getNativeOps();

    public BaseNativeNDArrayFactory(DataType dtype, Character order) {
        super(dtype, order);
    }

    public BaseNativeNDArrayFactory(DataType dtype, char order) {
        super(dtype, order);
    }

    public BaseNativeNDArrayFactory() {}


    /**
     * The array whose buffer holds the npy body of {@code array}. The npy writers declare
     * {@code fortran_order: False} and copy {@code length * width} bytes from the start of the data
     * buffer, so the body must be dense c-order from offset 0: a view, f-order or broadcast array is
     * copied. When the result is not {@code array} the caller closes it.
     *
     * @throws IllegalArgumentException for a data type the npy format cannot describe; NumPy has no
     *                                  bfloat16 or float8 dtype
     */
    public static INDArray npySource(INDArray array) {
        switch (array.dataType()) {
            case DOUBLE:
            case FLOAT:
            case HALF:
            case LONG:
            case INT:
            case SHORT:
            case BYTE:
            case UBYTE:
            case BOOL:
            case UINT16:
            case UINT32:
            case UINT64:
                break;
            default:
                throw new IllegalArgumentException("The npy format has no descriptor for data type " + array.dataType());
        }

        if (array.isEmpty() || (array.offset() == 0 && isDenseCOrder(array.shape(), array.stride())))
            return array;
        return array.dup('c');
    }

    private static boolean isDenseCOrder(long[] shape, long[] stride) {
        long expected = 1;
        for (int i = shape.length - 1; i >= 0; i--) {
            // A size-1 dimension's stride never reaches a second element.
            if (shape[i] != 1 && stride[i] != expected)
                return false;
            expected *= shape[i];
        }
        return true;
    }

    /**
     * The npy header for {@code source}, a result of {@link #npySource(INDArray)}.
     */
    public static byte[] npyHeader(INDArray source) {
        NativeOps ops = Nd4j.getNativeOps();
        long[] headerSize = new long[1];
        Pointer header = ops.numpyHeaderForNd4j(null, source.shapeInfoDataBuffer().pointer(),
                source.dataType().width(), headerSize);
        if (header == null || header.isNull())
            throw new IllegalStateException("Unable to create the npy header for data type " + source.dataType());
        try {
            // The size counts the NUL numpyHeaderForNd4j appends after the header's closing '\n'.
            byte[] ret = new byte[(int) (headerSize[0] - 1)];
            new BytePointer(header).get(ret);
            return ret;
        } finally {
            ops.releaseNumpy(header);
        }
    }

    /**
     * The host address of the npy body of {@code source}, a result of {@link #npySource(INDArray)}, or
     * null for an empty array.
     */
    public static BytePointer npyBody(INDArray source) {
        if (source.isEmpty())
            return null;
        // CUDA and Vulkan read the host copy, so it must be current
        Nd4j.getAffinityManager().ensureLocation(source, AffinityManager.Location.HOST);
        Pointer body = source.data().addressPointer();
        if (body == null || body.isNull())
            throw new IllegalStateException("The array has no host buffer to read the npy body from");
        // The copies take the position as a byte offset: the body starts at the address.
        return new BytePointer(body).position(0);
    }

    /**
     * Writes {@code source}, a result of {@link #npySource(INDArray)}, to {@code out} in the npy format:
     * the header, then the body staged through the heap in bounded chunks.
     *
     * @return the number of bytes written
     */
    public static long writeNpy(INDArray source, OutputStream out) throws IOException {
        byte[] header = npyHeader(source);
        out.write(header);
        long bodyBytes = source.length() * source.dataType().width();
        if (bodyBytes > 0) {
            BytePointer body = npyBody(source);
            byte[] chunk = new byte[(int) Math.min(bodyBytes, NPY_WRITE_CHUNK_BYTES)];
            for (long done = 0; done < bodyBytes; ) {
                int count = (int) Math.min(chunk.length, bodyBytes - done);
                body.position(done).get(chunk, 0, count);
                out.write(chunk, 0, count);
                done += count;
            }
        }
        return header.length + bodyBytes;
    }

    @Override
    public DataBuffer convertToNumpyBuffer(INDArray array) {
        INDArray source = npySource(array);
        try {
            byte[] header = npyHeader(source);
            long bodyBytes = source.length() * source.dataType().width();
            // Owned and detached: it was a wrapper around the native npy buffer, which nothing freed.
            DataBuffer ret = Nd4j.createBuffer(DataType.INT8, header.length + bodyBytes, false, null);
            BytePointer target = new BytePointer(ret.pointer());
            target.put(header);
            if (bodyBytes > 0)
                Pointer.memcpy(target.position(header.length), npyBody(source), bodyBytes);
            Nd4j.getAffinityManager().tagLocation(ret, AffinityManager.Location.HOST);
            return ret;
        } finally {
            if (source != array)
                source.close();
        }
    }

    /**
     * {@inheritDoc}
     * <p>
     * The caller owns the returned buffer and frees it with {@link NativeOps#releaseNumpy(Pointer)}.
     */
    @Override
    public Pointer convertToNumpy(INDArray array) {
        INDArray source = npySource(array);
        try {
            int width = source.dataType().width();
            long total = npyHeader(source).length + source.length() * width;
            Pointer ret = nativeOps.numpyFromNd4j(npyBody(source), source.shapeInfoDataBuffer().pointer(), width);
            if (ret == null || ret.isNull())
                throw new IllegalStateException("Unable to create the npy buffer for data type " + source.dataType());
            ret.capacity(total);
            ret.limit(total);
            return ret;
        } finally {
            if (source != array)
                source.close();
        }
    }

    /**
     * Create from an in memory numpy pointer.
     * Note that this is heavily used
     * in our python library jumpy.
     * <p>
     * The array owns a copy of the npy body; the caller keeps ownership of {@code pointer}. A pointer
     * that knows its size, such as one wrapping a Java buffer, is checked to hold the header and the body.
     *
     * @param pointer the pointer to the
     *                numpy array
     * @return an ndarray created from the in memory
     * numpy pointer
     */
    @Override
    public INDArray createFromNpyPointer(Pointer pointer) {
        // A pointer from native code does not know its size and reports a capacity of 0.
        return createFromNpy(pointer, pointer.capacity() > 0 ? pointer.capacity() - pointer.position() : -1);
    }

    /**
     * @param size the bytes the npy buffer at {@code pointer} holds, or -1 when unknown
     */
    private INDArray createFromNpy(Pointer pointer, long size) {
        if (size >= 0) {
            if (size < NPY_PREAMBLE_BYTES)
                throw new IllegalArgumentException("The npy buffer holds " + size + " bytes, fewer than the "
                        + NPY_PREAMBLE_BYTES + " byte preamble");
            BytePointer bytes = new BytePointer(pointer);
            long headerEnd = NPY_PREAMBLE_BYTES + ((bytes.get(8) & 0xff) | ((bytes.get(9) & 0xff) << 8));
            if (headerEnd > size)
                throw new IllegalArgumentException("The npy header ends at byte " + headerEnd + ", but the buffer holds "
                        + size + " bytes");
        }

        nativeOps.clearLastError();
        Pointer body;
        try {
            body = nativeOps.dataPointForNumpy(pointer);
        } catch (RuntimeException e) {
            // The native parse also records its failure in the error context, which would fail the next op
            nativeOps.clearLastError();
            throw new IllegalStateException("Unable to read the npy header", e);
        }
        Pointer shapeBufferPointer = nativeOps.shapeBufferForNumpy(pointer);
        // shapeBufferForNumpy reports a header it cannot parse through the error context and returns null
        if (nativeOps.lastErrorCode() != 0 || shapeBufferPointer == null || shapeBufferPointer.isNull()) {
            String message = nativeOps.lastErrorMessage();
            nativeOps.clearLastError();
            throw new IllegalStateException("Unable to read the npy shape: " + message);
        }
        int length = nativeOps.lengthForShapeBufferPointer(shapeBufferPointer);
        shapeBufferPointer.capacity(8 * length);
        shapeBufferPointer.limit(8 * length);
        shapeBufferPointer.position(0);

        // shapeBufferForNumpy returns a cached constant shape buffer: read it, never free it
        long[] jvmShapeInfo = new long[length];
        new LongPointer(shapeBufferPointer).get(jvmShapeInfo);
        DataType dtype = ArrayOptionsHelper.dataType(jvmShapeInfo);
        if (dtype == DataType.UNKNOWN)
            throw new IllegalArgumentException("The npy header's descriptor has no matching data type");
        int elementSize = nativeOps.elementSizeForNpyArray(pointer);
        if (elementSize != dtype.width())
            throw new IllegalStateException("The npy header's element size " + elementSize + " does not match "
                    + dtype + " (" + dtype.width() + " bytes)");

        long[] shape = Shape.shape(jvmShapeInfo);
        char order = Shape.order(jvmShapeInfo);
        if (Shape.isEmpty(jvmShapeInfo))
            return Nd4j.create(dtype, shape, order);

        long elements = Shape.length(jvmShapeInfo);
        long bodyBytes = elements * elementSize;
        if (size >= 0) {
            long bodyStart = body.address() - (pointer.address() + pointer.position());
            if (bodyStart + bodyBytes > size)
                throw new IllegalArgumentException("The npy body needs " + bodyBytes + " bytes after its " + bodyStart
                        + " byte header, but the buffer holds " + size + " bytes");
        }

        // An owned copy: the per-type JavaCPP pointers it replaced were wrapped in buffers no deallocator freed.
        DataBuffer data = Nd4j.createBuffer(dtype, elements, false, null);
        long perfX = PerformanceTracker.getInstance().helperStartTransaction();
        Pointer.memcpy(data.pointer(), body, bodyBytes);
        PerformanceTracker.getInstance().helperRegisterTransaction(0, perfX, bodyBytes, MemcpyDirection.HOST_TO_HOST);
        // Written on the host: CUDA and Vulkan upload it on first device use
        Nd4j.getAffinityManager().tagLocation(data, AffinityManager.Location.HOST);

        return Nd4j.create(data, shape, Shape.stridesOf(jvmShapeInfo), 0, order);
    }

    /**
     * {@inheritDoc}
     * <p>
     * An npy buffer starts with its header, so this reads it as {@link #createFromNpyPointer(Pointer)} does.
     */
    @Override
    public INDArray createFromNpyHeaderPointer(Pointer pointer) {
        return createFromNpyPointer(pointer);
    }


    /**
     * Create from a given numpy file.
     *
     * @param file the file to create the ndarray from
     * @return the created ndarray
     */
    @Override
    public INDArray createFromNpyFile(File file) {
        if (!file.isFile() || !file.canRead())
            throw new IllegalArgumentException("The npy file " + file.getPath() + " does not exist or is not readable");
        byte[] pathBytes = file.getAbsolutePath().getBytes(Charset.forName("UTF-8"));
        // Allocate buffer with extra byte for null terminator - required for C++ std::string
        ByteBuffer directBuffer = ByteBuffer.allocateDirect(pathBytes.length + 1).order(ByteOrder.nativeOrder());
        directBuffer.put(pathBytes);
        directBuffer.put((byte) 0);  // null terminator
        ((Buffer) directBuffer).rewind();
        ((Buffer) directBuffer).position(0);
        long size = file.length();
        Pointer pointer;
        try {
            pointer = nativeOps.numpyFromFile(new BytePointer(directBuffer));
        } catch (RuntimeException e) {
            // The native read also records its failure in the error context, which would fail the next op
            nativeOps.clearLastError();
            throw new IllegalStateException("Unable to read the npy file " + file.getPath(), e);
        }
        try {
            // The buffer holds the whole file, so a truncated file fails the size checks.
            return createFromNpy(pointer, size);
        } finally {
            nativeOps.releaseNumpy(pointer);
        }
    }

    /**
     * {@inheritDoc}
     * <p>
     * Each entry is read as an npy buffer, so an npz holds every data type, order and rank an npy
     * file does. {@link ZipFile} reads stored and deflated entries ({@code numpy.savez} and
     * {@code numpy.savez_compressed}) and ZIP64 archives.
     */
    @Override
    public Map<String, INDArray> createFromNpzFile(File file) throws Exception {
        Map<String, INDArray> map = new HashMap<>();
        boolean complete = false;
        try (ZipFile zip = new ZipFile(file)) {
            Enumeration<? extends ZipEntry> entries = zip.entries();
            while (entries.hasMoreElements()) {
                ZipEntry entry = entries.nextElement();
                if (entry.isDirectory())
                    continue;
                String name = entry.getName();
                if (!name.endsWith(".npy"))
                    throw new IllegalStateException("Found malformed NPZ file: entry [" + name
                            + "] is not an npy file in " + file.getPath());
                try (InputStream in = zip.getInputStream(entry)) {
                    INDArray previous = map.put(name.substring(0, name.length() - ".npy".length()),
                            Nd4j.createNpyFromInputStream(in));
                    // A repeated name replaces the earlier entry, as numpy.load does
                    if (previous != null)
                        previous.close();
                }
            }
            complete = true;
        } catch (ZipException e) {
            throw new IllegalStateException("Found malformed NPZ file: File is not a npz file? " + file.getPath(), e);
        } finally {
            // A failed read frees the arrays it already loaded rather than leaving them to the garbage collector
            if (!complete) {
                for (INDArray loaded : map.values())
                    loaded.close();
            }
        }
        return map;
    }

    public abstract INDArray createFromDescriptor(DataBuffer shapeInformation);
}
