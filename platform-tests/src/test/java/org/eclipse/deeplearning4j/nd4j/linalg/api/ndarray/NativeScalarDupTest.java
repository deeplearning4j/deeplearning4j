package org.eclipse.deeplearning4j.nd4j.linalg.api.ndarray;

import java.util.stream.Stream;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.OpaqueNDArray;

import static org.junit.jupiter.api.Assertions.*;

/** Calls the C++ dup implementation (NativeOps.dupNDArray), not the independent Java INDArray.dup path. */
public class NativeScalarDupTest extends BaseNd4jTestWithBackends {
    static Stream<Arguments> scalars() {
        return Stream.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
                        DataType.INT32, DataType.INT64)
                .flatMap(dtype -> Stream.of('a', 'c', 'f')
                        .flatMap(order -> Stream.of(false, true)
                                .map(view -> Arguments.of(dtype, order, view))));
    }

    @ParameterizedTest
    @MethodSource("scalars")
    void scalarDupPreservesRankValueAndIndependentStorage(DataType dtype, char order, boolean view) {
        INDArray parent = view ? Nd4j.createFromArray(-7, 3, 9).castTo(dtype) : Nd4j.scalar(dtype, 3);
        INDArray source = view ? parent.get(NDArrayIndex.point(1)) : parent;
        assertEquals(0, source.rank());
        if (view) {
            assertTrue(source.isView());
            assertEquals(1, source.offset());
        }
        checkDup(source, order);
        assertEquals(3, source.getDouble(0), 0);
        if (view) {
            assertEquals(-7, parent.getDouble(0), 0);
            assertEquals(9, parent.getDouble(2), 0);
        }
    }

    @Test
    void nonScalarDupPreservesShapeAndRequestedOrder() {
        for (char inputOrder : new char[]{'c', 'f'}) {
            INDArray source = Nd4j.create(DataType.FLOAT, new long[]{2, 3}, inputOrder);
            for (int i = 0; i < 2; i++) {
                for (int j = 0; j < 3; j++) source.putScalar(new long[]{i, j}, 1 + 3 * i + j);
            }
            for (char order : new char[]{'a', 'c', 'f'}) checkDup(source, order);
        }
        checkDup(Nd4j.ones(DataType.FLOAT, 1, 1), 'c');
    }

    @Test
    void nonScalarViewAndDeviceCurrentDupPreservesOffsetsAndOrder() {
        // Non-scalar views use allocation identity plus the element offset
        // exactly once. Also exercise device-current sources and order changes.
        INDArray parent = Nd4j.createFromArray(-7f, 1f, 2f, 3f, 4f, 5f, 6f, -9f);
        INDArray contiguous = parent.get(NDArrayIndex.interval(1, 7)).reshape(2, 3);
        INDArray stepped = parent.get(NDArrayIndex.interval(1, 2, 7));
        for (char order : new char[]{'c', 'f'}) {
            checkDup(contiguous, order);
            checkDup(stepped, order);
            // The multiplication creates an authoritative device result on
            // device backends; no host read precedes the native dup call.
            checkDup(contiguous.mul(2), order);
        }
        assertEquals(-7, parent.getDouble(0), 0);
        assertEquals(-9, parent.getDouble(7), 0);
    }

    @Test
    void emptyDupRemainsEmpty() {
        checkDup(Nd4j.empty(DataType.FLOAT), 'a');
        checkDup(Nd4j.create(DataType.DOUBLE, 2, 0, 3), 'f');
    }

    private static void assertNoNativeError(NativeOps ops, String call) {
        assertEquals(0, ops.lastErrorCode(), () -> call + " failed: " + ops.lastErrorMessage());
    }

    /** The native array's shape info (rank, shape, strides, extras, ews, order), copied out of native memory. */
    private static long[] shapeInfo(NativeOps ops, OpaqueNDArray array) {
        LongPointer info = ops.getOpaqueNDArrayShapeInfo(array);
        assertNotNull(info);
        assertFalse(info.isNull(), "native array has no shape info");
        int length = Math.toIntExact(ops.getShapeInfoLength(array));
        assertTrue(length > 0, "native array has an empty shape info");
        long[] result = new long[length];
        info.capacity(length);
        info.get(result);
        return result;
    }

    /** sd::NDArray::isEmpty: the ARRAY_EMPTY flag, or a zero-length shape without it. */
    private static boolean isEmpty(long[] info) {
        return Shape.isEmpty(info) || Shape.length(info) == 0;
    }

    // Compare exact element bytes in logical C order, independently of native equalsTo/reduce3.
    private static byte[] logicalBytes(NativeOps ops, OpaqueNDArray array, INDArray shape) {
        ops.syncNDArrayToHost(array);
        assertNoNativeError(ops, "syncNDArrayToHost");
        long[] info = shapeInfo(ops, array);
        Pointer host = ops.getOpaqueNDArrayBuffer(array);
        assertNotNull(host);
        assertFalse(host.isNull(), "native array has no host buffer");
        BytePointer buffer = new BytePointer(host);
        int width = shape.dataType().width();
        byte[] result = new byte[Math.toIntExact(shape.length() * width)];
        for (long i = 0; i < shape.length(); i++) {
            long remaining = i;
            long offset = 0;
            for (int dimension = shape.rank() - 1; dimension >= 0; dimension--) {
                long coordinate = remaining % shape.size(dimension);
                remaining /= shape.size(dimension);
                offset += coordinate * Shape.stride(info, dimension);
            }
            for (int b = 0; b < width; b++) {
                result[Math.toIntExact(i * width + b)] = buffer.get(offset * width + b);
            }
        }
        return result;
    }

    private static void checkDup(INDArray source, char order) {
        try (OpaqueNDArray input = OpaqueNDArray.fromINDArrayUncached(source)) {
            NativeOps ops = input.backendOwner().nativeOps();
            long[] inputInfo = shapeInfo(ops, input);
            assertEquals(source.rank(), Shape.rank(inputInfo));
            assertEquals(source.isEmpty(), isEmpty(inputInfo));
            // Returned by value: a JavaCPP cell holding the owning sd::NDArray* (null on failure).
            OpaqueNDArray copy = ops.dupNDArray(input, order);
            assertNoNativeError(ops, "dupNDArray");
            assertNotNull(copy);
            assertFalse(copy.isNull());
            try {
                assertNotEquals(0L, OpaqueNDArray.rawNDArrayPointer(copy).address());
                long[] copyInfo = shapeInfo(ops, copy);
                assertEquals(Shape.dataType(inputInfo), Shape.dataType(copyInfo));
                assertEquals(source.isEmpty(), isEmpty(copyInfo));
                assertEquals(source.length(), ops.getOpaqueNDArrayLength(copy));
                if (source.isEmpty()) return; // Preserve the existing canonical-empty dup contract.
                assertEquals(source.rank(), Shape.rank(copyInfo));
                for (int dimension = 0; dimension < source.rank(); dimension++) {
                    assertEquals(source.size(dimension), Shape.size(copyInfo, dimension));
                }
                char expectedOrder = source.rank() == 0 ? 'c' : order == 'a' ? source.ordering() : order;
                assertEquals(expectedOrder, Shape.order(copyInfo));
                byte[] original = logicalBytes(ops, input, source);
                assertArrayEquals(original, logicalBytes(ops, copy, source));
                Pointer inputBuffer = ops.getOpaqueNDArrayBuffer(input);
                Pointer copyBuffer = ops.getOpaqueNDArrayBuffer(copy);
                assertNotEquals(inputBuffer.address(), copyBuffer.address());
                // Assign a different value through native code and verify the original remains intact.
                try (INDArray changed = Nd4j.valueArrayOf(source.shape(), 17, source.dataType());
                     OpaqueNDArray replacement = OpaqueNDArray.fromINDArrayUncached(changed)) {
                    ops.assignNDArray(copy, replacement);
                    assertNoNativeError(ops, "assignNDArray");
                    assertArrayEquals(logicalBytes(ops, replacement, changed),
                            logicalBytes(ops, copy, source));
                    assertArrayEquals(original, logicalBytes(ops, input, source));
                }
            } finally {
                // dupNDArray hands over an owning sd::NDArray*: freed with deleteNDArray (null is a no-op).
                ops.deleteNDArray(copy);
            }
        }
    }
}
