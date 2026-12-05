package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.shape.CreateView;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.OpaqueNDArray;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Witness for the one native NDArray view-span contract (ShapeUtils::viewSpanRejection, checked by
 * every NDArray constructor and setShapeInfo over a DataBuffer): offset + low >= 0 and
 * (offset + high + 1) * sizeof(view dtype) <= the buffer's bytes, where [low, high] is the
 * strided reach in elements of the view's own dtype (axes of extent 1 and zero strides add
 * nothing; rank 0 reaches one element).
 *
 * <p>String dtypes store an offset header of length + 1 longs followed by the payload, read from
 * the allocation base by logical element index, so a string layout must sit at offset 0 with dense
 * strides and its header must fit the buffer.
 *
 * <p>Layouts go straight to the JNI createOpaqueNDArray entry ({@link OpaqueNDArray#create}),
 * which constructs the native array over the given buffer and offset, so nothing on the Java side
 * can pre-empt the native check.
 *
 * <p>The CUDA graph baked-address wrapper rebasing (writeBackReboundEntry and
 * refreshCapturedManagedAddress) needs a device-managed external input whose address drifts after
 * capture, which no Java entry point produces directly. Its witnesses are the DSP gate's
 * capture/replay tests that drive REBOUND traffic: DspAttentionCacheWritebackTest,
 * DspMatmulCaptureReplayAddressDriftTest#testFreshOperandsAfterCapture, DspPlanKvScatterTest and
 * DspMultiGpuShardingTest. None of them rebinds a nonzero-offset view, the only case where the
 * rebased wrapper differs from the previous one; at offset 0 it is byte-identical.
 */
@NativeTag
public class NDArrayViewSpanContractTest {

    private static final String REJECTED = "layout does not fit its buffer";

    private static DataBuffer layout(long[] shape, long[] stride, DataType dataType) {
        return Shape.createShapeInformation(shape, stride, 0, 'c', dataType, false);
    }

    private static OpaqueNDArray wrap(DataBuffer shapeInfo, DataBuffer data, long offset) {
        return OpaqueNDArray.create(shapeInfo.opaqueBuffer(),
                data == null ? null : data.opaqueBuffer(),
                data == null ? null : data.opaqueBuffer(),
                offset);
    }

    private static void assertFits(DataBuffer shapeInfo, DataBuffer data, long offset) {
        OpaqueNDArray view = wrap(shapeInfo, data, offset);
        assertNotNull(view);
        view.close();
    }

    private static void assertRejected(DataBuffer shapeInfo, DataBuffer data, long offset, String expected) {
        RuntimeException e = assertThrows(RuntimeException.class, () -> wrap(shapeInfo, data, offset));
        StringBuilder chain = new StringBuilder();
        for (Throwable t = e; t != null; t = t.getCause()) {
            chain.append(t.getMessage()).append(" | ");
        }
        String messages = chain.toString();
        assertTrue(messages.contains(REJECTED), messages);
        assertTrue(messages.contains(expected), messages);
    }

    private static INDArray rowMajor4x6() {
        float[] values = new float[24];
        for (int i = 0; i < values.length; i++) {
            values[i] = i + 1;
        }
        return Nd4j.createFromArray(values).reshape(4, 6);
    }

    @Test
    public void negativeStrideViewEndingAtTheLastElementFits() {
        INDArray backing = Nd4j.create(DataType.FLOAT, 4);
        // [4] with stride -1 at offset 3 reads elements 3, 2, 1, 0: reach [-3, 0].
        assertFits(layout(new long[]{4}, new long[]{-1}, DataType.FLOAT), backing.data(), 3);
    }

    @Test
    public void negativeStrideViewReachingBeforeTheBufferIsRejected() {
        INDArray backing = Nd4j.create(DataType.FLOAT, 4);
        assertRejected(layout(new long[]{4}, new long[]{-1}, DataType.FLOAT), backing.data(), 2,
                "element offset 2 + reach [-3, 0] starts before the buffer's first element");
    }

    @Test
    public void zeroStrideBroadcastViewFits() {
        INDArray backing = Nd4j.create(DataType.FLOAT, 4);
        // {3, 4} over one 4-element row: the stride-0 axis adds nothing to the reach [0, 3].
        assertFits(layout(new long[]{3, 4}, new long[]{0, 1}, DataType.FLOAT), backing.data(), 0);
    }

    @Test
    public void rankZeroViewAtTheLastElementFits() {
        INDArray backing = Nd4j.create(DataType.FLOAT, 8);
        assertFits(layout(new long[0], new long[0], DataType.FLOAT), backing.data(), 7);
    }

    @Test
    public void rankZeroViewPastTheLastElementIsRejected() {
        INDArray backing = Nd4j.create(DataType.FLOAT, 8);
        assertRejected(layout(new long[0], new long[0], DataType.FLOAT), backing.data(), 8,
                "ends at byte 36, past the 32 bytes the buffer holds");
    }

    @Test
    public void emptyArrayOverANullBufferFits() {
        INDArray empty = Nd4j.empty(DataType.FLOAT);
        assertFits(empty.shapeInfoDataBuffer(), null, 0);
    }

    @Test
    public void narrowerDtypeViewWithinTheBuffersBytesFits() {
        INDArray backing = Nd4j.create(DataType.FLOAT, 4);
        // 16 UINT8 elements over 4 FLOATs: 16 bytes of 16.
        assertFits(layout(new long[]{16}, new long[]{1}, DataType.UINT8), backing.data(), 0);
    }

    @Test
    public void narrowerDtypeViewPastTheBuffersBytesIsRejected() {
        INDArray backing = Nd4j.create(DataType.FLOAT, 4);
        assertRejected(layout(new long[]{17}, new long[]{1}, DataType.UINT8), backing.data(), 0,
                "ends at byte 17, past the 16 bytes the buffer holds");
    }

    @Test
    public void offsetViewRunningPastTheBufferIsRejected() {
        INDArray backing = Nd4j.create(DataType.FLOAT, 8);
        // A dense [2, 3] has 6 elements, fewer than the buffer's 8, but at offset 3 it ends at element 9.
        assertRejected(layout(new long[]{2, 3}, new long[]{3, 1}, DataType.FLOAT), backing.data(), 3,
                "element offset 3 + reach [0, 5] x 4 B ends at byte 36, past the 32 bytes the buffer holds");
    }

    @Test
    public void createViewPointInsideTheAxisReadsThatRow() {
        INDArray base = rowMajor4x6();
        INDArray point = Nd4j.createFromArray(new long[]{CreateView.POINT_TYPE, 1, 1, 3, 1});
        INDArray[] out = Nd4j.exec(new CreateView(base, new INDArray[]{point}));
        assertArrayEquals(base.getRow(3).toFloatVector(), out[0].toFloatVector(), 0.0f);
    }

    @Test
    public void createViewPointPastTheAxisIsRejected() {
        INDArray base = rowMajor4x6();
        // create_view clamps intervals but not points: point 10 on an axis of 4 starts the [6] row
        // view at element 60 of a 24-element buffer, and only the constructor's span check stops
        // the read.
        INDArray point = Nd4j.createFromArray(new long[]{CreateView.POINT_TYPE, 1, 1, 10, 1});
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new CreateView(base, new INDArray[]{point})));
    }

    @Test
    public void stringArrayAtItsAllocationBaseFits() {
        INDArray strings = Nd4j.create("a", "bc", "def");
        assertFits(strings.shapeInfoDataBuffer(), strings.data(), 0);
    }

    @Test
    public void stringViewAtANonzeroOffsetIsRejected() {
        INDArray strings = Nd4j.create("a", "bc", "def");
        assertRejected(strings.shapeInfoDataBuffer(), strings.data(), 1,
                "string storage is read from its allocation base, so a string layout has offset 0");
    }

    @Test
    public void stringViewWithNonDenseStridesIsRejected() {
        INDArray strings = Nd4j.create("a", "bc", "def");
        // [2] with stride 2 would mean elements 0 and 2, but string reads index the header by
        // logical position and would silently return elements 0 and 1.
        assertRejected(layout(new long[]{2}, new long[]{2}, DataType.UTF8), strings.data(), 0,
                "string elements are read by logical index, so a string layout is dense");
    }

    @Test
    public void stringLayoutWhoseHeaderOverrunsTheBufferIsRejected() {
        INDArray strings = Nd4j.create("a", "bc", "def");
        // 16 strings need a 17-entry (136-byte) offset header; the buffer holds 3 strings' worth.
        assertRejected(layout(new long[]{16}, new long[]{1}, DataType.UTF8), strings.data(), 0,
                "string offset header of 17 entries needs 136 bytes");
    }
}
