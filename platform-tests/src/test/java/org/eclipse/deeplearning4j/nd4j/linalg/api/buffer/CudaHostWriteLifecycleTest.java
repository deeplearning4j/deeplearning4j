/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.eclipse.deeplearning4j.nd4j.diagnostics.HostReadCounter;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Host writes into CUDA buffers follow the tick lifecycle: the host bytes are written and the host is ticked as the
 * writer; the device copy is refreshed lazily by the next device consumer, on its stream.
 *
 * <pre>
 *   fullHostWriteReadsNothingBack             a write covering the whole buffer keeps none of the device contents, so
 *                                             it never refreshes the host copy first (HostReadCounter stays flat) and
 *                                             the next kernel sees exactly the written values
 *   partialHostWriteKeepsTheDeviceWrittenTail a shorter write keeps the rest of the buffer, which a kernel wrote last:
 *                                             the host copy is refreshed before the write, and the next kernel sees the
 *                                             written head and the device-written tail (every setData dtype route)
 *   blasReadsAHostWrittenResult               a host write into a gemm result read through beta reaches the device
 *                                             before cuBLAS reads it
 * </pre>
 */
@Tag("cuda-only")
@Isolated("Measures the process-wide host-read counter")
public class CudaHostWriteLifecycleTest {
    private static final int LENGTH = 64;
    private static final int HEAD = 4;

    static Stream<DataType> dataTypes() {
        return Stream.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
                DataType.INT, DataType.LONG, DataType.SHORT, DataType.BYTE);
    }

    @BeforeEach
    void setUp() {
        assumeTrue("CUDA".equalsIgnoreCase(Nd4j.getExecutioner().getEnvironmentInformation().getProperty("backend")));
    }

    /** 0..LENGTH-1 in {@code dataType}, then +1 by a kernel, so the device copy is the newest one. */
    private static INDArray deviceWritten(DataType dataType) {
        double[] values = new double[LENGTH];
        for (int i = 0; i < LENGTH; i++) values[i] = i;
        INDArray array = Nd4j.createFromArray(values).castTo(dataType);
        array.addi(1);
        return array;
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("dataTypes")
    void fullHostWriteReadsNothingBack(DataType dataType) {
        INDArray array = deviceWritten(dataType);
        double[] written = new double[LENGTH];
        for (int i = 0; i < LENGTH; i++) written[i] = -(i % 50) - 1;

        HostReadCounter.Snapshot before = HostReadCounter.snapshot();
        array.data().setData(written);
        HostReadCounter.Snapshot reads = HostReadCounter.snapshot().since(before);
        assertEquals(0, reads.getReads(), "a whole-buffer host write refreshed the host copy first: " + reads);

        INDArray consumed = array.mul(1);  // a kernel: uploads the host write on its stream
        for (int i = 0; i < LENGTH; i++)
            assertEquals(written[i], consumed.getDouble(i), 0.0, "element " + i);
        array.close();
        consumed.close();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("dataTypes")
    void partialHostWriteKeepsTheDeviceWrittenTail(DataType dataType) {
        INDArray array = deviceWritten(dataType);
        double[] head = new double[HEAD];
        for (int i = 0; i < HEAD; i++) head[i] = -(i + 1);

        array.data().setData(head);

        INDArray consumed = array.mul(1);
        for (int i = 0; i < LENGTH; i++) {
            double expected = i < HEAD ? head[i] : i + 1;
            assertEquals(expected, consumed.getDouble(i), 0.0, "element " + i);
        }
        array.close();
        consumed.close();
    }

    @Test
    void blasReadsAHostWrittenResult() {
        INDArray a = Nd4j.createFromArray(new float[][] {{1, 2}, {3, 4}}).dup('f');
        INDArray b = Nd4j.createFromArray(new float[][] {{1, 0}, {0, 1}}).dup('f');
        INDArray c = Nd4j.create(DataType.FLOAT, new long[] {2, 2}, 'f');  // gemm requires an f-order result
        c.assign(1.0f);              // device-current
        c.putScalar(0, 0, 5.0f);     // host write, newer than the device copy

        Nd4j.gemm(a, b, c, false, false, 1.0, 1.0);  // c = a * b + c

        float[][] expected = {{6, 3}, {4, 5}};
        for (int row = 0; row < 2; row++)
            for (int col = 0; col < 2; col++)
                assertEquals(expected[row][col], c.getFloat(row, col), 0.0f, "element (" + row + ", " + col + ")");
    }
}
