/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.bytedeco.javacpp.LongPointer;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.memory.deallocation.DeallocatorService;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

@NativeTag
@Isolated("Reads native buffer-close diagnostics")
public class ScalarNumberOwnershipTest {

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16", "LONG"})
    void sumNumberReleasesOwnedScalarWithoutClosingInput(DataType dtype) {
        try (INDArray c = Nd4j.ones(dtype, 4, 8);
             INDArray f = c.dup('f')) {
            INDArray stepped = c.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 8));
            for (INDArray input : new INDArray[]{c, f, stepped}) {
                // Populate shape/op caches before observing owned result release.
                assertEquals(input.length(), input.sumNumber().doubleValue(), 0.0);
                // The close diagnostics are process-wide; keep background cleanups of
                // unrelated collected buffers out of the measured window.
                DeallocatorService deallocators = Nd4j.getDeallocatorService();
                deallocators.pauseDeallocation();
                try {
                    Nd4j.getNativeOps().dbCloseResetDiagnostics();
                    for (int call = 0; call < 8; call++) {
                        assertEquals(input.length(), input.sumNumber().doubleValue(), 0.0);
                        assertFalse(input.wasClosed(), "number extraction must preserve its borrowed input");
                        try (LongPointer stats = new LongPointer(9)) {
                            Nd4j.getNativeOps().dbCloseGetDiagnostics(stats);
                            assertEquals(call + 1L, stats.get(7),
                                    "each sumNumber call must release its own scalar immediately: " + dtype);
                        }
                    }
                } finally {
                    deallocators.resumeDeallocation();
                }
                assertEquals(1.0, input.getDouble(0), 0.0);
            }
        }
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16", "LONG"})
    void scalarSumNumberKeepsCallerStorage(DataType dtype) {
        try (INDArray scalar = Nd4j.scalar(dtype, 7)) {
            DeallocatorService deallocators = Nd4j.getDeallocatorService();
            deallocators.pauseDeallocation();
            try {
                Nd4j.getNativeOps().dbCloseResetDiagnostics();
                assertEquals(7.0, scalar.sumNumber().doubleValue(), 0.0);
                assertFalse(scalar.wasClosed());
                try (LongPointer stats = new LongPointer(9)) {
                    Nd4j.getNativeOps().dbCloseGetDiagnostics(stats);
                    assertEquals(0L, stats.get(7), "scalar input is borrowed, not an owned reduction result");
                }
            } finally {
                deallocators.resumeDeallocation();
            }
            assertEquals(7.0, scalar.getDouble(0), 0.0);
        }
    }
}
