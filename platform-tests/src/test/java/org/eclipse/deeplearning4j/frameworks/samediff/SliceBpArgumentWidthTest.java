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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.frameworks.samediff;

import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.shape.bp.SliceBp;
import org.nd4j.linalg.api.ops.impl.shape.bp.StridedSliceBp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * slice_bp / strided_slice_bp index arguments are LongType end to end (slice.cpp, strided_slice.cpp, Slice/SliceBp).
 * An extent beyond 2^31 is impractical in a test, so the width is witnessed by what a truncation used to admit: a
 * begin of 2^32 + 1 read through an int is 1, a valid window on a [4] input, and the op scattered there. Read as
 * LongType it lies beyond the axis and native REQUIREs reject it. The bp window is also the forward's: an end of -1
 * reaches the axis's end, and an empty forward window has an all-zero gradient.
 */
class SliceBpArgumentWidthTest {

    private static final long BEYOND_INT32 = (1L << 32) + 1;

    @Test
    void sliceBpRejectsAnIArgBeginBeyondInt32() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.constant("x", Nd4j.zeros(DataType.FLOAT, 4));
        SDVariable gradOut = sd.constant("gradOut", Nd4j.ones(DataType.FLOAT, 1));
        SDVariable out = new SliceBp(sd, x, gradOut, new long[] {BEYOND_INT32}, new long[] {1}).outputVariable();
        assertThrows(RuntimeException.class, () -> sd.output(Collections.emptyMap(), out.name()),
                "a begin of 2^32 + 1 lies beyond a [4] axis; an int read wrapped it to 1");
    }

    @Test
    void stridedSliceBpRejectsATensorBeginBeyondInt32() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.constant("x", Nd4j.zeros(DataType.FLOAT, 4));
        SDVariable gradOut = sd.constant("gradOut", Nd4j.ones(DataType.FLOAT, 1));
        SDVariable begin = sd.constant("begin", Nd4j.createFromArray(BEYOND_INT32));
        SDVariable end = sd.constant("end", Nd4j.createFromArray(BEYOND_INT32 + 1));
        SDVariable strides = sd.constant("strides", Nd4j.createFromArray(1L));
        SDVariable out = new StridedSliceBp(sd, x, gradOut, begin, end, strides, 0, 0, 0, 0, 0).outputVariable();
        assertThrows(RuntimeException.class, () -> sd.output(Collections.emptyMap(), out.name()),
                "a begin of 2^32 + 1 lies beyond a [4] axis; e<int> wrapped it to 1");
    }

    @Test
    void stridedSliceBpTensorEndMinusOneIsTheForwardWindow() {
        // The forward strided_slice of x[5] at begin 1, end -1 (axis extent - 1 = 4, matching ONNX/TF Slice), stride 1
        // selects [1, 4): three elements.
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.constant("x", Nd4j.zeros(DataType.FLOAT, 5));
        SDVariable gradOut = sd.constant("gradOut", Nd4j.createFromArray(1f, 2f, 3f));
        SDVariable begin = sd.constant("begin", Nd4j.createFromArray(1L));
        SDVariable end = sd.constant("end", Nd4j.createFromArray(-1L));
        SDVariable strides = sd.constant("strides", Nd4j.createFromArray(1L));
        SDVariable out = new StridedSliceBp(sd, x, gradOut, begin, end, strides, 0, 0, 0, 0, 0).outputVariable();
        INDArray gradIn = sd.output(Collections.emptyMap(), out.name()).get(out.name());
        assertArrayEquals(new float[] {0f, 1f, 2f, 3f, 0f}, gradIn.dup().data().asFloat(), 0f);
    }

    @Test
    void stridedSliceBpFourInputTensorFormDefaultsStridesToOne() {
        // The tensor form is (x, dL/dz, begin, end[, strides]). A four-input call has no strides tensor, so every stride
        // is 1 and its gradient is the five-input call's with strides {1, 1}; strided_slice.cpp read input 4 for any
        // width of 4 or more. Not FP8-specific, so a floating and an integer dtype. Window of x[6, 5]: rows 1..4, columns
        // 2..4, so dL/dz is [4, 3] and its [0, 0] lands at x[1, 2].
        for (DataType type : new DataType[] {DataType.FLOAT, DataType.INT}) {
            INDArray x = Nd4j.zeros(type, 6, 5);
            // 1, 2, ..., 12: Nd4j.linspace(type, lower, step, count) takes a step, not an upper bound.
            INDArray gradOut = Nd4j.linspace(DataType.FLOAT, 1.0, 1.0, 12).reshape(4, 3).castTo(type);
            INDArray begin = Nd4j.createFromArray(1L, 2L);
            INDArray end = Nd4j.createFromArray(5L, 5L);
            INDArray four = Nd4j.exec(DynamicCustomOp.builder("strided_slice_bp").addInputs(x, gradOut, begin, end)
                    .addIntegerArguments(0, 0, 0, 0, 0).build())[0];
            INDArray five = Nd4j.exec(DynamicCustomOp.builder("strided_slice_bp")
                    .addInputs(x, gradOut, begin, end, Nd4j.createFromArray(1L, 1L))
                    .addIntegerArguments(0, 0, 0, 0, 0).build())[0];
            assertEquals(type, four.dataType(), type + ": the gradient keeps x's type");
            assertEquals(five, four, type + ": the four-input gradient must be the five-input one with strides 1");
            assertEquals(1.0, four.getDouble(1, 2), 0.0, type + ": dL/dz[0, 0] lands at x[1, 2]");
            assertEquals(12.0, four.getDouble(4, 4), 0.0, type + ": dL/dz[3, 2] lands at x[4, 4]");
            assertEquals(0.0, four.getDouble(0, 0), 0.0, type + ": outside the window the gradient is 0");
        }
    }

    @Test
    void sliceBpOfAnEmptyWindowIsZero() {
        // The forward slice of x[3, 4] at begin {0, 4}, size {-1, -1} is the empty [3, 0]; its gradient is all zeros.
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.constant("x", Nd4j.ones(DataType.FLOAT, 3, 4));
        SDVariable gradOut = sd.constant("gradOut", Nd4j.create(DataType.FLOAT, 3, 0));
        SDVariable out = new SliceBp(sd, x, gradOut, new long[] {0, 4}, new long[] {-1, -1}).outputVariable();
        INDArray gradIn = sd.output(Collections.emptyMap(), out.name()).get(out.name());
        assertArrayEquals(new long[] {3, 4}, gradIn.shape());
        assertEquals(0.0, gradIn.dup().castTo(DataType.DOUBLE).amaxNumber().doubleValue(), 0.0);
    }
}
