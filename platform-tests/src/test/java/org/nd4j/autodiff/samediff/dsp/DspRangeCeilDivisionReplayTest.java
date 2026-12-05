/*
 *  ******************************************************************************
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
package org.nd4j.autodiff.samediff.dsp;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * DspValueKeySegmentTest already pins the contract that range's output extent must be
 * recomputed on every frozen replay (not just the capture step), but every one of its cases
 * uses delta=1, where (limit-start)/delta is always an exact integer -- precisely the regime
 * where an ad-hoc "truncate the quotient, then patch up with a start+steps*delta magnitude
 * comparison" length formula and the correct TF/numpy ceil-division formula
 * ({@code ops/declarable/helpers/range.h::rangeLengthInteger}/{@code rangeLengthFloat}) always
 * agreed. These tests instead drive range through the DSP plan compiler/executor with a
 * non-unit delta across repeated frozen replays, including the boundary where the span is
 * smaller than {@code |delta|} (the exact shape that made Vulkan's independently-reimplemented
 * formula decline a perfectly valid native range because its truncated quotient was 0 before its
 * own patch-up ever ran). Whichever compiled lowering lane the running backend/build admits this
 * plan to must produce the same length and values as the native executor every time the inputs
 * change the output extent.
 */
@Tag("samediff")
@DisplayName("DSP Range Ceil-Division Replay Correctness")
public class DspRangeCeilDivisionReplayTest {

    /**
     * start varies every replay; limit=0 and delta=-3 are frozen constants. Every one of these
     * lengths is a non-exact ceil-division, and start=1 is the span(1) &lt; |delta|(3) boundary
     * that a floor-truncation-plus-patch-up formula would miscompute.
     */
    @Test
    @DisplayName("integer range recomputes a non-exact ceil-division extent on every frozen replay")
    public void testIntegerNonExactCeilDivisionAcrossFrozenReplays() {
        SameDiff sd = SameDiff.create();
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);

        SDVariable start = sd.placeHolder("start", DataType.INT64);
        SDVariable limit = sd.constant(Nd4j.scalar(DataType.INT64, 0));
        SDVariable delta = sd.constant(Nd4j.scalar(DataType.INT64, -3));
        sd.range("range_output", start, limit, delta, DataType.INT64);

        long[] starts = {10, 7, 4, 1};
        long[][] expected = {
                {10, 7, 4, 1},  // ceil(10/3)=4
                {7, 4, 1},      // ceil(7/3)=3
                {4, 1},         // ceil(4/3)=2
                {1},            // ceil(1/3)=1 -- span(1) < |delta|(3)
        };

        for (int execution = 0; execution < starts.length; execution++) {
            INDArray result = sd.outputSingle(
                    Map.of("start", Nd4j.scalar(DataType.INT64, starts[execution])),
                    "range_output");

            assertEquals(expected[execution].length, result.length(),
                    "Execution " + execution + " (start=" + starts[execution] + "): wrong range extent");
            for (int i = 0; i < expected[execution].length; i++) {
                assertEquals(expected[execution][i], result.getLong(i),
                        "Execution " + execution + " (start=" + starts[execution] + "): wrong value at " + i);
            }
        }

        DspHandle handle = sd.dsp();
        int rangeSlot = findSlot(handle, "range");
        assertTrue(rangeSlot >= 0, "range op must have a compiled plan slot");
        sd.close();
    }

    /**
     * limit varies every replay; start=0.0 and delta=3.0 are frozen constants. Every length here
     * is a non-exact floating ceil-division (rangeLengthFloat), the same formula family as the
     * integer case above but computed in double.
     */
    @Test
    @DisplayName("floating range recomputes a non-exact ceil-division extent on every frozen replay")
    public void testFloatingNonExactCeilDivisionAcrossFrozenReplays() {
        SameDiff sd = SameDiff.create();
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);

        SDVariable start = sd.constant(Nd4j.scalar(DataType.FLOAT, 0.0));
        SDVariable limit = sd.placeHolder("limit", DataType.FLOAT);
        SDVariable delta = sd.constant(Nd4j.scalar(DataType.FLOAT, 3.0));
        sd.range("range_output", start, limit, delta, DataType.FLOAT);

        float[] limits = {1.0f, 4.0f, 7.0f, 10.0f, 13.0f};
        float[][] expected = {
                {0.0f},
                {0.0f, 3.0f},
                {0.0f, 3.0f, 6.0f},
                {0.0f, 3.0f, 6.0f, 9.0f},
                {0.0f, 3.0f, 6.0f, 9.0f, 12.0f},
        };

        for (int execution = 0; execution < limits.length; execution++) {
            INDArray result = sd.outputSingle(
                    Map.of("limit", Nd4j.scalar(DataType.FLOAT, limits[execution])),
                    "range_output");

            assertEquals(expected[execution].length, result.length(),
                    "Execution " + execution + " (limit=" + limits[execution] + "): wrong range extent");
            for (int i = 0; i < expected[execution].length; i++) {
                assertEquals(expected[execution][i], result.getFloat(i), 1e-4f,
                        "Execution " + execution + " (limit=" + limits[execution] + "): wrong value at " + i);
            }
        }

        sd.close();
    }

    private static int findSlot(DspHandle handle, String opName) {
        for (int slot = 0; slot < handle.totalSlots(); slot++) {
            if (opName.equalsIgnoreCase(handle.slotOpName(slot))) {
                return slot;
            }
        }
        return -1;
    }
}
