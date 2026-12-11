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

package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.eclipse.deeplearning4j.nd4j.linalg.ops.DeviceBackendGate.recordingBackend;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.KvWindowAdmissionTest.nextOp;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.KvWindowAdmissionTest.refusalMessage;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The segment half of the index-guard rule (guard-A bundle): segment ids whose host copy is current are checked on the
 * host and fail the op at the call; ids written on the device are checked by the CUDA check kernels, which record the
 * first violation in the device's kernel status record (execution/KernelStatusRecord.h,
 * {@code KERNEL_STATUS_SEGMENT_IDS_ORDER} / {@code _RANGE}). Neither path waits on the host.
 *
 * <ul>
 *   <li>CUDA, eager {@code segment_sum} over device-written ids {@code [0, 0, 3, 1]} with a caller-provided output (no
 *       shape fn, so nothing reads the ids on the host): the refusal names {@code segment: id 1 follows id 3}.</li>
 *   <li>CUDA, eager {@code unsorted_segment_sum} over device-written ids {@code [0, 7, 1, 2]} and 3 classes: the
 *       refusal names {@code unsorted_segment: id 7 is outside [0, 3)}, and the in-range rows are summed while the
 *       out-of-range one is dropped.</li>
 *   <li>CPU: every buffer is host-actual, so the op's own check refuses at the call (control).</li>
 * </ul>
 * Before the record, CUDA read a three-word report back after a stream synchronize: a host wait on every eager call,
 * and a throw under capture for ids produced on the device.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class SegmentIdsDeviceRecordTest extends BaseNd4jTestWithBackends {

    private static final int ROWS = 4;
    private static final int COLS = 2;
    private static final long CLASSES = 3;

    /** The diagnostic of a recorded segment-id order violation (describeKernelStatus of execution/KernelStatusRecord.h). */
    static String expectedOrderRecord(long offending, long previous) {
        return "segment: id " + offending + " follows id " + previous + "; segment ids must be non-negative and ascending";
    }

    /** The diagnostic of a recorded segment id outside the classes. */
    static String expectedRangeRecord(long offending, long classes) {
        return "unsorted_segment: id " + offending + " is outside [0, " + classes
                + ") of the segment classes; its row is dropped";
    }

    private static INDArray input() {
        return Nd4j.linspace(DataType.FLOAT, 1.0, 1.0, ROWS * COLS).reshape(ROWS, COLS);
    }

    /** Written by a device op on CUDA, so the host copy is stale; plain host memory on CPU. */
    private static INDArray deviceWritten(long... ids) {
        final long[] shifted = new long[ids.length];
        for (int i = 0; i < ids.length; i++) shifted[i] = ids[i] - 5;
        final INDArray written = Nd4j.createFromArray(shifted);
        written.addi(5);
        return written;
    }

    @ParameterizedTest
    @MethodSource("configs")
    public void aDeviceResidentSegmentIdOutOfOrderIsRecordedNamingTheIds(Nd4jBackend backend) {
        assumeTrue(recordingBackend(), "the Vulkan device record lands with the compiled-lane statuses");
        final boolean cpu = Nd4j.getEnvironment().isCPU();
        final INDArray ids = deviceWritten(0L, 0L, 3L, 1L);
        final INDArray output = Nd4j.valueArrayOf(new long[]{2, COLS}, -1.0f, DataType.FLOAT);
        final String context = "segment_sum, ids [0, 0, 3, 1]";

        final String surfaced = refusalMessage(context, cpu, () -> Nd4j.exec(DynamicCustomOp.builder("segment_sum")
                .addInputs(input(), ids)
                .addOutputs(output)
                .build()));
        if (cpu) {
            assertTrue(surfaced.contains("segment_sum: segment indices should be non-negative and arranged in ascending"
                    + " order, but the id 1 follows the id 3."), context + ": the CPU host check must refuse at the call;"
                    + " got \"" + surfaced + "\"");
            return;
        }
        final String expected = expectedOrderRecord(1, 3);
        assertTrue(surfaced.contains(expected), context + ": expected \"" + expected + "\" in \"" + surfaced + "\"");
        nextOp();
    }

    @ParameterizedTest
    @MethodSource("configs")
    public void aDeviceResidentUnsortedSegmentIdOutsideTheClassesIsRecordedAndItsRowDropped(Nd4jBackend backend) {
        assumeTrue(recordingBackend(), "the Vulkan device record lands with the compiled-lane statuses");
        final boolean cpu = Nd4j.getEnvironment().isCPU();
        final INDArray input = input();
        final INDArray ids = deviceWritten(0L, 7L, 1L, 2L);
        final INDArray output = Nd4j.valueArrayOf(new long[]{CLASSES, COLS}, -1.0f, DataType.FLOAT);
        final String context = "unsorted_segment_sum, ids [0, 7, 1, 2] over " + CLASSES + " classes";

        final String surfaced = refusalMessage(context, cpu,
                () -> Nd4j.exec(DynamicCustomOp.builder("unsorted_segment_sum")
                        .addInputs(input, ids)
                        .addIntegerArguments(CLASSES)
                        .addOutputs(output)
                        .build()));
        if (cpu) {
            assertTrue(surfaced.contains("unsorted_segment_sum: segment indices should be in range [0, 3), but the id 7"
                    + " is not."), context + ": the CPU host check must refuse at the call; got \"" + surfaced + "\"");
            return;
        }
        final String expected = expectedRangeRecord(7, CLASSES);
        assertTrue(surfaced.contains(expected), context + ": expected \"" + expected + "\" in \"" + surfaced + "\"");
        // Rows 0, 2 and 3 land in classes 0, 1 and 2; row 1 (id 7) is dropped.
        final INDArray expectedOut = Nd4j.createUninitialized(DataType.FLOAT, CLASSES, COLS);
        expectedOut.putRow(0, input.getRow(0));
        expectedOut.putRow(1, input.getRow(2));
        expectedOut.putRow(2, input.getRow(3));
        assertEquals(expectedOut, output, context + ": the in-range rows are summed and the out-of-range one is dropped");
        nextOp();
    }
}
