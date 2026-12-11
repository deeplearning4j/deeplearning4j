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

package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterAdd;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.HashMap;
import java.util.Map;

import static org.eclipse.deeplearning4j.nd4j.linalg.ops.GatherDeviceIndexRecordTest.withCudaGraphReplayEnvironment;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.KvWindowAdmissionTest.nextOp;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.DeviceBackendGate.requireCudaGraphReplay;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.DeviceBackendGate.requireRecordingBackend;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.KvWindowAdmissionTest.refusalMessage;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The scatter half of the index-guard rule (INC-ca8e9e89a7d2): an index operand whose value is host-actual is checked
 * on the host; an index operand that lives on the device is checked by the scatter kernel that reads it, which drops
 * the out-of-range update (as it always has) and records the index in the device's kernel status record
 * (execution/KernelStatusRecord.h). Neither path syncs.
 *
 * <p>For a checkIndices scatter this witness pins the device half:</p>
 * <ul>
 *   <li>CUDA, eager, {@code scatter_add} and {@code scatter_nd_add}: indices written by a device op (their host copy is
 *       stale) are not read on the host. The kernel applies the in-range update, drops the out-of-range one and records
 *       it, and the next op fails with
 *       {@code <producer>: index <i> is outside [0, <limit>) of the indexed dimension; its update is dropped}. The record
 *       is then clear and the process continues.</li>
 *   <li>CUDA, DSP CUDA-graph replay: a checkIndices {@code scatter_add} over a placeholder index, captured while the
 *       index is host-actual, then fed indices written by a device op on a later replay. The captured kernel must hold
 *       the record; the refusal surfaces after the plan exit and the next valid replay is green.</li>
 *   <li>CPU: every buffer is host-actual, so the op's host check refuses at the call (control).</li>
 * </ul>
 * Before the device record, CUDA's checkIndices counted the bad indices in a kernel and read the count back after a
 * stream synchronize: a sync per eager call, and a throw (the host readback barrier) under capture.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class ScatterDeviceIndexRecordTest extends BaseNd4jTestWithBackends {

    /** Rows of the scattered-into array; the bad index is 7. */
    private static final int ROWS = 5;
    private static final int COLS = 3;
    private static final long BAD_INDEX = 7;

    /** The diagnostic of a recorded out-of-range scatter index (describeKernelStatus of execution/KernelStatusRecord.h). */
    static String expectedScatterRecord(String producer, long index, long limit) {
        return producer + ": index " + index + " is outside [0, " + limit
                + ") of the indexed dimension; its update is dropped";
    }

    private static INDArray input() {
        return Nd4j.linspace(DataType.FLOAT, 1.0, 1.0, ROWS * COLS).reshape(ROWS, COLS);
    }

    private static INDArray updates() {
        return Nd4j.ones(DataType.FLOAT, 2, COLS);
    }

    /** [1, 7]: written by a device op on CUDA, so the host copy is stale; plain host memory on CPU. */
    private static INDArray indicesOneBad() {
        final INDArray indices = Nd4j.createFromArray(-4L, BAD_INDEX - 5);
        indices.addi(5);
        return indices;
    }

    /** The input with row 1 incremented by one: the in-range update applied, the out-of-range one dropped. */
    private static INDArray inputWithRowOneUpdated() {
        final INDArray expected = input();
        expected.getRow(1).addi(1.0f);
        return expected;
    }

    @ParameterizedTest
    @MethodSource("configs")
    public void aDeviceResidentOutOfRangeScatterIndexIsRecordedNamingTheIndex(Nd4jBackend backend) {
        requireRecordingBackend("the Vulkan device record lands with the compiled-lane statuses");
        final boolean cpu = Nd4j.getEnvironment().isCPU();
        final INDArray input = input();
        final INDArray indices = indicesOneBad();
        final INDArray output = Nd4j.valueArrayOf(new long[]{ROWS, COLS}, -1.0f, DataType.FLOAT);
        final String context = "scatter_add, index " + BAD_INDEX + " over " + ROWS + " rows";

        final String surfaced = refusalMessage(context, cpu, () -> Nd4j.exec(DynamicCustomOp.builder("scatter_add")
                .addInputs(input, indices, updates())
                .addBooleanArguments(false, true)
                .addOutputs(output)
                .build()));
        if (cpu) {
            assertTrue(surfaced.contains("SCATTER_ADD OP: please check elements of indices-array, total number of"
                    + " wrong elements is 1"), context + ": the CPU host check must refuse at the call; got \""
                    + surfaced + "\"");
            return;
        }
        final String expected = expectedScatterRecord("scatter", BAD_INDEX, ROWS);
        assertTrue(surfaced.contains(expected),
                context + ": expected \"" + expected + "\" in \"" + surfaced + "\"");
        assertEquals(inputWithRowOneUpdated(), output,
                context + ": the in-range update is applied and the out-of-range one is dropped");
        nextOp();
    }

    @ParameterizedTest
    @MethodSource("configs")
    public void aDeviceResidentOutOfRangeScatterNdCoordinateIsRecordedNamingTheIndex(Nd4jBackend backend) {
        requireRecordingBackend("the Vulkan device record lands with the compiled-lane statuses");
        final boolean cpu = Nd4j.getEnvironment().isCPU();
        final INDArray input = input();
        final INDArray indices = indicesOneBad().reshape(2, 1);
        final INDArray output = Nd4j.valueArrayOf(new long[]{ROWS, COLS}, -1.0f, DataType.FLOAT);
        final String context = "scatter_nd_add, coordinate " + BAD_INDEX + " over " + ROWS + " rows";

        final String surfaced = refusalMessage(context, cpu, () -> Nd4j.exec(DynamicCustomOp.builder("scatter_nd_add")
                .addInputs(input, indices, updates())
                .addBooleanArguments(false, true)
                .addOutputs(output)
                .build()));
        if (cpu) {
            assertTrue(surfaced.contains("SCATTER_ND_ADD OP: please check elements of indices-array, total number of"
                    + " wrong elements is 1"), context + ": the CPU host check must refuse at the call; got \""
                    + surfaced + "\"");
            return;
        }
        final String expected = expectedScatterRecord("scatter_nd", BAD_INDEX, ROWS);
        assertTrue(surfaced.contains(expected),
                context + ": expected \"" + expected + "\" in \"" + surfaced + "\"");
        assertEquals(inputWithRowOneUpdated(), output,
                context + ": the in-range update is applied and the out-of-range one is dropped");
        nextOp();
    }

    /**
     * DSP CUDA-graph replay of a checkIndices scatter_add (bArgs lock=false, checkIndices=true) over a placeholder
     * index (EXTERNAL_INPUT). Every warmup feeds host-written indices, so the index is host-actual when the scatter is
     * captured. A later replay is fed [1, 7] written by a device op: its host copy is stale, so no host check can read
     * it without a sync. The captured kernel must hold the record, so the refusal surfaces after the plan exit naming
     * the index, and the next replay with valid host indices is green on the same plan.
     */
    @ParameterizedTest
    @MethodSource("configs")
    public void aReplayedScatterCapturedOverHostIndicesRecordsADeviceWrittenOutOfRangeIndex(Nd4jBackend backend) {
        requireCudaGraphReplay("CUDA-graph replay");
        withCudaGraphReplayEnvironment(() -> {
            try (SameDiff sd = SameDiff.create()) {
                final INDArray data = input();

                final SDVariable ref = sd.placeHolder("ref", DataType.FLOAT, ROWS, COLS);
                final SDVariable idx = sd.placeHolder("idx", DataType.LONG, 2);
                final SDVariable upd = sd.placeHolder("upd", DataType.FLOAT, 2, COLS);
                final ScatterAdd scatter = new ScatterAdd(sd, ref, idx, upd);
                // lock = false, checkIndices = true (the SCATTER bArg convention: checkIndices is bArg 1).
                scatter.addBArgument(false, true);
                scatter.outputVariable().add("out", 0.25);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.compileDynamicShapePlan("out");
                sd.compileNativeDynamicShapePlan("out");

                // Host-written indices: host-actual through warmup and capture.
                final Map<String, INDArray> feeds = new HashMap<>(Map.of("ref", data, "upd", updates(),
                        "idx", Nd4j.createFromArray(1L, 2L)));
                for (int warmup = 0; warmup < 12; warmup++) {
                    sd.output(feeds, "out").values().forEach(INDArray::close);
                    Nd4j.getExecutioner().commit();
                }
                DspPlanAssertions.assertTotalGraphReplaysAtLeast(sd, 1,
                        "the checkIndices scatter must reach CUDA-graph replay over its placeholder index");
                DspPlanAssertions.assertNoCaptureFailures(sd, "captured checkIndices scatter");

                // A later replay fed [1, 7] written by a device op: its host copy is stale.
                feeds.put("idx", indicesOneBad());
                final String context = "replayed scatter_add, device-written placeholder index " + BAD_INDEX;
                final String surfaced = refusalMessage(context, false,
                        () -> sd.output(feeds, "out").values().forEach(INDArray::close));
                final String expected = expectedScatterRecord("scatter", BAD_INDEX, ROWS);
                assertTrue(surfaced.contains(expected),
                        context + ": expected \"" + expected + "\" in \"" + surfaced + "\"");

                // Valid host indices on the same plan: green, and the next op succeeds.
                feeds.put("idx", Nd4j.createFromArray(1L, 2L));
                final INDArray out = sd.output(feeds, "out").get("out");
                Nd4j.getExecutioner().commit();
                nextOp();
                final INDArray expectedOut = data.dup();
                expectedOut.getRow(1).addi(1.0f);
                expectedOut.getRow(2).addi(1.0f);
                expectedOut.addi(0.25f);
                assertEquals(expectedOut, out, "valid replay after a recorded scatter index");
                out.close();
                DspPlanAssertions.assertNoCaptureFailures(sd, "scatter after a recorded index");
            }
        });
    }
}
