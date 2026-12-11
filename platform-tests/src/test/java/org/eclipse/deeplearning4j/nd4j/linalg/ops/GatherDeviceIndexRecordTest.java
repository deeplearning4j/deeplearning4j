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
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.HashMap;
import java.util.Map;

import static org.eclipse.deeplearning4j.nd4j.linalg.ops.KvWindowAdmissionTest.nextOp;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.DeviceBackendGate.requireCudaGraphReplay;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.DeviceBackendGate.requireRecordingBackend;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.KvWindowAdmissionTest.refusalMessage;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Index guards follow one rule on every backend: an index operand whose value is host-actual is checked on the host
 * (the op's eager check, the plan's per-call guard); an index operand that lives on the device is checked by the kernel
 * that reads it, which records an out-of-range index in the device's kernel status record
 * (execution/KernelStatusRecord.h) instead of reading out of range. Neither path syncs.
 *
 * <p>For a checkIndices gather this witness pins the device half:</p>
 * <ul>
 *   <li>CUDA, eager: indices produced by a device op (their host copy is stale) are not host-checked; the gather kernel
 *       writes the ADR 0128 zero slice for the bad index and records it, and the next op fails with
 *       {@code <op>: index <i> is outside [0, <limit>) of the indexed dimension; its output slice is zero}. The record
 *       is then clear and the process continues.</li>
 *   <li>CUDA, DSP CUDA-graph replay: the index is produced in the plan (DEVICE_PRODUCED, so no host guard exists for
 *       it and the compiled lanes decline it); the captured native kernel records on a later replay whose index is out
 *       of range, the refusal surfaces after the plan exit, and the next valid replay is green.</li>
 *   <li>CUDA, DSP CUDA-graph replay, placeholder index: host-actual through warmup and capture (the host check holds),
 *       then a later replay is fed indices written by a device op. The plan's guard cannot read them without a sync,
 *       so the captured kernel must still hold the record: a checkIndices gather arms it regardless of where its
 *       indices lived at capture.</li>
 *   <li>CPU: every buffer is host-actual, so the op's host check refuses at the call (control).</li>
 * </ul>
 * Before the device record, the CUDA kernels zero-filled the slice silently: nothing reported the bad index.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class GatherDeviceIndexRecordTest extends BaseNd4jTestWithBackends {

    /** Rows of the gathered input; the bad index is 7. */
    private static final int ROWS = 5;
    private static final int COLS = 3;
    private static final long BAD_INDEX = 7;

    /** The diagnostic of a recorded out-of-range index (describeKernelStatus of execution/KernelStatusRecord.h). */
    static String expectedIndexRecord(String producer, long index, long limit) {
        return producer + ": index " + index + " is outside [0, " + limit
                + ") of the indexed dimension; its output slice is zero";
    }

    private static INDArray input() {
        return Nd4j.linspace(DataType.FLOAT, 1.0, 1.0, ROWS * COLS).reshape(ROWS, COLS);
    }

    /** [1, 7]: written by a device op on CUDA, so the host copy is stale; plain host memory on CPU. */
    private static INDArray indicesOneBad() {
        final INDArray indices = Nd4j.createFromArray(-4L, BAD_INDEX - 5);
        indices.addi(5);
        return indices;
    }

    @ParameterizedTest
    @MethodSource("configs")
    public void aDeviceResidentOutOfRangeGatherIndexIsRecordedNamingTheIndex(Nd4jBackend backend) {
        requireRecordingBackend("the Vulkan device record lands with the compiled-lane statuses");
        final boolean cpu = Nd4j.getEnvironment().isCPU();
        final INDArray input = input();
        final INDArray indices = indicesOneBad();
        final INDArray output = Nd4j.valueArrayOf(new long[]{2, COLS}, -1.0f, DataType.FLOAT);
        final String context = "gather, index " + BAD_INDEX + " over " + ROWS + " rows";

        final String surfaced = refusalMessage(context, cpu, () -> Nd4j.exec(DynamicCustomOp.builder("gather")
                .addInputs(input, indices)
                .addIntegerArguments(0)
                .addBooleanArguments(true)
                .addOutputs(output)
                .build()));
        if (cpu) {
            assertTrue(surfaced.contains("GATHER OP: please check elements of indices-array, total number of wrong"
                    + " elements is 1"), context + ": the CPU host check must refuse at the call; got \"" + surfaced + "\"");
            return;
        }
        final String expected = expectedIndexRecord("gather", BAD_INDEX, ROWS);
        assertTrue(surfaced.contains(expected),
                context + ": expected \"" + expected + "\" in \"" + surfaced + "\"");
        assertEquals(input.getRow(1), output.getRow(0), context + ": the in-range index gathers its row");
        assertEquals(Nd4j.zeros(DataType.FLOAT, COLS), output.getRow(1),
                context + ": the out-of-range index writes the ADR 0128 zero slice");
        nextOp();
    }

    @ParameterizedTest
    @MethodSource("configs")
    public void aDeviceResidentOutOfRangeGatherNdCoordinateIsRecordedNamingTheIndex(Nd4jBackend backend) {
        requireRecordingBackend("the Vulkan device record lands with the compiled-lane statuses");
        final boolean cpu = Nd4j.getEnvironment().isCPU();
        final INDArray input = input();
        final INDArray indices = indicesOneBad().reshape(2, 1);
        final INDArray output = Nd4j.valueArrayOf(new long[]{2, COLS}, -1.0f, DataType.FLOAT);
        final String context = "gather_nd, coordinate " + BAD_INDEX + " over " + ROWS + " rows";

        final String surfaced = refusalMessage(context, cpu, () -> Nd4j.exec(DynamicCustomOp.builder("gather_nd")
                .addInputs(input, indices)
                .addBooleanArguments(true)
                .addOutputs(output)
                .build()));
        if (cpu) {
            assertTrue(surfaced.contains("GATHER_ND OP: please check elements of indices-array, total number of wrong"
                    + " elements is 1"), context + ": the CPU host check must refuse at the call; got \"" + surfaced + "\"");
            return;
        }
        final String expected = expectedIndexRecord("gather_nd", BAD_INDEX, ROWS);
        assertTrue(surfaced.contains(expected),
                context + ": expected \"" + expected + "\" in \"" + surfaced + "\"");
        assertEquals(input.getRow(1), output.getRow(0), context + ": the in-range coordinate gathers its row");
        assertEquals(Nd4j.zeros(DataType.FLOAT, COLS), output.getRow(1),
                context + ": the out-of-range coordinate writes the ADR 0128 zero slice");
        nextOp();
    }

    /**
     * DSP CUDA-graph replay of a gather whose index is produced in the plan ({@code base + 5}): a DEVICE_PRODUCED
     * operand, so no host guard can read it and the captured native gather kernel is the only check. A later replay
     * whose index is out of range records it; the refusal surfaces after the plan exit naming the index, and the next
     * replay with valid indices is green on the same plan.
     */
    @ParameterizedTest
    @MethodSource("configs")
    public void aReplayedGatherRecordsAPlanProducedOutOfRangeIndex(Nd4jBackend backend) {
        requireCudaGraphReplay("CUDA-graph replay");
        withCudaGraphReplayEnvironment(() -> {
            try (SameDiff sd = SameDiff.create()) {
                final INDArray data = input();
                final INDArray base = Nd4j.createFromArray(-4L, -3L);

                final SDVariable d = sd.placeHolder("data", DataType.FLOAT, ROWS, COLS);
                final SDVariable b = sd.placeHolder("base", DataType.LONG, 2);
                // Produced in the plan (DEVICE_PRODUCED): no host guard can read it before the launch.
                final SDVariable index = b.add("index", sd.constant("five", Nd4j.scalar(DataType.LONG, 5L)));
                sd.gather("gathered", d, index, 0).add("out", 0.25);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.compileDynamicShapePlan("out");
                sd.compileNativeDynamicShapePlan("out");

                final Map<String, INDArray> feeds = new HashMap<>(Map.of("data", data, "base", base));
                for (int warmup = 0; warmup < 12; warmup++) {
                    sd.output(feeds, "out").values().forEach(INDArray::close);
                    Nd4j.getExecutioner().commit();
                }
                DspPlanAssertions.assertTotalGraphReplaysAtLeast(sd, 1,
                        "the gather must reach CUDA-graph replay with its index produced in the plan");
                DspPlanAssertions.assertNoCaptureFailures(sd, "captured gather");

                // A later replay whose plan-produced index is 7 over 5 rows.
                base.putScalar(1, BAD_INDEX - 5);
                final String context = "replayed gather, plan-produced index " + BAD_INDEX;
                final String surfaced = refusalMessage(context, false,
                        () -> sd.output(feeds, "out").values().forEach(INDArray::close));
                final String expected = expectedIndexRecord("gather", BAD_INDEX, ROWS);
                assertTrue(surfaced.contains(expected),
                        context + ": expected \"" + expected + "\" in \"" + surfaced + "\"");

                // Valid indices on the same plan: green, and the next op succeeds.
                base.putScalar(1, -3L);
                final INDArray out = sd.output(feeds, "out").get("out");
                Nd4j.getExecutioner().commit();
                nextOp();
                final INDArray expectedOut = Nd4j.vstack(data.getRow(1, true), data.getRow(2, true)).add(0.25);
                assertEquals(expectedOut, out, "valid replay after a recorded index");
                out.close();
                DspPlanAssertions.assertNoCaptureFailures(sd, "gather after a recorded index");
            }
        });
    }

    /**
     * DSP CUDA-graph replay of a gather over a placeholder index (EXTERNAL_INPUT). Every warmup feeds host-written
     * indices, so the index is host-actual when the gather is captured and the host check holds. A later replay is fed
     * [1, 7] written by a device op: its host copy is stale, so the plan's per-call guard cannot read it without a sync
     * and leaves it to the device. The captured kernel must hold the record anyway (a checkIndices gather arms it
     * whatever its indices' residency at capture), so the refusal surfaces after the plan exit naming the index, and the
     * next replay with valid host indices is green on the same plan.
     */
    @ParameterizedTest
    @MethodSource("configs")
    public void aReplayedGatherCapturedOverHostIndicesRecordsADeviceWrittenOutOfRangeIndex(Nd4jBackend backend) {
        requireCudaGraphReplay("CUDA-graph replay");
        withCudaGraphReplayEnvironment(() -> {
            try (SameDiff sd = SameDiff.create()) {
                final INDArray data = input();

                final SDVariable d = sd.placeHolder("data", DataType.FLOAT, ROWS, COLS);
                final SDVariable i = sd.placeHolder("idx", DataType.LONG, 2);
                sd.gather("gathered", d, i, 0).add("out", 0.25);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.compileDynamicShapePlan("out");
                sd.compileNativeDynamicShapePlan("out");

                // Host-written indices: host-actual through warmup and capture.
                final Map<String, INDArray> feeds = new HashMap<>(Map.of("data", data,
                        "idx", Nd4j.createFromArray(1L, 2L)));
                for (int warmup = 0; warmup < 12; warmup++) {
                    sd.output(feeds, "out").values().forEach(INDArray::close);
                    Nd4j.getExecutioner().commit();
                }
                DspPlanAssertions.assertTotalGraphReplaysAtLeast(sd, 1,
                        "the gather must reach CUDA-graph replay over its placeholder index");
                DspPlanAssertions.assertNoCaptureFailures(sd, "captured gather over a placeholder index");

                // A later replay fed [1, 7] written by a device op: its host copy is stale.
                feeds.put("idx", indicesOneBad());
                final String context = "replayed gather, device-written placeholder index " + BAD_INDEX;
                final String surfaced = refusalMessage(context, false,
                        () -> sd.output(feeds, "out").values().forEach(INDArray::close));
                final String expected = expectedIndexRecord("gather", BAD_INDEX, ROWS);
                assertTrue(surfaced.contains(expected),
                        context + ": expected \"" + expected + "\" in \"" + surfaced + "\"");

                // Valid host indices on the same plan: green, and the next op succeeds.
                feeds.put("idx", Nd4j.createFromArray(1L, 2L));
                final INDArray out = sd.output(feeds, "out").get("out");
                Nd4j.getExecutioner().commit();
                nextOp();
                final INDArray expectedOut = Nd4j.vstack(data.getRow(1, true), data.getRow(2, true)).add(0.25);
                assertEquals(expectedOut, out, "valid replay after a recorded placeholder index");
                out.close();
                DspPlanAssertions.assertNoCaptureFailures(sd, "gather after a recorded placeholder index");
            }
        });
    }

    /** Runs {@code body} with DSP CUDA-graph replay enabled (the toggles of KvWindowAdmissionTest), then restores them. */
    static void withCudaGraphReplayEnvironment(Runnable body) {
        final var environment = Nd4j.getEnvironment();
        final boolean dynamicPlans = InferenceSession.isDynamicShapePlanEnabled();
        final boolean sectionFusion = environment.tritonSectionFusion();
        final boolean graphCapture = environment.tritonGraphCapture();
        final boolean compileAll = environment.tritonCompileAll();
        final boolean consolidatedArgs = environment.tritonConsolidatedArgTable();
        final boolean dirtyTracking = environment.tritonArgDirtyTracking();
        final boolean mergeSegments = environment.dspFreezeMergeSegments();
        final int captureMinExec = environment.tritonCaptureMinExec();
        final String forceRecompile = System.getProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE);
        System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE, "true");
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            environment.setTritonSectionFusion(true);
            environment.setTritonGraphCapture(false);
            environment.setTritonCompileAll(true);
            environment.setTritonConsolidatedArgTable(true);
            environment.setTritonArgDirtyTracking(true);
            environment.setDspFreezeMergeSegments(true);
            environment.setTritonCaptureMinExec(1);
            body.run();
        } finally {
            environment.setTritonCaptureMinExec(captureMinExec);
            environment.setDspFreezeMergeSegments(mergeSegments);
            environment.setTritonArgDirtyTracking(dirtyTracking);
            environment.setTritonConsolidatedArgTable(consolidatedArgs);
            environment.setTritonCompileAll(compileAll);
            environment.setTritonGraphCapture(graphCapture);
            environment.setTritonSectionFusion(sectionFusion);
            InferenceSession.setDynamicShapePlanEnabled(dynamicPlans);
            if (forceRecompile == null) {
                System.clearProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE);
            } else {
                System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE, forceRecompile);
            }
            Nd4j.getExecutioner().commit();
        }
    }
}
