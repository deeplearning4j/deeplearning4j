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

import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.HashMap;
import java.util.Map;

import static org.eclipse.deeplearning4j.nd4j.linalg.ops.DeviceBackendGate.requireCudaGraphReplay;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.GatherDeviceIndexRecordTest.withCudaGraphReplayEnvironment;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.KvWindowAdmissionTest.expectedRefusal;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.KvWindowAdmissionTest.nextOp;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * A plan's kernel status boundary covers every device the plan launched on, not only the current one.
 *
 * <p>A segment bound to another device launches its producers with that device's LaunchContext, so a refusal they
 * record claims THAT device's kernel status record (execution/KernelStatusRecord.h). Under CUDA-graph replay the
 * producers' host code does not run: only the plan's exit publication carries the record to the host, and only the
 * plan's next entry (or the KV-scatter check of the native decode) reads it. Both used to read the current device's
 * record alone, so a refusal on another device's record was never reported.</p>
 *
 * <p>The captured in-place decode of {@link KvWindowAdmissionTest} (dot_product_attention_v2 writing a BSHD cache
 * through kvInPlaceWriteBSHD) runs with every slot placed on a device other than the current one, chosen from the
 * device count, with nothing pinned: the thread's device is never set. A device-written position that puts the
 * one-row window past the cache replays there; the current device's record stays clean (an op on it is green), and
 * the refusal must surface at the call or at the plan's next call with the writer's text, the caches untouched.
 * Afterwards an exact fit is written, the plan's next call and the next op are green, and the plan still replays.</p>
 *
 * <p>A CUDA-graph replay case (DeviceBackendGate.requireCudaGraphReplay): it runs on a CUDA or ZLUDA batch and fails
 * there without a usable device. The two devices are a host property, so a one-GPU host skips it.</p>
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class KernelStatusSecondaryDeviceTest extends BaseNd4jTestWithBackends {

    /** Rows of the cache; one row per decode step. */
    private static final int ROWS = 4;

    @ParameterizedTest
    @MethodSource("configs")
    public void aRefusalClaimedOnAnotherDevicesRecordSurfacesAtTheNextPlanCall(Nd4jBackend backend) {
        requireCudaGraphReplay("CUDA-graph replay on another device");
        final int devices = Nd4j.getAffinityManager().getNumberOfDevices();
        assumeTrue(devices >= 2, "requires a device other than the current one");
        final int current = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        final int other = (current + 1) % devices;
        withCudaGraphReplayEnvironment(() -> {
            try (SameDiff sd = SameDiff.create()) {
                final INDArray key = Nd4j.createFromArray(0.75f, 1.25f).reshape(1, 1, 1, 2);
                final INDArray value = Nd4j.createFromArray(3.0f, 4.0f).reshape(1, 1, 1, 2);
                final INDArray keys = Nd4j.zeros(DataType.FLOAT, 1, ROWS, 1, 2);
                final INDArray values = Nd4j.zeros(DataType.FLOAT, 1, ROWS, 1, 2);
                final INDArray position = Nd4j.scalar(DataType.LONG, 1);
                buildInPlaceDecodeOn(sd, other);

                final Map<String, INDArray> feeds = new HashMap<>(Map.of(
                        "q", Nd4j.createFromArray(0.4f, -0.2f).reshape(1, 1, 1, 2), "k", key, "v", value,
                        "keys", keys, "values", values, "position", position,
                        "bias", Nd4j.zeros(DataType.FLOAT, 1, 1, 1, ROWS)));
                for (int warmup = 0; warmup < 12; warmup++) {
                    keys.assign(0);
                    values.assign(0);
                    sd.output(feeds, "out").values().forEach(INDArray::close);
                    Nd4j.getExecutioner().commit();
                }
                final String placed = "in-place decode on device " + other + " (current " + current + ")";
                assertPlacedOn(sd, other, placed);
                DspPlanAssertions.assertTotalGraphReplaysAtLeast(sd, 1,
                        placed + ": the decode must reach CUDA-graph replay with its cache writes captured");
                DspPlanAssertions.assertFullyReplaying(sd, placed);
                DspPlanAssertions.assertNoCaptureFailures(sd, placed);
                final INDArray zeros = Nd4j.zeros(DataType.FLOAT, 1, ROWS, 1, 2);
                assertEquals(withRow(zeros, key, 1), keys, placed + ": the warmed decode writes its key row");
                assertEquals(withRow(zeros, value, 1), values, placed + ": the warmed decode writes its value row");

                // A device-written position that puts the window past the cache, replayed on the other device: its
                // kvInPlaceWriteBSHD claims that device's record.
                keys.assign(0);
                values.assign(0);
                final INDArray keysBefore = keys.dup();
                final INDArray valuesBefore = values.dup();
                position.assign(ROWS);
                final String context = placed + ", replay at position " + ROWS;
                final int replaysBefore = DspPlanAssertions.getTotalGraphReplays(sd);
                String surfaced = surfacedBy(() -> sd.output(feeds, "out").values().forEach(INDArray::close));
                if (surfaced == null) {
                    Nd4j.getExecutioner().commit();
                    assertTrue(DspPlanAssertions.getTotalGraphReplays(sd) > replaysBefore,
                            context + ": the straddling window must run in a replayed graph (no producer host code)");
                    // The refusal is on the other device's record: an op on the current device is green.
                    nextOp();
                    // The plan's next call reads every device it launched on.
                    position.assign(ROWS - 1);
                    surfaced = surfacedBy(() -> sd.output(feeds, "out").values().forEach(INDArray::close));
                }
                assertNotNull(surfaced, context + ": the refusal recorded on device " + other
                        + "'s record must surface at the plan's next call");
                final String expected = expectedRefusal("kvInPlaceWriteBSHD", ROWS, ROWS - 1);
                assertTrue(surfaced.contains(expected),
                        context + ": expected \"" + expected + "\" in \"" + surfaced + "\"");
                Nd4j.getExecutioner().commit();
                nextOp();
                assertEquals(keysBefore, keys, context + ": the refused calls must leave the key cache untouched");
                assertEquals(valuesBefore, values, context + ": the refused calls must leave the value cache untouched");

                // Exact fit on the same plan: written, and the record is clear (the next call and op are green).
                position.assign(ROWS - 1);
                sd.output(feeds, "out").values().forEach(INDArray::close);
                Nd4j.getExecutioner().commit();
                nextOp();
                assertEquals(withRow(keysBefore, key, ROWS - 1), keys, context + ": exact-fit replay, key cache");
                assertEquals(withRow(valuesBefore, value, ROWS - 1), values,
                        context + ": exact-fit replay, value cache");
                sd.output(feeds, "out").values().forEach(INDArray::close);
                Nd4j.getExecutioner().commit();
                nextOp();
                DspPlanAssertions.assertFullyReplaying(sd, context + ": after the refusal");
                DspPlanAssertions.assertNoCaptureFailures(sd, context + ": after the refusal");
            }
        });
    }

    /**
     * The captured-decode graph of KvWindowAdmissionTest with every slot placed on {@code device} before the native
     * compile: {@code dot_product_attention_v2} over one query row writing its key/value windows in place into
     * {@code ROWS}-row BSHD caches at the placeholder {@code position}, plus 0.25.
     */
    private static void buildInPlaceDecodeOn(SameDiff sd, int device) {
        final SDVariable q = sd.placeHolder("q", DataType.FLOAT, 1, 1, 1, 2);
        final SDVariable k = sd.placeHolder("k", DataType.FLOAT, 1, 1, 1, 2);
        final SDVariable v = sd.placeHolder("v", DataType.FLOAT, 1, 1, 1, 2);
        final SDVariable keyCache = sd.placeHolder("keys", DataType.FLOAT, 1, ROWS, 1, 2);
        final SDVariable valueCache = sd.placeHolder("values", DataType.FLOAT, 1, ROWS, 1, 2);
        final SDVariable cachePosition = sd.placeHolder("position", DataType.LONG);
        final SDVariable attentionBias = sd.placeHolder("bias", DataType.FLOAT, 1, 1, 1, ROWS);
        sd.nn.dotProductAttentionV2("attention", q, v, k, null, null, keyCache, valueCache, cachePosition,
                attentionBias, 1.0, 0.0, false, false).add("out", 0.25);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        final DynamicShapePlan plan = sd.compileDynamicShapePlan("out");
        for (var slot : plan.getSlots()) {
            slot.setTargetDeviceId(device);
        }
        sd.compileNativeDynamicShapePlan("out");
    }

    /** Every native slot runs on {@code device}: otherwise the refusal would land on the current device's record. */
    private static void assertPlacedOn(SameDiff sd, int device, String context) {
        final NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        final Pointer planHandle = DspPlanAssertions.getPlanHandleForQuery(sd);
        assertNotNull(planHandle, context + ": the native plan");
        final int slots = nativeOps.getPlanNumSlots(planHandle);
        assertTrue(slots > 0, context + ": the native plan has no slots");
        for (int slot = 0; slot < slots; slot++) {
            assertEquals(device, nativeOps.getPlanSlotTargetDevice(planHandle, slot),
                    context + ": slot " + slot + " must stay on device " + device);
        }
    }

    /** A copy of {@code cache} whose row {@code row} holds {@code window}. */
    private static INDArray withRow(INDArray cache, INDArray window, int row) {
        final INDArray expected = cache.dup();
        expected.get(NDArrayIndex.all(), NDArrayIndex.interval(row, row + 1), NDArrayIndex.all(), NDArrayIndex.all())
                .assign(window);
        return expected;
    }

    /** The messages of the thrown exception's cause chain, or null when the call returned. */
    private static String surfacedBy(Runnable call) {
        try {
            call.run();
            return null;
        } catch (RuntimeException thrown) {
            final StringBuilder all = new StringBuilder();
            for (Throwable t = thrown; t != null; t = t.getCause()) {
                if (t.getMessage() != null) all.append(t.getMessage()).append(" | ");
                if (t.getCause() == t) break;
            }
            return all.toString();
        }
    }
}
