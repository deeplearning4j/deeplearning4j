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
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.HashMap;
import java.util.Map;

import static org.eclipse.deeplearning4j.nd4j.linalg.ops.DeviceBackendGate.requireVulkan;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.GatherDeviceIndexRecordTest.expectedIndexRecord;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.KvWindowAdmissionTest.nextOp;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.KvWindowAdmissionTest.refusalMessage;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * F-b4b: the Vulkan lane claims the device's kernel status record (execution/vulkan/LaunchContext.cpp). A DSP plan
 * over a placeholder-indexed checkIndices gather compiles onto Vulkan; warmups feed host-written indices, which the
 * plan's host guard checks. A later call is fed indices written by a device op, whose host copy is stale: the guard
 * leaves them to the device (guard-A's DEVICE_RESIDENT verdict), the compiled kernel claims the record with an atomic
 * OR of the claim bit, the plan exit publishes it with no host wait, and the refusal surfaces naming the index
 * ({@code gather: index 7 is outside [0, 5) ...}). The next call with valid indices is green on the same plan and the
 * next op succeeds: consuming the refusal cleared the record.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class VulkanCompiledKernelStatusRecordTest extends BaseNd4jTestWithBackends {

    private static final int ROWS = 5;
    private static final int COLS = 3;
    private static final long BAD_INDEX = 7;

    private static INDArray input() {
        return Nd4j.linspace(DataType.FLOAT, 1.0, 1.0, ROWS * COLS).reshape(ROWS, COLS);
    }

    /** [1, 2] written on the host (host-actual). */
    private static INDArray hostIndices() {
        final INDArray indices = Nd4j.createFromArray(1L, 2L);
        indices.getLong(0);
        return indices;
    }

    /** [1, 7] written by a device op: its host copy is stale. */
    private static INDArray deviceWrittenIndicesOneBad() {
        final INDArray indices = Nd4j.createFromArray(-4L, BAD_INDEX - 5);
        indices.addi(5);
        return indices;
    }

    /** The plan compiled the gather onto the Vulkan lane: never a silent native run. */
    private static void assertGatherCompiledOnVulkan(SameDiff sd, String context) {
        final DspHandle handle = sd.dsp();
        assertTrue(handle.isCompiled(), context + ": the plan never compiled");
        boolean sawGather = false;
        for (int i = 0; i < handle.numSegments(); i++) {
            final String audit = handle.segmentCompilationAudit(i);
            if (audit == null || !audit.contains("\"opName\":\"gather\"")) continue;
            sawGather = true;
            final String backend = handle.segmentCompiledBackend(i);
            assertTrue(backend != null && backend.contains("Vulkan"),
                    context + ": the gather in segment " + i + " was not compiled by Vulkan. Audit: " + audit);
        }
        assertTrue(sawGather, context + ": no segment's compilation audit names the gather");
    }

    @ParameterizedTest
    @MethodSource("configs")
    public void aCompiledVulkanGatherRecordsADeviceWrittenOutOfRangeIndex(Nd4jBackend backend) {
        requireVulkan("the Vulkan kernel status record");
        try (SameDiff sd = SameDiff.create()) {
            final INDArray data = input();
            final SDVariable d = sd.placeHolder("data", DataType.FLOAT, ROWS, COLS);
            final SDVariable index = sd.placeHolder("index", DataType.LONG, 2);
            sd.gather("gathered", d, index, 0).add("out", 0.25);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.compileDynamicShapePlan("out");
            sd.compileNativeDynamicShapePlan("out");

            final Map<String, INDArray> feeds = new HashMap<>(Map.of("data", data, "index", hostIndices()));
            final INDArray expectedOut = Nd4j.vstack(data.getRow(1, true), data.getRow(2, true)).add(0.25);
            for (int warmup = 0; warmup < 6; warmup++) {
                final INDArray out = sd.output(feeds, "out").get("out");
                Nd4j.getExecutioner().commit();
                assertEquals(expectedOut, out, "warmup " + warmup + ": host-written indices [1, 2]");
                out.close();
            }
            assertGatherCompiledOnVulkan(sd, "checkIndices gather over a placeholder index");

            feeds.put("index", deviceWrittenIndicesOneBad());
            final String context = "compiled Vulkan gather, device-written index " + BAD_INDEX;
            final String surfaced = refusalMessage(context, false,
                    () -> sd.output(feeds, "out").values().forEach(INDArray::close));
            final String expected = expectedIndexRecord("gather", BAD_INDEX, ROWS);
            assertTrue(surfaced.contains(expected), context + ": expected \"" + expected + "\" in \"" + surfaced + "\"");

            feeds.put("index", hostIndices());
            final INDArray out = sd.output(feeds, "out").get("out");
            Nd4j.getExecutioner().commit();
            nextOp();
            assertEquals(expectedOut, out, "valid indices after a recorded refusal, on the same plan");
            out.close();
        }
    }
}
