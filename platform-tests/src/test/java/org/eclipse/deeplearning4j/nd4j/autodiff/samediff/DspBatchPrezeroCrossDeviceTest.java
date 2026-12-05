/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.Pointer;
import org.eclipse.deeplearning4j.llm.generation.SameDiffMemoryUtils;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.BaseND4JTest;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Before a slot runs, DSP zeroes the outputs its op does not fully write. Two or more such
 * outputs are zeroed by one batch-memset kernel, which reads each buffer's pointer and size from
 * a table. The plan used to keep that table in a single device buffer, allocated on the device of
 * the first batch prezero. In a plan split across devices, the other device's kernel then read a
 * table that was not in its memory. Without peer access between the devices this is CUDA error
 * 700, an illegal address: the first failure of the {@code DspOptimizedSlotBySlotTest} training
 * plans split between devices 0 and 1. The table now travels by value as a kernel parameter.
 *
 * <p>Requires two CUDA devices; skipped otherwise.</p>
 */
@Slf4j
public class DspBatchPrezeroCrossDeviceTest extends BaseND4JTest {

    /** One prezero: the zeroed slot range and how many buffers it zeroed. */
    private static final Pattern PREZERO = Pattern.compile(
            "prezeroSegmentOutputs: seg\\[([0-9]+)-([0-9]+)\\] zeroed ([0-9]+) buffers");

    @Override
    public DataType getDataType() {
        return DataType.FLOAT;
    }

    @Override
    public long getTimeoutMilliseconds() {
        return 10 * 60 * 1000L;
    }

    /**
     * Each block projects its input twice with a matmul bound with beta = 1: z = x.y + beta * z
     * reads the output's own prior content, so those slots are never fully-writing whatever the
     * op declares (ADR-0131, argument-dependent output reads) and their outputs are zeroed before
     * every run. A replayed segment zeroes all of its outputs in one batch. Blocks 0-1 run on
     * device 0 and blocks 2-3 on device 1, so each device's segment zeroes four buffers at once.
     * Over a zeroed output the projections of a value v in every element are v and 2v; their sum
     * maps v to 3v, so four blocks give 81v, exactly in FLOAT. A prezero that does not reach an
     * output shows in the values: the projection then adds what the previous run left there.
     */
    @Test
    public void testBatchPrezeroRunsOnEachDeviceOfASplitPlan() {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "requires CUDA");
        assumeTrue(Nd4j.getAffinityManager().getNumberOfDevices() >= 2, "requires two CUDA devices");
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        int rows = 4;
        int width = 64;
        int blocks = 4;
        int firstSecondaryBlock = 2;
        float[] projectionScales = {1f, 2f};
        double outputReadingBeta = 1.0;
        int iterations = 8;
        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        int diagMask = nativeOps.dspDiagGetEnabledMask();
        SameDiff graph = null;
        INDArray x = null;
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            // STREAM_SYNC records every prezero with the number of buffers it zeroed.
            DspDiagnostics.setCategories(diagMask | DspDiagnostics.STREAM_SYNC);
            DspDiagnostics.clear();
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            graph = SameDiff.create();
            graph.setGraphExecutionMode(GraphExecutionMode.CUDA_GRAPHS);
            Map<String, Integer> blockOfVariable = new HashMap<>();
            SDVariable h = graph.placeHolder("x", DataType.FLOAT, rows, width);
            for (int block = 0; block < blocks; block++) {
                SDVariable[] projections = new SDVariable[projectionScales.length];
                for (int p = 0; p < projectionScales.length; p++) {
                    SDVariable weight = graph.constant("w_" + block + "_" + p,
                            Nd4j.valueArrayOf(new long[]{width, width}, projectionScales[p] / width, DataType.FLOAT));
                    projections[p] = new Mmul(graph, h, weight, 1.0, outputReadingBeta, false, false)
                            .outputVariable().rename("p_" + block + "_" + p);
                    blockOfVariable.put(projections[p].name(), block);
                }
                h = projections[0].add(block + 1 == blocks ? "out" : "h_" + block, projections[1]);
                blockOfVariable.put(h.name(), block);
            }
            String[] outputs = {"out"};
            DynamicShapePlan plan = graph.compileDynamicShapePlan(outputs);
            for (var slot : plan.getSlots()) {
                slot.setTargetDeviceId(slotDevice(slot.getOutputVarNames(), blockOfVariable, firstSecondaryBlock));
            }
            graph.compileNativeDynamicShapePlan(outputs);

            x = Nd4j.create(DataType.FLOAT, rows, width);
            for (int iteration = 0; iteration < iterations; iteration++) {
                double value = (1 + iteration % 4) / 64.0;
                x.assign(value);
                double expected = value * Math.pow(projectionScales[0] + projectionScales[1], blocks);
                try (INDArray got = runDsp(graph, x)) {
                    assertArrayEquals(new long[]{rows, width}, got.shape());
                    for (float element : got.data().asFloat()) {
                        assertEquals(expected, element, 1e-6, "parity at iteration " + iteration);
                    }
                }
                assertEquals(0, nativeOps.lastErrorCode(), "native error at iteration " + iteration);
            }

            // Without a batch prezero on each device the graph no longer covers the bug.
            Pointer planHandle = DspPlanAssertions.getPlanHandleForQuery(graph);
            Map<Integer, Integer> batchesByDevice = new TreeMap<>();
            Matcher prezero = PREZERO.matcher(DspDiagnostics.getJsonReport());
            while (prezero.find()) {
                if (Integer.parseInt(prezero.group(3)) < 2) continue;
                int device = nativeOps.getPlanSlotTargetDevice(planHandle, Integer.parseInt(prezero.group(1)));
                batchesByDevice.merge(device, 1, Integer::sum);
            }
            log.info("Batch prezeros by device: {}", batchesByDevice);
            assertEquals(Set.of(0, 1), batchesByDevice.keySet(),
                    "each device must zero two or more buffers in one batch: " + batchesByDevice);
        } finally {
            try {
                if (graph != null) graph.close();
            } finally {
                SameDiffMemoryUtils.safeClose(x);
                DspDiagnostics.setCategories(diagMask);
                InferenceSession.setDynamicShapePlanEnabled(originalDsp);
                Nd4j.getAffinityManager().setDeviceForCurrentThread(originalDevice);
            }
        }
    }

    /** One DSP run; output() returns an owned copy, which is closed after duplicating it. */
    private static INDArray runDsp(SameDiff sd, INDArray x) {
        Map<String, INDArray> result = sd.output(Collections.singletonMap("x", x), "out");
        try (INDArray output = result.get("out")) {
            return output.dup();
        }
    }

    /** Blocks from {@code firstSecondaryBlock} on run on device 1; everything else on device 0. */
    private static int slotDevice(String[] outputNames, Map<String, Integer> blockOfVariable, int firstSecondaryBlock) {
        for (String name : outputNames) {
            Integer block = blockOfVariable.get(name);
            if (block != null) return block >= firstSecondaryBlock ? 1 : 0;
        }
        return 0;
    }
}
