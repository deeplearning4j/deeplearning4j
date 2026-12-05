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
import org.eclipse.deeplearning4j.llm.generation.SameDiffMemoryUtils;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.execution.ExecutionPhase;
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
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Before each composite replay, DSP zeroes the gap outputs that are not fully written, such as
 * the output of a matmul bound with a non-zero beta. Those targets belong to one segment: they sit
 * in its slot range and on its device. The plan used to cache the list collected by whichever composite
 * segment replayed first and reuse it for every other segment, so a later segment skipped its own
 * targets and zeroed the first segment's buffers instead. When the two segments run on different
 * devices, the first device's pointer reaches the second device's stream and the memset fails
 * with an invalid argument (SmolVLM decode: COMPOSITE_CUDA_ERROR phase=unit-entry on device 1).
 *
 * <p>Requires two CUDA devices; skipped otherwise.</p>
 */
@Slf4j
public class DspCompositePrezeroPerSegmentTest extends BaseND4JTest {

    /** One composite replay's prezero: the segment's slot range and its target count. */
    private static final Pattern PREZERO = Pattern.compile(
            "compositeReplay prezero seg=\\[([0-9]+)-([0-9]+)\\][^\"]*zeroTargets=([0-9]+)");
    private static final Pattern BLOCK_OUTPUT = Pattern.compile("(gate|up|act|down|biased|h)_([0-9]+)");

    @Override
    public DataType getDataType() {
        return DataType.FLOAT;
    }

    @Override
    public long getTimeoutMilliseconds() {
        return 10 * 60 * 1000L;
    }

    /**
     * The graph is a chain of gated MLP blocks, as in the mixed-precision test of
     * {@code DspMultiGpuShardingTest}: the gate x up product gives the compiling lane an
     * independent piece it may fold into an island, with the HALF-weight matmuls replaying
     * around it as live gaps — confirmed below from the plan's own per-segment replay-mode/
     * island/gap counts, never assumed from an op name. The first block on each device binds its
     * down projection with beta = 1: z = x.y + beta * z reads the output's own prior content, so
     * that slot is never fully-writing whatever its op declares (ADR-0131, argument-dependent
     * output reads) and its output is a prezero target of the gap it replays in. Device 0 runs
     * blocks 0-1 and device 1 runs blocks 2-3, so each device's composite segment owns one
     * target. With exactly one target, a stale entry takes the single cudaMemsetAsync path, which
     * rejects the other device's pointer as an invalid argument instead of faulting inside the
     * batch-memset kernel. A prezero that does not reach the target shows in the values as well:
     * the projection then adds what the previous replay left in its output.
     */
    @Test
    public void testGapPrezeroTargetsStayWithTheirSegmentAcrossDevices() {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "requires CUDA");
        int deviceCount = Nd4j.getAffinityManager().getNumberOfDevices();
        assumeTrue(deviceCount == 2, "requires two CUDA devices");
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        int hidden = 256;
        int[] blockWidths = {1024, 1024, 512, 512};
        int firstSecondaryBlock = 2;
        float bias = 0.125f;
        float chainScale = 0.5f;
        double outputReadingBeta = 1.0;
        int iterations = 12;
        int originalDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        int diagMask = nativeOps.dspDiagGetEnabledMask();
        SameDiff graph = null;
        INDArray x = null;
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            // MEMORY records each composite replay's prezero target count.
            DspDiagnostics.setCategories(diagMask | DspDiagnostics.MEMORY);
            DspDiagnostics.clear();
            Nd4j.getAffinityManager().setDeviceForCurrentThread(0);
            graph = SameDiff.create();
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);
            SDVariable h = graph.placeHolder("x", DataType.FLOAT, 1, hidden);
            for (int block = 0; block < blockWidths.length; block++) {
                int width = blockWidths[block];
                String output = block + 1 == blockWidths.length ? "out" : "h_" + block;
                // Every weight value is a power of two, so it is exact in HALF. With h = v
                // everywhere: gate = v, up = 2v, act = 2v^2, down = 2 * scale * v^2.
                SDVariable gate = graph.mmul("gate_" + block, h, graph.constant("gateWeight_" + block,
                        Nd4j.valueArrayOf(new long[]{hidden, width}, 1f / hidden, DataType.HALF)));
                SDVariable up = graph.mmul("up_" + block, h, graph.constant("upWeight_" + block,
                        Nd4j.valueArrayOf(new long[]{hidden, width}, 2f / hidden, DataType.HALF)));
                SDVariable act = gate.mul("act_" + block, up);
                SDVariable downWeight = graph.constant("downWeight_" + block,
                        Nd4j.valueArrayOf(new long[]{width, hidden}, layerScale(block) / width, DataType.HALF));
                // Over a zeroed output beta * z is zero, so the expected value is the same for
                // every block; only the output-reading blocks need the prezero to get there.
                SDVariable down = chainBlock(block, firstSecondaryBlock)
                        ? new Mmul(graph, act, downWeight, 1.0, outputReadingBeta, false, false)
                                .outputVariable().rename("down_" + block)
                        : graph.mmul("down_" + block, act, downWeight);
                SDVariable biasConstant = graph.constant("bias_" + block,
                        Nd4j.valueArrayOf(new long[]{1, hidden}, bias, DataType.FLOAT));
                if (chainBlock(block, firstSecondaryBlock)) {
                    h = down.add("biased_" + block, biasConstant).mul(output, graph.constant("scale_" + block,
                            Nd4j.valueArrayOf(new long[]{1, hidden}, chainScale, DataType.FLOAT)));
                } else {
                    h = down.add(output, biasConstant);
                }
            }
            String[] outputs = {"out"};
            DynamicShapePlan plan = graph.compileDynamicShapePlan(outputs);
            Set<Integer> devices = new HashSet<>();
            for (var slot : plan.getSlots()) {
                slot.setTargetDeviceId(blockDevice(slot.getOutputVarNames(), firstSecondaryBlock));
                devices.add(slot.getTargetDeviceId());
            }
            assertEquals(deviceCount, devices.size(), "every device must own a half of the blocks");
            graph.compileNativeDynamicShapePlan(outputs);

            x = Nd4j.create(DataType.FLOAT, 1, hidden);
            for (int iteration = 0; iteration < iterations; iteration++) {
                double expected = (4 + iteration % 8) / 32.0;
                x.assign(expected);
                for (int block = 0; block < blockWidths.length; block++) {
                    expected = 2 * layerScale(block) * expected * expected + bias;
                    if (chainBlock(block, firstSecondaryBlock)) expected *= chainScale;
                }
                try (INDArray got = runDsp(graph, x)) {
                    assertArrayEquals(new long[]{1, hidden}, got.shape());
                    for (float value : got.data().asFloat()) {
                        assertEquals(expected, value, 1e-3, "parity at iteration " + iteration);
                    }
                }
                assertEquals(0, nativeOps.lastErrorCode(), "native error at iteration " + iteration);
            }
            DspPlanAssertions.assertAllCapturableSegmentsReachedPhase(
                    graph, ExecutionPhase.REPLAYING, "gap prezero per segment");
            DspPlanAssertions.assertNoCaptureFailures(graph, "gap prezero per segment");
            assertTrue(DspPlanAssertions.getTotalGraphReplays(graph) > 0, "must exercise replay");

            int segments = nativeOps.getPlanSegmentCount(DspPlanAssertions.getPlanHandleForQuery(graph));
            int liveGapSegments = 0;
            String segmentStates = DspPlanAssertions.snapshotPlanState(graph);
            for (int segment = 0; segment < segments; segment++) {
                if (DspPlanAssertions.getSegmentReplayMode(graph, segment) == DspPlanAssertions.REPLAY_MODE_COMPOSITE
                        && DspPlanAssertions.getSegmentIslandUnitCount(graph, segment) > 0
                        && DspPlanAssertions.getSegmentGapUnitCount(graph, segment) > 0
                        && DspPlanAssertions.getSegmentReplayCount(graph, segment) > 0) {
                    liveGapSegments++;
                }
            }
            log.info("Gap prezero plan: {}", segmentStates);
            assertTrue(liveGapSegments >= deviceCount, "expected a composite island + gap replay per device, got "
                    + liveGapSegments + ": " + segmentStates);

            // Without a target in each device's segment the graph no longer covers the bug.
            Map<String, Integer> targetsBySegment = new TreeMap<>();
            Matcher prezero = PREZERO.matcher(DspDiagnostics.getJsonReport());
            while (prezero.find()) {
                targetsBySegment.put(prezero.group(1) + "-" + prezero.group(2), Integer.parseInt(prezero.group(3)));
            }
            long segmentsWithTargets = targetsBySegment.values().stream().filter(count -> count > 0).count();
            assertTrue(segmentsWithTargets >= deviceCount,
                    "each device's composite segment must zero its own output-reading gap matmul: "
                            + targetsBySegment);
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

    /** 0.5, 1, 2, 0.5: each block scales differently. */
    private static float layerScale(int block) {
        return (float) Math.pow(2, block % 3 - 1);
    }

    /** The first block on each device ends in the fused bias + scale chain. */
    private static boolean chainBlock(int block, int firstSecondaryBlock) {
        return block % firstSecondaryBlock == 0;
    }

    /** Blocks from {@code firstSecondaryBlock} on, and the output, run on device 1. */
    private static int blockDevice(String[] outputNames, int firstSecondaryBlock) {
        for (String name : outputNames) {
            if (name.equals("out")) return 1;
            Matcher block = BLOCK_OUTPUT.matcher(name);
            if (block.matches() && Integer.parseInt(block.group(2)) >= firstSecondaryBlock) return 1;
        }
        return 0;
    }
}
