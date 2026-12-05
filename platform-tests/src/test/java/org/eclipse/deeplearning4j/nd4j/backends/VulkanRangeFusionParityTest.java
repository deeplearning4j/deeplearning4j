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
package org.eclipse.deeplearning4j.nd4j.backends;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Vulkan range fusion (lowerVulkan1, finding B): a multi-member admitted range must record and
 * replay as exactly ONE Vulkan compute dispatch (VulkanSegmentRecorder::recordRange), never one
 * dispatch per member. Before this change every slot in a segment got its own pipeline/dispatch
 * regardless of how many ops the graph had; these cases would have reported
 * {@code num_dispatches == <member count>} on the old per-slot path.
 *
 * <p>Two shapes are covered, matching {@code kernelspec::planDispatchRange}'s only two admitted
 * range forms (RowDispatchRange.cpp): a pure chained-MAP (elementwise) range, and a REDUCE
 * producer followed by a MAP epilogue (planDispatchRange requires the producer to be member 0,
 * not the last member -- "a range ending in a reduction" in the sense that the reduction's
 * result is what the trailing elementwise step actually consumes).</p>
 *
 * <p>Correctness is checked against a pure-Java double-accumulating reference, independent of
 * SameDiff/DSP. Fusion-as-one-dispatch is checked from the native DSP diagnostics report
 * (num_dispatches), the same mechanism {@link VulkanMatmulShapesTest} uses to prove its one-op
 * cases are exactly one dispatch.</p>
 *
 * <p>Run from platform-tests (needs a Vulkan device and HAVE_MLIR=1):</p>
 * <pre>
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn -Ptest-vulkan -Dnd4j.dsp.graphExecutionMode=VULKAN -Dtest=VulkanRangeFusionParityTest test
 * </pre>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan range fusion: a fused multi-member range is one recorded dispatch")
public class VulkanRangeFusionParityTest {

    private static final String VULKAN_BINDINGS_CLASS = "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan";
    private static final int STEPS = 4;
    private static final float F32_ABS = 2.0e-3f;
    private static final float F32_REL = 2.0e-4f;

    private static NativeOps nativeOps;
    private static int selectedDeviceId;
    private static String selectedDeviceName;

    @BeforeAll
    static void setupVulkan() {
        assertNotNull(Nd4j.getBackend(), "The Vulkan test profile did not initialize an ND4J backend");
        NativeOps activeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertNotNull(activeOps, "The Vulkan test profile did not initialize NativeOps");
        assertEquals(VULKAN_BINDINGS_CLASS, activeOps.getClass().getName(),
                "VulkanRangeFusionParityTest must run through the Vulkan backend (-Ptest-vulkan)");
        nativeOps = MultiBackendNativeOpsHolder.getInstance().getOpsForDeviceType(DeviceType.VULKAN_GPU);
        assertSame(activeOps, nativeOps, "NativeOpsHolder and the multi-backend registry must share one Vulkan binding");

        VulkanTestDevices.Selection selection = VulkanTestDevices.select(nativeOps);
        assertNotNull(selection, "VulkanRangeFusionParityTest requires an enumerated Vulkan device");
        selectedDeviceId = selection.deviceId();
        selectedDeviceName = selection.deviceName();
        selection.activate();
        assertEquals("VULKAN", System.getProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE),
                "Run with -Dnd4j.dsp.graphExecutionMode=VULKAN");
        log.info("VulkanRangeFusionParityTest selected device[{}]='{}'", selectedDeviceId, selectedDeviceName);
    }

    @Test
    @DisplayName("fused elementwise range tanh(x) + y records and replays as one Vulkan dispatch")
    void fusedElementwiseRangeIsOneDispatch() {
        assertEquals(1, nativeOps.setDevice(selectedDeviceId), "setDevice must succeed");
        DspDiagnostics.clear();
        DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.GRAPH_REPLAY | DspDiagnostics.FALLBACK);
        final long[] shape = {37, 23};
        String diagnosticJson;
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, shape);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, shape);
            SDVariable t = sd.math().tanh("t", x);
            SDVariable out = t.add("out", y);
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setDspFallbackToAutoIfTritonUnavailable(false);
            sd.compileDynamicShapePlan(out.name()).assignDevices(
                    Collections.singletonMap(Nd4j.getAffinityManager().getDeviceForCurrentThread(), 1L));

            for (int step = 0; step < STEPS; step++) {
                float[] xv = values(step, 1, shape);
                float[] yv = values(step, 2, shape);
                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("x", Nd4j.create(xv, shape, DataType.FLOAT));
                feeds.put("y", Nd4j.create(yv, shape, DataType.FLOAT));
                INDArray result = sd.output(feeds, out.name()).get(out.name());
                float[] expected = tanhAddReference(xv, yv);
                assertClose(expected, result.dup('c').toFloatVector(), F32_ABS, F32_REL,
                        "tanh(x)+y step " + step);
            }

            assertEquals(1, sd.dsp().numSegments(), "a two-op elementwise chain must compile as one segment");
            DspPlanAssertions.assertFullyReplaying(sd, "fusedElementwiseRangeIsOneDispatch");
            DspPlanAssertions.assertAllSegmentsCompiledWith(sd, "Vulkan", "fusedElementwiseRangeIsOneDispatch");
            DspPlanAssertions.assertNoFallbacks(sd, "fusedElementwiseRangeIsOneDispatch");
            diagnosticJson = nativeOps.dspDiagGetJsonReport();
        } finally {
            scope.close();
        }

        assertNotNull(diagnosticJson, "Vulkan diagnostic report is null");
        assertTrue(diagnosticJson.contains("vulkan_backend CAPTURE_DONE"),
                () -> "no real Vulkan capture event:\n" + diagnosticJson);
        long dispatches = jsonLongMetric(diagnosticJson, "num_dispatches");
        assertEquals(1L, dispatches,
                () -> "tanh(x)+y (2 members) must fuse into exactly one Vulkan dispatch, not one per op:\n"
                        + diagnosticJson);
        log.info("fusedElementwiseRangeIsOneDispatch: PASS, num_dispatches={}", dispatches);
    }

    @Test
    @DisplayName("reduce-producer range sum(x, axis=1) * 2.0 records and replays as one Vulkan dispatch")
    void fusedReduceEpilogueRangeIsOneDispatch() {
        assertEquals(1, nativeOps.setDevice(selectedDeviceId), "setDevice must succeed");
        DspDiagnostics.clear();
        DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.GRAPH_REPLAY | DspDiagnostics.FALLBACK);
        final long[] shape = {29, 19};
        String diagnosticJson;
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, shape);
            SDVariable summed = sd.math().sum("summed", x, 1);
            SDVariable out = summed.mul("out", 2.0);
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setDspFallbackToAutoIfTritonUnavailable(false);
            sd.compileDynamicShapePlan(out.name()).assignDevices(
                    Collections.singletonMap(Nd4j.getAffinityManager().getDeviceForCurrentThread(), 1L));

            for (int step = 0; step < STEPS; step++) {
                float[] xv = values(step, 3, shape);
                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("x", Nd4j.create(xv, shape, DataType.FLOAT));
                INDArray result = sd.output(feeds, out.name()).get(out.name());
                float[] expected = sumAxis1TimesTwoReference(xv, shape);
                assertClose(expected, result.dup('c').toFloatVector(), F32_ABS, F32_REL,
                        "sum(x,1)*2 step " + step);
            }

            assertEquals(1, sd.dsp().numSegments(), "a reduce+scale chain must compile as one segment");
            DspPlanAssertions.assertFullyReplaying(sd, "fusedReduceEpilogueRangeIsOneDispatch");
            DspPlanAssertions.assertAllSegmentsCompiledWith(sd, "Vulkan", "fusedReduceEpilogueRangeIsOneDispatch");
            DspPlanAssertions.assertNoFallbacks(sd, "fusedReduceEpilogueRangeIsOneDispatch");
            diagnosticJson = nativeOps.dspDiagGetJsonReport();
        } finally {
            scope.close();
        }

        assertNotNull(diagnosticJson, "Vulkan diagnostic report is null");
        long dispatches = jsonLongMetric(diagnosticJson, "num_dispatches");
        assertEquals(1L, dispatches,
                () -> "sum(x,1)*2 (reduce producer + MAP epilogue, 2 members) must fuse into exactly one "
                        + "Vulkan dispatch, not one per op:\n" + diagnosticJson);
        log.info("fusedReduceEpilogueRangeIsOneDispatch: PASS, num_dispatches={}", dispatches);
    }

    @Test
    @DisplayName("a refused edge partitions the segment: tanh(x) alone, then sum(., axis=1) * 2.0 fused")
    void refusedEdgePartitionsSegmentIntoFusedRuns() {
        // tanh is a MAP over [rows, cols]; the reduction after it cannot chain onto a MAP
        // (planDispatchRange: every member after the first is a MAP over the first member's output
        // space), so the whole three-slot range is refused. The shared greedy partition
        // (laneDispatchRuns) must still fuse the reduce + scale tail into one program, recording
        // two dispatches -- the whole-or-per-slot recorder this replaces recorded three.
        assertEquals(1, nativeOps.setDevice(selectedDeviceId), "setDevice must succeed");
        DspDiagnostics.clear();
        DspDiagnostics.Scope scope = DspDiagnostics.scope(
                DspDiagnostics.GRAPH_REPLAY | DspDiagnostics.FALLBACK | DspDiagnostics.FUSION);
        final long[] shape = {31, 17};
        String diagnosticJson;
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, shape);
            SDVariable t = sd.math().tanh("t", x);
            SDVariable summed = sd.math().sum("summed", t, 1);
            SDVariable out = summed.mul("out", 2.0);
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setDspFallbackToAutoIfTritonUnavailable(false);
            sd.compileDynamicShapePlan(out.name()).assignDevices(
                    Collections.singletonMap(Nd4j.getAffinityManager().getDeviceForCurrentThread(), 1L));

            for (int step = 0; step < STEPS; step++) {
                float[] xv = values(step, 4, shape);
                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("x", Nd4j.create(xv, shape, DataType.FLOAT));
                INDArray result = sd.output(feeds, out.name()).get(out.name());
                float[] expected = tanhSumAxis1TimesTwoReference(xv, shape);
                assertClose(expected, result.dup('c').toFloatVector(), F32_ABS, F32_REL,
                        "sum(tanh(x),1)*2 step " + step);
            }

            assertEquals(1, sd.dsp().numSegments(),
                    "Vulkan admits slot by slot, so the three ops must stay one segment");
            DspPlanAssertions.assertFullyReplaying(sd, "refusedEdgePartitionsSegmentIntoFusedRuns");
            DspPlanAssertions.assertAllSegmentsCompiledWith(sd, "Vulkan", "refusedEdgePartitionsSegmentIntoFusedRuns");
            DspPlanAssertions.assertNoFallbacks(sd, "refusedEdgePartitionsSegmentIntoFusedRuns");
            diagnosticJson = nativeOps.dspDiagGetJsonReport();
        } finally {
            scope.close();
        }

        assertNotNull(diagnosticJson, "Vulkan diagnostic report is null");
        long dispatches = jsonLongMetric(diagnosticJson, "num_dispatches");
        assertEquals(2L, dispatches,
                () -> "tanh | sum*2 must record tanh alone plus ONE fused reduce+scale dispatch (2 total), not one "
                        + "dispatch per op:\n" + diagnosticJson);
        log.info("refusedEdgePartitionsSegmentIntoFusedRuns: PASS, num_dispatches={}", dispatches);
    }

    // ── inputs / references ──────────────────────────────────────────────────

    private static float[] values(int step, int operand, long[] shape) {
        long length = 1;
        for (long d : shape) length *= d;
        float[] out = new float[(int) length];
        long seed = step * 7919L + operand * 104729L;
        for (int i = 0; i < out.length; i++) {
            long mix = i * 1103L + seed + (i >>> 5) * 13L + (i % 7) * 389L;
            out[i] = (int) (Math.floorMod(mix, 65L) - 32L) / 64.0f;
        }
        return out;
    }

    private static float[] tanhAddReference(float[] x, float[] y) {
        float[] out = new float[x.length];
        for (int i = 0; i < x.length; i++) {
            out[i] = (float) (Math.tanh((double) x[i]) + (double) y[i]);
        }
        return out;
    }

    private static float[] sumAxis1TimesTwoReference(float[] x, long[] shape) {
        int rows = (int) shape[0];
        int cols = (int) shape[1];
        float[] out = new float[rows];
        for (int r = 0; r < rows; r++) {
            double acc = 0.0;
            for (int c = 0; c < cols; c++) acc += (double) x[r * cols + c];
            out[r] = (float) (acc * 2.0);
        }
        return out;
    }

    private static float[] tanhSumAxis1TimesTwoReference(float[] x, long[] shape) {
        int rows = (int) shape[0];
        int cols = (int) shape[1];
        float[] out = new float[rows];
        for (int r = 0; r < rows; r++) {
            double acc = 0.0;
            for (int c = 0; c < cols; c++) acc += Math.tanh((double) x[r * cols + c]);
            out[r] = (float) (acc * 2.0);
        }
        return out;
    }

    private static void assertClose(float[] expected, float[] actual, float abs, float rel, String context) {
        assertNotNull(actual, context + ": actual output is null");
        assertEquals(expected.length, actual.length, context + ": output length");
        for (int i = 0; i < expected.length; i++) {
            float difference = Math.abs(expected[i] - actual[i]);
            float allowed = abs + rel * Math.abs(expected[i]);
            if (!(difference <= allowed)) {
                fail(context + ": element[" + i + "] expected=" + expected[i] + " actual=" + actual[i]
                        + " difference=" + difference + " allowed=" + allowed);
            }
        }
    }

    private static long jsonLongMetric(String json, String key) {
        Matcher matcher = Pattern.compile("\"" + Pattern.quote(key) + "\"\\s*:\\s*([0-9]+)").matcher(json);
        assertTrue(matcher.find(), () -> "Missing Vulkan diagnostic metric '" + key + "':\n" + json);
        return Long.parseLong(matcher.group(1));
    }
}
