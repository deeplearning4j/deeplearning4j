/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.backends;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.DspPlanCompilation;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.TimeUnit;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.LinkedHashSet;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Production artifact observations must never be inferred from admission or queue submission. */
@Tag(TagNames.VULKAN)
class VulkanProductionEvidenceTest {
    private static NativeOps ops;
    private static int selectedDevice;

    @BeforeAll
    static void requireVulkan() {
        ops = MultiBackendNativeOpsHolder.getInstance().getOpsForDeviceType(DeviceType.VULKAN_GPU);
        assertNotNull(ops, "Requires the nd4j-vulkan backend");
        assertSame(ops, NativeOpsHolder.getInstance().getDeviceNativeOps());
        VulkanTestDevices.Selection device = VulkanTestDevices.select(ops);
        assertNotNull(device, "Requires an actual Vulkan device");
        selectedDevice = device.activate();
    }

    @Test
    void failedDeferredSubmitWithoutDeviceLossCannotAttestExecutionAndRealRetryCan() throws Exception {
        // Separate native process: cumulative JVM observations cannot supply
        // another test's EXECUTED bit. This gate never compiles code itself.
        Path executable = Path.of(System.getProperty("nd4j.vulkan.submissionEvidenceProbe",
                "target/native-tests/vulkan_submission_completion")).toAbsolutePath();
        assertTrue(Files.isRegularFile(executable) && Files.isExecutable(executable),
                "Requires the fresh Vulkan-linked native regression executable built from "
                        + "src/test/resources/dsp/vulkan_submission_completion.cpp: " + executable);
        Path output = Files.createTempFile("vulkan-original-submission-evidence-", ".log");
        Process child = new ProcessBuilder(executable.toString(), Integer.toString(selectedDevice))
                .redirectErrorStream(true).redirectOutput(output.toFile()).start();
        try {
            assertTrue(child.waitFor(120, TimeUnit.SECONDS), "Native evidence regression timed out: " + output);
            String transcript = Files.readString(output);
            assertEquals(0, child.exitValue(), transcript);
            assertTrue(transcript.contains("PASS original_rejected_cleanup_no_executed=1 "
                    + "later_marker_no_executed=1 actual_retry_executed=1 device_lost=0"), transcript);
        } finally {
            if (child.isAlive()) {
                child.destroyForcibly();
                child.waitFor(10, TimeUnit.SECONDS);
            }
        }
    }

    @Test
    void successfulCompilationExecutionAndReuseShareExactArtifactAndSignature() {
        boolean previous = InferenceSession.isDynamicShapePlanEnabled();
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            Set<String> artifacts = runStrictMatmul();
            Map<String, String[]> first = matmulEvidence(artifacts);
            assertFalse(first.isEmpty(), "Strict Vulkan execution produced no actual matmul artifact evidence");
            for (String[] fields : first.values()) {
                assertEquals("1", fields[6], "A successful native pipeline must publish COMPILED");
                assertEquals("1", fields[7], "Readback-completed replay must publish EXECUTED");
                assertEquals("F32,F32", fields[9], "Evidence must retain both actual input storage dtypes");
                assertEquals("F32", fields[10]);
                assertEquals("F32", fields[11], "Computation is distinct from the storage signature");
                assertTrue(fields[12].matches("vulkan-program:[0-9a-f]{64}"), fields[12]);
            }
            // Independent command-buffer owner; same centrally described program,
            // shapes and types. Cache contents and execution lifecycle remain intact.
            assertEquals(artifacts, runStrictMatmul(), "Independent owners must resolve the same device artifacts");
            Map<String, String[]> reused = matmulEvidence(artifacts);
            for (String artifact : first.keySet()) {
                assertTrue(reused.containsKey(artifact), "Reuse changed the successful device artifact identity");
                assertEquals("1", reused.get(artifact)[8], "A real resident/disk artifact hit must publish CACHE_REUSED");
                assertEquals("1", reused.get(artifact)[7], "Reuse alone must not replace actual execution evidence");
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previous);
        }
    }

    private static Set<String> runStrictMatmul() {
        try (SameDiff graph = SameDiff.create();
             INDArray left = Nd4j.create(DataType.FLOAT, 3, 7);
             INDArray right = Nd4j.create(DataType.FLOAT, 7, 11)) {
            for (int i = 0; i < 21; ++i) left.putScalar(i, (i - 9) / 16.0);
            for (int i = 0; i < 77; ++i) right.putScalar(i, ((i % 13) - 6) / 8.0);
            SDVariable a = graph.placeHolder("a", DataType.FLOAT, 3, 7);
            SDVariable b = graph.placeHolder("b", DataType.FLOAT, 7, 11);
            new Mmul(graph, a, b).outputVariable().rename("product");
            graph.setDspAutoCompileEnabled(true);
            graph.setDspNativeAutoCompileEnabled(true);
            graph.setDspFallbackToAutoIfTritonUnavailable(false);
            Map<String, INDArray> feeds = new LinkedHashMap<>();
            feeds.put("a", left);
            feeds.put("b", right);
            graph.output(feeds, "product");
            DspHandle handle = graph.dsp();
            DspPlanCompilation.requireCompiled(handle, "Vulkan production evidence");
            INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> graph.output(feeds, "product").get("product"), "VULKAN");
            // Advance past SHAPES_FROZEN into sealed REPLAYING (matching the 4-step DSP lifecycle).
            for (int extra = 0; extra < 4 && handle.lifecycleSnapshot().getPlanPhase() != PlanPhase.REPLAYING; extra++) {
                actual = graph.output(feeds, "product").get("product");
            }
            // Exact dyadic operands: independent double accumulation, no shared
            // emitter/reference implementation or category-count substitute.
            for (int m = 0; m < 3; ++m) {
                for (int n = 0; n < 11; ++n) {
                    double expected = 0;
                    for (int k = 0; k < 7; ++k)
                        expected += left.getDouble(m, k) * right.getDouble(k, n);
                    assertEquals(expected, actual.getDouble(m, n), 0.0);
                }
            }
            DspPlanAssertions.assertFullyReplaying(graph, "Vulkan artifact evidence");
            DspPlanAssertions.assertAllSegmentsCompiledWith(graph, "Vulkan", "Vulkan artifact evidence");
            DspPlanAssertions.assertNoSlotBySlotFallback(graph, "Vulkan artifact evidence");
            DspPlanAssertions.assertNoFallbacks(graph, "Vulkan artifact evidence");
            Set<String> artifacts = new LinkedHashSet<>();
            Pattern artifactPattern = Pattern.compile("artifact=(vulkan-program:[0-9a-f]{64})");
            for (int segment = 0; segment < handle.numSegments(); ++segment) {
                Matcher match = artifactPattern.matcher(handle.segmentCompilationAudit(segment));
                while (match.find()) artifacts.add(match.group(1));
            }
            assertFalse(artifacts.isEmpty(), "Compilation audit must name THIS graph's successful artifact, not prior tests");
            return artifacts;
        }
    }

    private static Map<String, String[]> matmulEvidence(Set<String> artifacts) {
        Map<String, String[]> result = new LinkedHashMap<>();
        String report = ops.kernelSpecObservedCoverageReport();
        for (String line : report.split("\n")) {
            if (!line.startsWith("COVERAGE_OBSERVED vulkan declarable/matmul F32 ")) continue;
            String[] fields = line.split(" ");
            assertTrue(fields.length >= 13, "Incomplete observed artifact record: " + line);
            // GENERATED without an artifact is a separate, legal source-only
            // observation. It cannot satisfy any compiled/executed assertion.
            if (artifacts.contains(fields[12])) result.put(fields[12], fields);
        }
        assertEquals(artifacts, result.keySet(), "Every audited artifact requires its own exact production evidence");
        return result;
    }
}
