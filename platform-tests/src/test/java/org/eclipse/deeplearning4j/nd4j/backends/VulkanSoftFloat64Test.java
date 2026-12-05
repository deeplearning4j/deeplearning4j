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
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogConstruction;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.image.ResizeBilinear;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FloorDivOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.VulkanNativeOps;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Exact binary64 on a Vulkan device without {@code shaderFloat64} (ADR-0178 Phase 4a, VulkanSoftFloat64.cpp).
 *
 * <p>FLOAT32 programs whose expression nodes compute in DOUBLE -- bilinear resize's positions, weights and cascade
 * (ADR-0134) and floordiv's quotient -- used to be declined by the Vulkan lane on such a device and run as native
 * regions. The lane now admits them and VulkanSoftFloat64Pass computes every f64 value on integer words: the results
 * must equal, bit for bit, what the native contract computes in IEEE binary64 and rounds to FLOAT32. The expected
 * values are the NATIVE lane's own DOUBLE results (the reference lane, {@code evaluateOpOnReferenceLane}: the same op
 * evaluated by the native CPU contract on the same inputs), compared on raw float bits with every NaN equal to every
 * NaN. Each native result is in turn checked against an independent Java {@code double} reference (strict binary64,
 * round to nearest even, no contraction) written from the op definitions: {@code (float) Math.floor((double) x /
 * (double) y)} for floordiv and the double-precision scale / position / weight / cascade of ResizeTemplates.h's
 * bilinear stage for resize_bilinear.
 *
 * <p>Every case is a one-op SameDiff graph compiled into a DSP plan that must be compiled by the Vulkan backend with
 * no slot-by-slot or other fallback and must replay: a native-region run could not pass those assertions, so a
 * bit-exact result proves the soft-float kernel ran on the device.
 *
 * <p>The class runs where the logical device lacks shaderFloat64. A device that has it is made to lack it by the
 * Vulkan feature mask (VulkanConfig, read when a device context is created, so it cannot be set from inside the
 * JVM): start the JVM with
 * <pre>
 *   -D{@value #MASK_FLOAT64}=true
 * </pre>
 * and, to also exercise MLIR's wide-integer emulation of the i64 words (a device with neither shaderFloat64 nor
 * shaderInt64):
 * <pre>
 *   -D{@value #MASK_FLOAT64}=true -D{@value #MASK_INT64}=true
 * </pre>
 * When the property is passed the class never skips: a device that still reports shaderFloat64 (or shaderInt64 when
 * that mask is passed) fails the run, because the mask was not honored. Without it the class is skipped on an fp64
 * device (hardware f64 is not what it tests). Run from platform-tests:
 * <pre>
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn surefire:test -Ptest-vulkan -Dbackend.artifactId=nd4j-vulkan \
 *     -Dnd4j.environment.vulkanDisableShaderFloat64=true -Dtest=VulkanSoftFloat64Test
 * </pre>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@Isolated("Changes the native thread device")
@DisplayName("Vulkan soft-float binary64: DOUBLE nodes of FLOAT32 programs on a device without shaderFloat64")
public class VulkanSoftFloat64Test {

    private static final String MASK_FLOAT64 = ND4JSystemProperties.ENV_VULKAN_DISABLE_SHADER_FLOAT64;
    private static final String MASK_INT64 = ND4JSystemProperties.ENV_VULKAN_DISABLE_SHADER_INT64;
    private static final String VULKAN_BINDINGS_CLASS = "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan";
    private static final String OUTPUT = "out";
    /** Step 0 captures, later steps replay; the plan reaches REPLAYING on the fourth execution. */
    private static final int STEPS = 4;

    private static NativeOps nativeOps;
    private static int deviceId;

    @BeforeAll
    static void setupVulkan() {
        assertNotNull(Nd4j.getBackend(), "The Vulkan test profile did not initialize an ND4J backend");
        NativeOps activeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertNotNull(activeOps, "The Vulkan test profile did not initialize NativeOps");
        assertEquals(VULKAN_BINDINGS_CLASS, activeOps.getClass().getName(),
                "VulkanSoftFloat64Test must run through the Vulkan backend (-Ptest-vulkan)");
        nativeOps = MultiBackendNativeOpsHolder.getInstance().getOpsForDeviceType(DeviceType.VULKAN_GPU);
        assertSame(activeOps, nativeOps, "NativeOpsHolder and the multi-backend registry must share one Vulkan binding");
        VulkanTestDevices.Selection selection = VulkanTestDevices.select(nativeOps);
        assertNotNull(selection, "VulkanSoftFloat64Test requires an enumerated Vulkan device");
        deviceId = selection.deviceId();
        selection.activate();
        assertEquals("VULKAN", System.getProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE),
                "Run with -Dnd4j.dsp.graphExecutionMode=VULKAN");

        VulkanNativeOps vulkanOps = VulkanNativeOps.of(nativeOps);
        int fp64 = vulkanOps.vulkanIsFp64Supported(deviceId);
        if (fp64 != 0 && fp64 != 1) {
            fail("vulkanIsFp64Supported(" + deviceId + ") probe failed (returned " + fp64 + "): "
                    + nativeOps.lastErrorMessage());
        }
        if (Boolean.getBoolean(MASK_FLOAT64)) {
            assertEquals(0, fp64, selection + " still enables shaderFloat64 although -D" + MASK_FLOAT64
                    + "=true was passed: the feature mask was not honored before the device context was created");
        } else {
            assumeTrue(fp64 == 0, selection + " enables shaderFloat64, so DOUBLE nodes are hardware f64 here; mask it with -D"
                    + MASK_FLOAT64 + "=true to test the soft-float path");
        }
        int int64 = vulkanOps.vulkanIsInt64Supported(deviceId);
        if (Boolean.getBoolean(MASK_INT64)) {
            assertEquals(0, int64, selection + " still enables shaderInt64 although -D" + MASK_INT64
                    + "=true was passed: the feature mask was not honored before the device context was created");
        }
        log.info("VulkanSoftFloat64Test on {}: shaderFloat64=no, shaderInt64={} ({})", selection,
                int64 == 1 ? "yes" : "no",
                int64 == 1 ? "i64 words native" : "i64 words through the wide-integer emulation");
    }

    // ── floordiv: (float) floor((double) x / (double) y) ─────────────────────────────────────────────────────────

    @Test
    @DisplayName("floordiv FLOAT32 (DOUBLE quotient) is bit-exact: exact multiples, neighbours of them, specials")
    void floordivFloat32IsBitExact() throws Exception {
        List<float[]> pairs = new ArrayList<>();
        float[] bases = {0.1f, 0.3f, 3f, 7f, 0.15625f, 1.5f, 12345.678f, 1e-3f, 3.3333333f, 9e-6f, 4e5f, 6.25e-2f};
        for (float base : bases) {
            for (float signedBase : new float[]{base, -base}) {
                for (int k = 1; k <= 24; k++) {
                    float multiple = (float) (k * (double) signedBase);
                    pairs.add(new float[]{multiple, signedBase});
                    pairs.add(new float[]{Math.nextUp(multiple), signedBase});
                    pairs.add(new float[]{Math.nextDown(multiple), signedBase});
                    pairs.add(new float[]{-multiple, signedBase});
                }
            }
        }
        // exact multiples whose double quotient is an integer exactly: a sloppy divide floors to k - 1
        for (int divisor = 1; divisor <= 40; divisor++) {
            for (int k = 1; k <= 64; k += 3) {
                pairs.add(new float[]{(float) (k * divisor), (float) divisor});
                pairs.add(new float[]{(float) -(k * divisor), (float) divisor});
            }
        }
        pairs.add(new float[]{1f, 0.1f});
        pairs.add(new float[]{1e-45f, 3f});
        pairs.add(new float[]{-1e-45f, 3f});
        pairs.add(new float[]{1f, 1e-45f});
        pairs.add(new float[]{3e38f, 1e-38f});
        pairs.add(new float[]{-3e38f, 1e-38f});
        pairs.add(new float[]{1e-38f, 3e38f});
        pairs.add(new float[]{0f, 5f});
        pairs.add(new float[]{-0f, 5f});
        pairs.add(new float[]{1f, 0f});
        pairs.add(new float[]{-1f, 0f});
        pairs.add(new float[]{0f, 0f});
        pairs.add(new float[]{Float.POSITIVE_INFINITY, 2f});
        pairs.add(new float[]{2f, Float.POSITIVE_INFINITY});
        pairs.add(new float[]{Float.NaN, 2f});
        pairs.add(new float[]{Float.MAX_VALUE, 0.5f});

        final int n = pairs.size();
        float[] x = new float[n];
        float[] y = new float[n];
        float[] javaReference = new float[n];
        for (int i = 0; i < n; i++) {
            x[i] = pairs.get(i)[0];
            y[i] = pairs.get(i)[1];
            javaReference[i] = (float) Math.floor((double) x[i] / (double) y[i]);
        }

        // The native lane's DOUBLE result for the same inputs, itself held to the independent Java binary64 reference
        float[] nativeExpected = referenceLane("floordiv FLOAT32",
                new FloorDivOp(Nd4j.create(x, new long[]{n}, DataType.FLOAT), Nd4j.create(y, new long[]{n}, DataType.FLOAT)));
        assertBitExact("floordiv FLOAT32 native reference lane vs Java binary64", javaReference, nativeExpected, x, y);

        SameDiff sameDiff = SameDiff.create();
        try {
            sameDiff.placeHolder("x", DataType.FLOAT, n);
            sameDiff.placeHolder("y", DataType.FLOAT, n);
            sameDiff.math().floorDiv(OUTPUT, sameDiff.getVariable("x"), sameDiff.getVariable("y"));
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", Nd4j.create(x, new long[]{n}, DataType.FLOAT));
            inputs.put("y", Nd4j.create(y, new long[]{n}, DataType.FLOAT));
            float[] actual = execute("floordiv FLOAT32", sameDiff, inputs, null);
            assertBitExact("floordiv FLOAT32 soft-float vs native DOUBLE", nativeExpected, actual, x, y);
            assertBitExact("floordiv FLOAT32 soft-float vs Java binary64", javaReference, actual, x, y);
        } finally {
            sameDiff.close();
        }
    }

    // ── resize_bilinear: ResizeTemplates.h's DOUBLE scale / position / weight / cascade ──────────────────────────

    @Test
    @DisplayName("resize_bilinear FLOAT32 (DOUBLE positions, weights and cascade) is bit-exact: up / down, alignCorners, halfPixelCenters")
    void resizeBilinearFloat32IsBitExact() {
        long[][] sizes = {{5, 7, 9, 4}, {9, 7, 4, 3}, {6, 6, 11, 13}, {4, 9, 4, 5}};
        List<String> failures = new ArrayList<>();
        int cases = 0;
        for (long[] size : sizes) {
            for (int mode = 0; mode < 3; mode++) {
                cases++;
                boolean align = mode == 1;
                boolean half = mode == 2;
                String label = "resize_bilinear FLOAT32 " + size[0] + "x" + size[1] + " -> " + size[2] + "x" + size[3]
                        + (align ? " alignCorners" : "") + (half ? " halfPixelCenters" : "");
                try {
                    resizeCase(label, (int) size[0], (int) size[1], (int) size[2], (int) size[3], align, half);
                    log.info("{}: PASS", label);
                } catch (Throwable t) {
                    String message = t.getMessage() == null ? t.getClass().getSimpleName() : t.getMessage();
                    failures.add(label + ": " + (t instanceof AssertionError ? "" : t.getClass().getSimpleName() + ": ")
                            + message);
                    log.warn("{}: FAIL", label, t);
                }
            }
        }
        if (!failures.isEmpty()) {
            fail(failures.size() + " of " + cases + " cases failed:\n" + String.join("\n", failures));
        }
    }

    private void resizeCase(String label, int h, int w, int oh, int ow, boolean align, boolean half) throws Exception {
        final int b = 2;
        final int c = 3;
        float[] image = new float[b * h * w * c];
        for (int i = 0; i < image.length; i++) {
            // full-mantissa float32 values: nothing about them is exact in a short significand
            image[i] = (float) (Math.sin(0.731 * i) * 3.7 + Math.cos(1.37 * i) * 0.29);
        }
        float[] javaReference = resizeBilinear(image, b, h, w, c, oh, ow, align, half);
        // The native lane's DOUBLE result for the same image, itself held to the independent Java binary64 reference
        float[] expected = referenceLane(label,
                new ResizeBilinear(Nd4j.create(image, new long[]{b, h, w, c}, DataType.FLOAT), oh, ow, align, half));
        assertBitExact(label + " native reference lane vs Java binary64", javaReference, expected, image, null);

        SameDiff sameDiff = SameDiff.create();
        try {
            SDVariable input = sameDiff.placeHolder("image", DataType.FLOAT, b, h, w, c);
            NamedOp op = new NamedOp("resize_bilinear", DataType.FLOAT, sameDiff, input);
            op.addIArgument(new long[]{oh, ow});
            op.addBArgument(new boolean[]{align, half});
            SDVariable[] outputs = op.outputVariables();
            assertEquals(1, outputs.length, label + ": graph output count");
            sameDiff.updateVariableNameAndReference(outputs[0], OUTPUT);
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("image", Nd4j.create(image, new long[]{b, h, w, c}, DataType.FLOAT));
            float[] actual = execute(label, sameDiff, inputs, "resize_bilinear");
            assertEquals(expected.length, actual.length, label + ": output length");
            assertBitExact(label + " soft-float vs native DOUBLE", expected, actual, image, null);
            assertBitExact(label + " soft-float vs Java binary64", javaReference, actual, image, null);
        } finally {
            sameDiff.close();
        }
    }

    /**
     * ResizeTemplates.h emitResizeStage's bilinear contract: scales, positions, floor/ceil, weights and the
     * separately rounded cascade all in double (ADR-0134), the result rounded to float.
     */
    private static float[] resizeBilinear(float[] in, int b, int h, int w, int c, int oh, int ow, boolean align,
                                          boolean half) {
        float[] out = new float[b * oh * ow * c];
        if (h == oh && w == ow) {
            return in.clone();
        }
        double scaleY = (align && oh > 1) ? (h - 1) / (double) (oh - 1) : h / (double) oh;
        double scaleX = (align && ow > 1) ? (w - 1) / (double) (ow - 1) : w / (double) ow;
        for (int bi = 0; bi < b; bi++) {
            for (int y = 0; y < oh; y++) {
                double fy = half ? (y + 0.5) * scaleY - 0.5 : y * scaleY;
                double floorY = Math.floor(fy);
                int y0 = (int) Math.max((long) floorY, 0L);
                int y1 = (int) Math.min((long) Math.ceil(fy), h - 1);
                double yl = fy - floorY;
                for (int x = 0; x < ow; x++) {
                    double fx = half ? (x + 0.5) * scaleX - 0.5 : x * scaleX;
                    double floorX = Math.floor(fx);
                    int x0 = (int) Math.max((long) floorX, 0L);
                    int x1 = (int) Math.min((long) Math.ceil(fx), w - 1);
                    double xl = fx - floorX;
                    for (int ci = 0; ci < c; ci++) {
                        double tl = in[((bi * h + y0) * w + x0) * c + ci];
                        double tr = in[((bi * h + y0) * w + x1) * c + ci];
                        double bl = in[((bi * h + y1) * w + x0) * c + ci];
                        double br = in[((bi * h + y1) * w + x1) * c + ci];
                        double top = tl + (tr - tl) * xl;
                        double bottom = bl + (br - bl) * xl;
                        double value = top + (bottom - top) * yl;
                        out[((bi * oh + y) * ow + x) * c + ci] = (float) value;
                    }
                }
            }
        }
        return out;
    }

    // ── execution and comparison ─────────────────────────────────────────────────────────────────────────────────

    /**
     * The native lane's result for {@code op}: the op evaluated by the native reference lane (the CPU contract, DOUBLE
     * expression nodes in IEEE binary64) on the op's own inputs, with outputs allocated by the op's shape function.
     */
    private static float[] referenceLane(String label, CustomOp op) throws Exception {
        try (OpContext context = KernelCatalogConstruction.eagerContextWithOutputs(op)) {
            assertEquals("", Nd4j.getNativeOps().evaluateOpOnReferenceLane(null, op.opHash(), context.contextPointer()),
                    label + ": native reference lane");
            INDArray result = context.getOutputArrays().get(0);
            assertEquals(DataType.FLOAT, result.dataType(), label + ": native reference output dtype");
            return result.dup('c').data().asFloat();
        }
    }

    /**
     * Compiles the graph into a DSP plan, runs {@link #STEPS} steps (capture, then replay) and returns the last
     * output. The plan must have been compiled by the Vulkan backend, replay fully and fall back nowhere.
     */
    private float[] execute(String label, SameDiff sameDiff, Map<String, INDArray> inputs, String expectedOp) {
        assertEquals(1, nativeOps.setDevice(deviceId), label + ": setDevice must succeed: " + nativeOps.lastErrorMessage());
        DspDiagnostics.clear();
        DspDiagnostics.Scope replayEvents = DspDiagnostics.scope(DspDiagnostics.GRAPH_REPLAY | DspDiagnostics.FALLBACK);
        String diagnosticJson;
        float[] last = null;
        try {
            sameDiff.getSessions().clear();
            sameDiff.setDspAutoCompileEnabled(true);
            sameDiff.setDspNativeAutoCompileEnabled(true);
            sameDiff.setDspFallbackToAutoIfTritonUnavailable(false);
            sameDiff.compileDynamicShapePlan(new String[]{OUTPUT}).assignDevices(Collections.singletonMap(
                    Nd4j.getAffinityManager().getDeviceForCurrentThread(), 1L));
            for (int step = 0; step < STEPS; step++) {
                Map<String, INDArray> results = sameDiff.output(inputs, OUTPUT);
                INDArray result = results.get(OUTPUT);
                assertNotNull(result, label + ": no output at step " + step);
                assertEquals(DataType.FLOAT, result.dataType(), label + ": output dtype at step " + step);
                last = result.dup('c').data().asFloat();
            }
            assertEquals(1, sameDiff.dsp().numSegments(), label + ": a one-op graph must compile as exactly one segment");
            if (expectedOp != null) {
                DspPlanAssertions.assertOpPresentInPlan(sameDiff, expectedOp, label);
            }
            DspPlanAssertions.assertFullyReplaying(sameDiff, label);
            assertTrue(DspPlanAssertions.getTotalGraphReplays(sameDiff) > 0, label + ": no graph replay was recorded");
            DspPlanAssertions.assertAllSegmentsCompiledWith(sameDiff, "Vulkan", label);
            DspPlanAssertions.assertNoSlotBySlotFallback(sameDiff, label);
            DspPlanAssertions.assertNoFallbacks(sameDiff, label);
            diagnosticJson = nativeOps.dspDiagGetJsonReport();
        } finally {
            replayEvents.close();
        }
        assertNotNull(diagnosticJson, label + ": Vulkan diagnostic report is null");
        assertTrue(diagnosticJson.contains("vulkan_backend CAPTURE_DONE"),
                () -> label + ": no real Vulkan capture event (a native-region run does not prove the soft-float kernel):\n"
                        + diagnosticJson);
        assertTrue(diagnosticJson.contains("vulkan_backend REPLAY_DONE"),
                () -> label + ": no real Vulkan replay event:\n" + diagnosticJson);
        return last;
    }

    /** Raw-bit equality; every NaN equals every NaN. {@code a} and {@code b} (b may be null) name the failing inputs. */
    private static void assertBitExact(String label, float[] expected, float[] actual, float[] a, float[] b) {
        assertEquals(expected.length, actual.length, label + ": output length");
        StringBuilder mismatches = new StringBuilder();
        int count = 0;
        for (int i = 0; i < expected.length; i++) {
            boolean bothNaN = Float.isNaN(expected[i]) && Float.isNaN(actual[i]);
            if (!bothNaN && Float.floatToRawIntBits(expected[i]) != Float.floatToRawIntBits(actual[i])) {
                if (count < 24) {
                    mismatches.append("\n  element[").append(i).append("]");
                    if (b != null && a.length == expected.length) {
                        mismatches.append(" x=").append(a[i]).append(" y=").append(b[i]);
                    }
                    mismatches.append(" expected=").append(expected[i]).append(" (0x")
                            .append(Integer.toHexString(Float.floatToRawIntBits(expected[i]))).append(") actual=")
                            .append(actual[i]).append(" (0x")
                            .append(Integer.toHexString(Float.floatToRawIntBits(actual[i]))).append(")");
                }
                count++;
            }
        }
        if (count != 0) {
            fail(label + ": " + count + " of " + expected.length + " elements are not bit-identical to the binary64 reference"
                    + mismatches);
        }
    }

    /** Graph facade for a registered native op by name with one output of a fixed dtype. */
    private static final class NamedOp extends DynamicCustomOp {
        private final DataType outputType;

        private NamedOp(String opName, DataType outputType, SameDiff sameDiff, SDVariable... inputs) {
            super(opName);
            this.outputType = outputType;
            setSameDiff(sameDiff);
            setInstanceId();
            sameDiff.addArgsFor(inputs, this);
        }

        @Override
        public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
            return Collections.singletonList(outputType);
        }

        @Override
        public int getNumOutputs() {
            return 1;
        }
    }
}
