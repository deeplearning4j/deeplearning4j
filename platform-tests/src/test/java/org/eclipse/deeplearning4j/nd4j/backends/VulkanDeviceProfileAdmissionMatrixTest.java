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

import org.bytedeco.javacpp.ShortPointer;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.indexaccum.FirstIndex;
import org.nd4j.linalg.api.ops.impl.indexaccum.LastIndex;
import org.nd4j.linalg.api.ops.impl.reduce.longer.MatchCondition;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.conditions.Conditions;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.VulkanNativeOps;

import java.util.Map;
import java.util.function.IntConsumer;
import java.util.function.IntPredicate;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Admission-decision correctness for the capability facts {@code vulkanDeviceProfile}
 * (VulkanDeviceContext.cpp) threads into {@code kernelspec::DeviceProfile}: FP64, INT64 and the
 * HALF&lt;-&gt;FLOAT32 float-controls conversion leg.
 *
 * <p>There is no synthetic-{@code DeviceProfile} JNI injection point (one is not added here: every
 * existing probe this suite needs -- {@code vulkanIsFp64Supported}, {@code vulkanIsInt64Supported} --
 * already reads the live {@code VulkanDeviceCaps} queried from the real physical device, which is the
 * one fact source {@code vulkanDeviceProfile} itself derives from; a second, JNI-constructed
 * {@code DeviceProfile} would just be a duplicate of that derivation with its own chance to disagree).
 * Mali/Adreno/MoltenVK-shaped coverage instead comes from two directions that both exercise the exact
 * same admission code the real sample classes rely on:
 *
 * <ul>
 *   <li>the offline samples {@code DeviceProfile.cpp}'s {@code canonicalProfiles(kEngineVulkan)}
 *       registers ("vulkan:mali", "vulkan:adreno", "vulkan:moltenvk": no FP64, no INT64) are pure data
 *       the existing native coverage census (KernelLaneCoverage.cpp, KernelSpecConsistency.cpp) already
 *       walks -- this suite does not re-implement that census;</li>
 *   <li>the {@code -Dnd4j.environment.vulkanDisableShaderFloat64}/{@code vulkanDisableShaderInt64}
 *       feature masks (VulkanConfig, read once when a device's {@code VulkanDeviceContext} is created)
 *       force a desktop device's logical device to be created exactly as if it were one of those mobile/
 *       portability-subset devices, so the FP64/INT64-absent code paths get exercised, and verified for
 *       correctness, on real hardware instead of only on paper.</li>
 * </ul>
 *
 * <p>A device without shaderInt64 is legalized, never declined. The Vulkan engine declares
 * {@code TypeLegalization::INT64_WORD_PAIR} (VulkanOpLowerings.cpp's ensureVulkanKernelLaneMetadata), so the INT64 and
 * UINT64 rows admit, and the pipeline lowers every 64-bit integer operation to exact 32-bit word-pair arithmetic
 * ({@code VulkanWideIntegerPass}, VulkanSoftFloat64.cpp: add, subtract, multiply and multiply-extended, signed and
 * unsigned division and remainder, shifts, comparisons, and integer-float conversions with a single rounding on the way
 * to FLOAT32). The INT64 cases below therefore assert the true 64-bit result, never a truncated one and never a skipped
 * row; an extent past INT32 uses the word pair as well. The census side -- the 13 rows whose position registers are
 * 64-bit admit on the mali, adreno and moltenvk profiles -- is {@code KernelSpecLaneTableCoherenceTest}.
 *
 * <p>Run the masked cases with (devices that already lack the feature need no flag):
 * <pre>
 *   -Dnd4j.environment.vulkanDisableShaderFloat64=true -Dnd4j.environment.vulkanDisableShaderInt64=true
 * </pre>
 */
@Tag(TagNames.VULKAN)
@Isolated("Changes the native thread device")
@DisplayName("Vulkan DeviceProfile admission: FP64/INT64 rows and the HALF<->FLOAT32 leg")
public class VulkanDeviceProfileAdmissionMatrixTest {

    private static final String VULKAN_BINDINGS_CLASS = "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan";

    private static NativeOps nativeOps;
    private static VulkanNativeOps vulkanOps;

    @BeforeAll
    static void setupVulkan() {
        assertNotNull(Nd4j.getBackend(), "The Vulkan test profile did not initialize an ND4J backend");
        NativeOps activeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertNotNull(activeOps, "The Vulkan test profile did not initialize NativeOps");
        assertEquals(VULKAN_BINDINGS_CLASS, activeOps.getClass().getName(),
                "Run this test through the Vulkan backend (-Ptest-vulkan)");
        nativeOps = MultiBackendNativeOpsHolder.getInstance().getOpsForDeviceType(DeviceType.VULKAN_GPU);
        assertSame(activeOps, nativeOps, "NativeOpsHolder and the multi-backend registry must share one Vulkan binding");
        vulkanOps = VulkanNativeOps.of(nativeOps);
        assertEquals("VULKAN", System.getProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE),
                "Run with -Dnd4j.dsp.graphExecutionMode=VULKAN");
    }

    // ── FP64 row: DOUBLE storage/compute needs shaderFloat64 AND shaderInt64 ──────────────────────

    /**
     * A sum that is exact in DOUBLE's 52-bit mantissa but would lose both added bits if admission ever
     * let DOUBLE data pass through FLOAT32 math (24-bit mantissa) on a device admission declares FP64-
     * absent for: {@code a[i]} already rounds to an integer in FLOAT32, and {@code b[i]} is far below
     * FLOAT32's ULP at that magnitude, so a FLOAT32 substitution collapses the sum to {@code a[i]}
     * rounded, not {@code a[i] + b[i]}.
     */
    @Test
    @DisplayName("DOUBLE add stays double-precision-exact on devices without shaderFloat64/shaderInt64")
    void doublePrecisionStaysExactWhenFp64RowIsDeclined() {
        double[] a = {1.0 + 0x1p-40, 5.0 + 0x1p-40, -3.0 + 0x1p-40};
        double[] b = {0x1p-40, 0x1p-40, -0x1p-40};
        double[] expected = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            expected[i] = a[i] + b[i];
            // Sanity: the chosen magnitudes must actually be lossy if rounded through FLOAT32, or this
            // case would not distinguish a correct DOUBLE admission from a silent FLOAT32 substitution.
            assertTrue((float) a[i] + (float) b[i] != expected[i],
                    "test data element " + i + " must be FLOAT32-lossy to prove DOUBLE math ran");
        }
        forEachFp64RowDevice(device -> {
            try (INDArray ia = Nd4j.createFromArray(a.clone());
                 INDArray ib = Nd4j.createFromArray(b.clone());
                 SameDiff sd = SameDiff.create()) {
                sd.placeHolder("a", DataType.DOUBLE, a.length);
                sd.placeHolder("b", DataType.DOUBLE, a.length);
                sd.getVariable("a").add("out", sd.getVariable("b"));
                INDArray actual = sd.output(Map.of("a", ia, "b", ib), "out").get("out");
                assertEquals(DataType.DOUBLE, actual.dataType(), "device " + device + ": output type");
                for (int i = 0; i < expected.length; i++) {
                    assertEquals(Double.doubleToRawLongBits(expected[i]), Double.doubleToRawLongBits(actual.getDouble(i)),
                            "device " + device + " element " + i + ": expected " + expected[i]
                                    + " bit-exact (FP64 row admission must not narrow to FLOAT32)");
                }
            }
        });
    }

    // ── INT64 row: 64-bit integer storage/compute needs shaderInt64 or the engine's word pair ─────

    /**
     * A sum whose magnitude exceeds {@code int} range: a device whose INT64 row falls back to 32-bit
     * arithmetic anywhere in the path wraps instead of producing the true 64-bit sum.
     */
    @Test
    @DisplayName("INT64 add stays 64-bit-exact on devices without shaderInt64")
    void int64PrecisionStaysExactWhenInt64IsLegalizedByTheWordPair() {
        long[] a = {(1L << 40) + 3L, -(1L << 41) - 7L, (1L << 50)};
        long[] b = {(1L << 40) + 5L, -(1L << 41) - 11L, 1L};
        long[] expected = new long[a.length];
        for (int i = 0; i < a.length; i++) {
            expected[i] = a[i] + b[i];
            assertTrue((int) a[i] + (int) b[i] != (int) expected[i] || expected[i] != (int) expected[i],
                    "test data element " + i + " must exceed int range to prove 64-bit math ran");
        }
        forEachInt64RowDevice(device -> {
            try (INDArray ia = Nd4j.createFromArray(a.clone());
                 INDArray ib = Nd4j.createFromArray(b.clone());
                 SameDiff sd = SameDiff.create()) {
                sd.placeHolder("a", DataType.LONG, a.length);
                sd.placeHolder("b", DataType.LONG, a.length);
                sd.getVariable("a").add("out", sd.getVariable("b"));
                INDArray actual = sd.output(Map.of("a", ia, "b", ib), "out").get("out");
                assertEquals(DataType.LONG, actual.dataType(), "device " + device + ": output type");
                for (int i = 0; i < expected.length; i++) {
                    assertEquals(expected[i], actual.getLong(i),
                            "device " + device + " element " + i + ": INT64 row admission must not narrow to 32 bits");
                }
            }
        });
    }

    /**
     * Products past 32 bits: the low word of each product is a 32-bit multiply, the high word needs the carries of the
     * partial products (the word pair's multiply-extended). A multiply that keeps 32 bits wraps; every product here
     * exceeds {@code int} range and fits {@code long}.
     */
    @Test
    @DisplayName("INT64 multiply is the exact 64-bit product on devices without shaderInt64")
    void int64MultiplyIsExactWithoutShaderInt64() {
        long[] a = {(1L << 33) + 7L, -(1L << 35) - 3L, 123456789L, (1L << 31) + 1L, -1L, 0x7FFFFFFFL};
        long[] b = {(1L << 20) + 3L, (1L << 20) + 5L, 987654321L, (1L << 31) + 1L, 0x123456789L, -0x7FFFFFFFL};
        long[] expected = new long[a.length];
        for (int i = 0; i < a.length; i++) {
            expected[i] = a[i] * b[i];
            assertTrue(expected[i] != (int) expected[i],
                    "test data element " + i + " must exceed int range to prove 64-bit math ran");
        }
        forEachInt64RowDevice(device -> {
            try (INDArray ia = Nd4j.createFromArray(a.clone());
                 INDArray ib = Nd4j.createFromArray(b.clone());
                 SameDiff sd = SameDiff.create()) {
                sd.placeHolder("a", DataType.LONG, a.length);
                sd.placeHolder("b", DataType.LONG, a.length);
                sd.getVariable("a").mul("out", sd.getVariable("b"));
                INDArray actual = sd.output(Map.of("a", ia, "b", ib), "out").get("out");
                assertLongs(device, "multiply", expected, actual);
            }
        });
    }

    /**
     * Quotients of 64-bit operands, the case a 32-bit divide cannot answer: the lowering divides the word pair
     * (normalization shift, then restoring division over the words, with the quotient sign applied after). Every
     * negative case divides exactly, so truncation toward zero and flooring agree on it; the positive cases do not
     * divide exactly.
     */
    @Test
    @DisplayName("INT64 divide is the exact 64-bit quotient on devices without shaderInt64")
    void int64DivideIsExactWithoutShaderInt64() {
        long[] a = {(1L << 40) + 12345L, 0x123456789ABCDEFL, Long.MAX_VALUE, 100000000000L, 7L, -(1L << 40), 1L << 45,
                -(123456789L * 98765L)};
        long[] b = {(1L << 20) + 3L, 0x1234567L, 3L, 10000000001L, 1L << 35, 1L << 20, -(1L << 12), -98765L};
        long[] expected = new long[a.length];
        for (int i = 0; i < a.length; i++) {
            expected[i] = a[i] / b[i];
        }
        forEachInt64RowDevice(device -> {
            try (INDArray ia = Nd4j.createFromArray(a.clone());
                 INDArray ib = Nd4j.createFromArray(b.clone());
                 SameDiff sd = SameDiff.create()) {
                sd.placeHolder("a", DataType.LONG, a.length);
                sd.placeHolder("b", DataType.LONG, a.length);
                sd.getVariable("a").div("out", sd.getVariable("b"));
                INDArray actual = sd.output(Map.of("a", ia, "b", ib), "out").get("out");
                assertLongs(device, "divide", expected, actual);
            }
        });
    }

    /**
     * INT64 -> FLOAT32 rounds once, to nearest even, from the whole 64-bit value. None of these values is a rounding
     * tie or sits within a binary64 ULP of one, so a conversion through DOUBLE rounds exactly as a direct one does; a
     * conversion that drops the high word does not.
     */
    @Test
    @DisplayName("INT64 -> FLOAT32 conversion rounds the full 64-bit value on devices without shaderInt64")
    void int64ToFloatConversionRoundsTheFullValueWithoutShaderInt64() {
        long[] values = {0L, 1L, -1L, 123456789012L, (1L << 40) + 12345L, -(1L << 45) - 77L, (1L << 52) + 3L,
                Long.MAX_VALUE, Long.MIN_VALUE, -(1L << 62)};
        forEachInt64RowDevice(device -> {
            try (INDArray input = Nd4j.createFromArray(values.clone());
                 SameDiff sd = SameDiff.create()) {
                sd.placeHolder("input", DataType.LONG, values.length).castTo("output", DataType.FLOAT);
                INDArray actual = sd.output(Map.of("input", input), "output").get("output");
                assertEquals(DataType.FLOAT, actual.dataType(), "device " + device + ": output type");
                for (int i = 0; i < values.length; i++) {
                    assertEquals(Float.floatToRawIntBits((float) values[i]), Float.floatToRawIntBits(actual.getFloat(i)),
                            "device " + device + " element " + i + ": (float) " + values[i]);
                }
            }
        });
    }

    /**
     * The rows whose lowering holds 64-bit position registers (TensorOp::POSITIONS): the index reductions return LONG
     * positions, the count rows return LONG tallies. They build on a device without shaderInt64 through the word pair
     * and answer what native answers (KernelSpecLaneTableCoherenceTest proves they admit on the mobile profiles).
     */
    @Test
    @DisplayName("Index reductions and long-valued counts run on devices without shaderInt64")
    void positionRowsRunWithoutShaderInt64() {
        final int rows = 3;
        final int cols = 37;
        float[] permutation = new float[rows * cols];
        float[] sparse = new float[rows * cols];
        long[] argmax = new long[rows];
        long[] argmin = new long[rows];
        long[] nonZero = new long[rows];
        long[] zero = new long[rows];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                // 11 is coprime with 37: each row is a permutation of 0..36, so its extremes are unique.
                int value = (c * 11 + r * 5) % cols;
                permutation[r * cols + c] = value;
                if (value == cols - 1) argmax[r] = c;
                if (value == 0) argmin[r] = c;
                // Zeros where c % 4 == r: a different tally in each row.
                boolean isZero = c % 4 == r;
                sparse[r * cols + c] = isZero ? 0f : c + 1f;
                if (isZero) {
                    zero[r]++;
                } else {
                    nonZero[r]++;
                }
            }
        }
        forEachInt64RowDevice(device -> {
            try (INDArray ip = Nd4j.createFromArray(permutation).reshape(rows, cols);
                 INDArray is = Nd4j.createFromArray(sparse).reshape(rows, cols);
                 SameDiff sd = SameDiff.create()) {
                SDVariable p = sd.placeHolder("p", DataType.FLOAT, rows, cols);
                SDVariable s = sd.placeHolder("s", DataType.FLOAT, rows, cols);
                sd.argmax("argmax", p, false, 1);
                sd.argmin("argmin", p, false, 1);
                sd.math().countNonZero("nonZero", s, false, 1);
                sd.math().countZero("zero", s, false, 1);
                Map<String, INDArray> out = sd.output(Map.of("p", ip, "s", is), "argmax", "argmin", "nonZero", "zero");
                assertLongs(device, "argmax", argmax, out.get("argmax"));
                assertLongs(device, "argmin", argmin, out.get("argmin"));
                assertLongs(device, "countNonZero", nonZero, out.get("nonZero"));
                assertLongs(device, "countZero", zero, out.get("zero"));
            }
        });
    }

    /** FirstIndex, LastIndex and MatchCondition: the condition rows whose position fold is the 64-bit register. */
    @Test
    @DisplayName("FirstIndex, LastIndex and MatchCondition run on devices without shaderInt64")
    void conditionRowsRunWithoutShaderInt64() {
        float[] values = {-1f, 0.5f, 2f, 0f, 0f, 0f, 0f, 0.25f, -1f, -2f, 0f, 0f};
        long[] first = {1, 3, -1};
        long[] last = {2, 3, -1};
        // Above 0.2: {0.5, 2} in row 0, {0.25} in row 1, nothing in row 2.
        long[] matches = {2, 1, 0};
        forEachInt64RowDevice(device -> {
            try (INDArray input = Nd4j.createFromArray(values).reshape(3, 4);
                 SameDiff sd = SameDiff.create()) {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 4);
                new FirstIndex(sd, x, Conditions.greaterThan(0.0), false, 1).outputVariable().rename("first");
                new LastIndex(sd, x, Conditions.greaterThan(0.0), false, 1).outputVariable().rename("last");
                new MatchCondition(sd, x, Conditions.greaterThan(0.2), false, 1).outputVariable().rename("matches");
                Map<String, INDArray> out = sd.output(Map.of("x", input), "first", "last", "matches");
                assertLongs(device, "FirstIndex", first, out.get("first"));
                assertLongs(device, "LastIndex", last, out.get("last"));
                assertLongs(device, "MatchCondition", matches, out.get("matches"));
            }
        });
    }

    private static void assertLongs(int device, String name, long[] expected, INDArray actual) {
        assertNotNull(actual, "device " + device + " " + name + ": missing output");
        assertEquals(DataType.LONG, actual.dataType(), "device " + device + " " + name + ": output type");
        assertEquals(expected.length, actual.length(), "device " + device + " " + name + ": length");
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], actual.getLong(i), "device " + device + " " + name + " element " + i);
        }
    }

    // ── HALF <-> FLOAT32 conversion leg: subnormals, signed zero and infinities survive widening ───

    /**
     * HALF storage words hand-verified against the IEEE 754 binary16 encoding (0.0/-0.0, +-1.0, +-2.0,
     * the smallest subnormal +-2^-24, and the infinities are standard, unambiguous constants), so this
     * does not depend on the cast under test to build its own input. Widening HALF -> FLOAT32 through a
     * SameDiff graph must then reproduce the original FLOAT32 bits exactly on every device, regardless
     * of whether the device's own float-controls denorm/signed-zero-inf-nan preserve bits cover the leg
     * natively (the MlirHalfWiden legalization pass is inserted whenever they do not -- see
     * VulkanDeviceContext.cpp's vulkanDeviceProfile comment on caps.denormPreserveMask).
     */
    @Test
    @DisplayName("HALF->FLOAT32 widening preserves subnormals, signed zero and infinities bit-exactly")
    void halfWidensToFloatBitExactlyAcrossTheConversionLeg() {
        float[] floats = {0.0f, -0.0f, 1.0f, -1.0f, 2.0f, -2.0f, 0x1p-24f, -0x1p-24f,
                Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY};
        int[] halfWords = {0x0000, 0x8000, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x0001, 0x8001, 0x7C00, 0xFC00};
        assertEquals(1, vulkanOps.setDevice(firstDevice()), "setDevice must succeed");
        try (INDArray wide = Nd4j.createFromArray(floats.clone());
             INDArray input = wide.castTo(DataType.HALF);
             SameDiff sd = SameDiff.create()) {
            for (int i = 0; i < halfWords.length; i++) {
                assertEquals(halfWords[i], rawHalfWord(input, i),
                        "HALF input storage word before graph execution at element " + i);
            }
            sd.placeHolder("input", DataType.HALF, floats.length).castTo("output", DataType.FLOAT);
            INDArray actual = sd.output(Map.of("input", input), "output").get("output");
            assertEquals(DataType.FLOAT, actual.dataType(), "output type");
            for (int i = 0; i < floats.length; i++) {
                assertEquals(Float.floatToRawIntBits(floats[i]), Float.floatToRawIntBits(actual.getFloat(i)),
                        "HALF->FLOAT32 element " + i + " after verifying raw input storage");
            }
        }
    }

    /** NaN canonicalization on the narrowing leg is a separate contract; this leg only needs isNaN. */
    @Test
    @DisplayName("FLOAT32 NaN round-trips through HALF as NaN")
    void halfRoundTripPreservesNan() {
        assertEquals(1, vulkanOps.setDevice(firstDevice()), "setDevice must succeed");
        try (INDArray input = Nd4j.createFromArray(new float[]{Float.NaN});
             SameDiff sd = SameDiff.create()) {
            sd.placeHolder("input", DataType.FLOAT, 1)
                    .castTo(DataType.HALF)
                    .castTo("output", DataType.FLOAT);
            INDArray actual = sd.output(Map.of("input", input), "output").get("output");
            assertTrue(Float.isNaN(actual.getFloat(0)), "FLOAT32 -> HALF -> FLOAT32 must stay NaN");
        }
    }

    // ── Device iteration helpers (mirrors VulkanIncompleteGammaF32Test's forEachF32Device) ────────

    private int firstDevice() {
        assumeTrue(nativeOps.getAvailableDevices() >= 1, "Needs a Vulkan device");
        return 0;
    }

    /** Runs {@code body} on every Vulkan device whose logical device lacks shaderFloat64 or shaderInt64. */
    private void forEachFp64RowDevice(IntConsumer body) {
        forEachMaskedDevice(body, device -> !VulkanTestDevices.isFp64Enabled(nativeOps, device),
                "Every Vulkan device enables shaderFloat64 and shaderInt64, so the FP64 row is always admitted;"
                        + " mask it with -D" + ND4JSystemProperties.ENV_VULKAN_DISABLE_SHADER_FLOAT64 + "=true -D"
                        + ND4JSystemProperties.ENV_VULKAN_DISABLE_SHADER_INT64 + "=true to test the declined row");
    }

    /** Runs {@code body} on every Vulkan device whose logical device lacks shaderInt64 (FP64 may still be enabled). */
    private void forEachInt64RowDevice(IntConsumer body) {
        forEachMaskedDevice(body, device -> !int64Enabled(device),
                "Every Vulkan device enables shaderInt64, so no INT64 operation takes the word pair; mask it with -D"
                        + ND4JSystemProperties.ENV_VULKAN_DISABLE_SHADER_INT64 + "=true to test the legalized row");
    }

    private void forEachMaskedDevice(IntConsumer body, IntPredicate declined, String skipMessage) {
        Integer previous = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        int exercised = 0;
        try {
            for (int device = 0; device < nativeOps.getAvailableDevices(); device++) {
                if (!declined.test(device)) {
                    continue;
                }
                useDevice(device);
                body.accept(device);
                exercised++;
            }
        } finally {
            if (previous != null) {
                useDevice(previous);
            }
        }
        assumeTrue(exercised > 0, skipMessage);
    }

    private boolean int64Enabled(int device) {
        int result = vulkanOps.vulkanIsInt64Supported(device);
        if (result != 0 && result != 1) {
            fail("vulkanIsInt64Supported(" + device + ") probe failed (returned " + result + "): "
                    + nativeOps.lastErrorMessage());
        }
        return result == 1;
    }

    private void useDevice(int device) {
        Nd4j.getAffinityManager().setDeviceForCurrentThread(device);
        assertEquals(1, vulkanOps.setDevice(device), () -> "setDevice(" + device + "): " + nativeOps.lastErrorMessage());
    }

    /** HALF raw 16-bit storage, via a direct host-synchronized pointer read (HALF has no Java primitive accessor). */
    private static int rawHalfWord(INDArray array, int index) {
        return new ShortPointer(array.data().pointer()).get(index) & 0xFFFF;
    }
}
