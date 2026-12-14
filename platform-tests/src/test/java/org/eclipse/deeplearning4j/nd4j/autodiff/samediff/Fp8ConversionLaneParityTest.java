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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.shape.ReshapeNoCopy;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Bit-exact FP8 (E4M3FN / E5M2) storage-conversion parity: every compiled lane
 * (CPU-MLIR, Triton, NVRTC, PTX, Vulkan) against native eager execution, for the shared
 * {@code composeToFp8Bits}/{@code composeFromFp8Bits} compositions
 * ({@code libnd4j/include/graph/kernelspec/ConversionCompositions.h}) that every lane's
 * cast dispatch (ADR-0141) now routes through.
 *
 * <p>Scope split with {@link SpecialValueBitExactParityTest}: that file covers the
 * *op-production* angle (div-by-zero, log(0), sqrt(-1), neg(0) producing a special value that
 * then narrows through an FP8 op boundary). This file covers the *conversion-composition*
 * angle directly -- every special value a CAST can see, from every source storage kind, through
 * every compiled lane's own WIDEN/NARROW translation, never through an op body.
 *
 * <p>Every comparison is bit-for-bit via {@link BitCast} into an equal-width integer type
 * (FLOAT8/FLOAT8_E5M2 -&gt; UINT8, HALF/BFLOAT16 -&gt; UINT16, FLOAT -&gt; INT32, DOUBLE -&gt; LONG),
 * never a floating {@code ==}/{@code equalsWithEps}, so every rounding, every infinity's sign and
 * E4M3's saturate-versus-NaN choice are compared exactly. A NaN word matches any NaN word and never a
 * value ({@link KernelCatalogComparison#storageWordsAgree}): a float-to-float CAST is VALUE_COMPUTE
 * (ADR-0154 Rule 1 and the 2026-11-28 cast ruling), so a NaN must convert to a NaN, but its payload
 * and sign are free. The movement ops are raw copies and keep every byte, NaN codes included.
 *
 * <p>NARROW direction tests FLOAT/DOUBLE/HALF/BFLOAT16/INT32 -&gt; FP8. WIDEN direction tests
 * FP8 -&gt; FLOAT/DOUBLE/HALF/BFLOAT16 only: FP8 -&gt; integer is {@code ConversionRule.UNDEFINED}
 * by design (no lane may admit it) and is deliberately not exercised here as a supported path.
 * WIDEN sources are built directly from known raw bytes via {@link BitCast} from a UINT8 array
 * (never through NARROW), so a WIDEN bug cannot hide behind a compensating NARROW bug.
 *
 * <p>Lane-ran verification: NVRTC_JIT/PTX_JIT/TRITON are forced, exclusive modes -- a segment
 * compiled under them must report {@code segmentCompiledBackend(i)} containing the lane's own
 * tag, exactly as {@link JitGraphBackendPrecisionAdmissionTest} and
 * {@link BackpropLossLaneParityTest#runTriton} already establish for other ops. Vulkan is the
 * only backend active in its own JVM, so {@code GraphExecutionMode.AUTO} always compiles there
 * (or the test is skipped entirely via {@code isVulkanBackend()}). CPU-MLIR has no exclusive
 * forced mode (AUTO may compile on the MLIR CPU lane or legitimately decline to native for a
 * 3-op segment this small -- see {@code BackpropLossLaneParityTest}'s own comment to that
 * effect), so its tag match is informational, not asserted.
 *
 * <p>Separately, {@link #e4m3OverflowRuleMatchesSpec()} and {@link #e5m2OverflowRuleMatchesSpec()}
 * hardcode the OCP FP8 overflow rule (E4M3FN has no infinity -- overflow saturates to +-448,
 * an actual infinite input becomes a NaN, never a saturated value; E5M2 has real infinity --
 * overflow at/above 61440 and an actual infinite input both produce +-Inf, 0x7C/0xFC) against
 * whichever single backend (native CPU or native CUDA) is active in this JVM. Run under both
 * backends, these two tests gate CPU and CUDA to the identical documented rule without needing
 * both in one process.
 *
 * <p><b>Run:</b>
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test -Dtest=Fp8ConversionLaneParityTest \
 *       2&gt;&amp;1 | tee /tmp/fp8-conversion-lane-parity.log
 * </pre>
 */
@Tag("dsp")
class Fp8ConversionLaneParityTest {

    private enum Fp8Format {
        E4M3(DataType.FLOAT8),
        E5M2(DataType.FLOAT8_E5M2);

        final DataType type;

        Fp8Format(DataType type) { this.type = type; }
    }

    // ── Special-value sources (NARROW direction) ────────────────────────────────

    /** Hand-derived against E4M3FN (1-4-3, bias 7, no infinity): zeros, both subnormal grid
     *  ends, the smallest normal, max finite (448) and one grid step below it, finite values
     *  that must saturate to +-448, an actual infinity (which must become signed NaN, never
     *  saturate), a real NaN, and two round-to-nearest-even ties (one down, one at the
     *  subnormal/zero boundary). */
    private static final double[] E4M3_NARROW_SOURCES = {
            0.0, -0.0,
            0.001953125, -0.001953125,          // smallest subnormal (2^-9)
            0.013671875, -0.013671875,          // largest subnormal (7 * 2^-9)
            0.015625,                           // smallest normal (2^-6)
            448.0, -448.0,                      // max finite
            416.0,                              // one grid step below max finite
            500.0, -500.0,                      // finite overflow -> saturate to +-448
            1.0e30, -1.0e30,                     // extreme overflow -> still saturates, not Inf/NaN
            Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY,  // no Inf encoding -> signed NaN
            Double.NaN,
            1.0625, 1.1875,                      // RNE ties (3 mantissa bits)
            0.0009765625,                        // subnormal-range tie -> rounds to zero
            1.0, -1.0, 2.0, -2.0
    };

    /** Hand-derived against E5M2 (1-5-2, bias 15, real infinity): zeros, both subnormal grid
     *  ends, the smallest normal, max finite (57344), a value strictly between max finite and
     *  the overflow threshold (must round down to max finite, not up to Inf), the overflow
     *  threshold itself and far beyond it (both -> Inf), a real NaN, and two RNE ties. */
    private static final double[] E5M2_NARROW_SOURCES = {
            0.0, -0.0,
            0.0000152587890625, -0.0000152587890625,   // smallest subnormal (2^-16)
            0.0000457763671875, -0.0000457763671875,   // largest subnormal (3 * 2^-16)
            0.00006103515625,                            // smallest normal (2^-14)
            57344.0, -57344.0,                            // max finite
            59000.0, -59000.0,                            // between max finite and overflow -> rounds down
            61440.0, -61440.0,                            // overflow threshold -> +-Inf
            1.0e9, -1.0e9,                                 // far overflow -> +-Inf
            Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY,  // real Inf input -> +-Inf (matches overflow)
            Double.NaN,
            1.125, 1.375,                                  // RNE ties (2 mantissa bits)
            0.00000762939453125,                           // subnormal-range tie -> rounds to zero
            1.0, -1.0, 2.0, -2.0
    };

    private static final int[] E4M3_NARROW_INT_SOURCES =
            {0, 1, -1, 448, -448, 500, -500, 1000000, -1000000, Integer.MAX_VALUE, Integer.MIN_VALUE};

    private static final int[] E5M2_NARROW_INT_SOURCES =
            {0, 1, -1, 57344, -57344, 59000, -59000, 61440, -61440, 1000000, -1000000,
                    Integer.MAX_VALUE, Integer.MIN_VALUE};

    private static double[] narrowSources(Fp8Format format) {
        return format == Fp8Format.E4M3 ? E4M3_NARROW_SOURCES : E5M2_NARROW_SOURCES;
    }

    private static int[] narrowIntSources(Fp8Format format) {
        return format == Fp8Format.E4M3 ? E4M3_NARROW_INT_SOURCES : E5M2_NARROW_INT_SOURCES;
    }

    // ── Special raw-bit patterns (WIDEN direction) ──────────────────────────────

    /** Raw E4M3FN bytes: +-0, +-smallest/largest subnormal, +-smallest normal, +-max finite,
     *  one grid step below max finite, +-NaN (0x7F/0xFF, no Inf encoding), +-1.0, +-1.5. */
    private static final int[] E4M3_WIDEN_BITS = {
            0x00, 0x80,
            0x01, 0x81,
            0x07, 0x87,
            0x08, 0x88,
            0x7E, 0xFE,
            0x7D,
            0x7F, 0xFF,
            0x38, 0xB8,
            0x3C, 0xBC
    };

    /** Raw E5M2 bytes: +-0, +-smallest/largest subnormal, +-smallest normal, +-max finite,
     *  +-Inf (0x7C/0xFC), +-NaN (0x7F/0xFF), +-1.0, +-1.5. */
    private static final int[] E5M2_WIDEN_BITS = {
            0x00, 0x80,
            0x01, 0x81,
            0x03, 0x83,
            0x04, 0x84,
            0x7B, 0xFB,
            0x7C, 0xFC,
            0x7F, 0xFF,
            0x3C, 0xBC,
            0x3E, 0xBE
    };

    private static int[] widenBits(Fp8Format format) {
        return format == Fp8Format.E4M3 ? E4M3_WIDEN_BITS : E5M2_WIDEN_BITS;
    }

    private static final DataType[] NARROW_FLOAT_SOURCE_TYPES =
            {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};

    private static final DataType[] WIDEN_TARGET_TYPES =
            {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};

    // ── Bit-exact comparison helpers ────────────────────────────────────────────

    /** The equal-width integer type {@link BitCast} reinterprets `type`'s raw storage bits as. */
    private static DataType bitcastTargetFor(DataType type) {
        switch (type) {
            case HALF:
            case BFLOAT16: return DataType.UINT16;
            case FLOAT: return DataType.INT32;
            case DOUBLE: return DataType.LONG;
            case FLOAT8:
            case FLOAT8_E5M2: return DataType.UINT8;
            default: throw new IllegalArgumentException("no bitcast target for " + type);
        }
    }

    /** `array`'s raw storage bits, element-wise, as exact integers -- never a floating compare. */
    private static long[] rawBits(INDArray array, DataType type) {
        DataType target = bitcastTargetFor(type);
        int n = (int) array.length();
        INDArray out = Nd4j.create(target, n);
        Nd4j.exec(new BitCast(array.castTo(type), target, out));
        long[] result = new long[n];
        for (int i = 0; i < n; i++) {
            result[i] = target == DataType.LONG ? out.getLong(i) : out.getInt(i);
        }
        return result;
    }

    /**
     * {@code actual}'s stored words against {@code expected}'s under the parity oracle on words
     * ({@link KernelCatalogComparison#storageWordsAgree}). A NaN converts to a NaN of any payload and sign. Every
     * other word is exact: rounding, ±Inf, and FP8's saturation-versus-NaN choice.
     */
    private static void assertRawBitsEqual(INDArray expected, INDArray actual, DataType type, String ctx) {
        assertEquals(expected.length(), actual.length(), ctx + ": length");
        long[] e = rawBits(expected, type);
        long[] a = rawBits(actual, type);
        for (int i = 0; i < e.length; i++) {
            assertTrue(KernelCatalogComparison.storageWordsAgree(type, e[i], a[i]),
                    ctx + ": raw bits differ at [" + i + "]: expected=" + Arrays.toString(e) + " actual="
                            + Arrays.toString(a));
        }
    }

    /** Builds an FP8 array directly from known raw bytes via {@link BitCast} from UINT8 -- never
     *  through NARROW -- so WIDEN tests do not depend on NARROW's own correctness. */
    private static INDArray fp8FromBits(int[] bits, DataType fp8Type) {
        INDArray asUint8 = Nd4j.createFromArray(bits).castTo(DataType.UINT8);
        INDArray out = Nd4j.create(fp8Type, bits.length);
        Nd4j.exec(new BitCast(asUint8, fp8Type, out));
        return out;
    }

    // ── Lane detection ───────────────────────────────────────────────────────────

    private static boolean isVulkanBackend() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
    }

    private static boolean tritonAvailable() {
        return !isVulkanBackend() && Nd4j.getNativeOps().isTritonAvailable();
    }

    // ── Graph construction + execution ──────────────────────────────────────────

    /** {@code x -> identity(padded) -> castTo(toType) -> identity(out)}: the cast's input is an
     *  in-segment intermediate, not the bare placeholder, matching the padding convention every
     *  other KernelExpr lane parity test in this package uses to force real compilation rather
     *  than a trivial native-only segment. */
    private static SameDiff castGraph(DataType fromType, DataType toType, long length) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", fromType, length);
        SDVariable padded = sd.identity("padded", x);
        SDVariable cast = padded.castTo("cast", toType);
        sd.identity("out", cast);
        sd.setOutputs("out");
        return sd;
    }

    /** Native (eager) reference: DSP fully disabled, helpers disabled -- the native op body only. */
    private static INDArray castNative(DataType fromType, DataType toType, INDArray input) {
        boolean dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        Environment env = Nd4j.getEnvironment();
        boolean helpersWereAllowed = env.helpersAllowed();
        InferenceSession.setDynamicShapePlanEnabled(false);
        env.allowHelpers(false);
        try (SameDiff sd = castGraph(fromType, toType, input.length())) {
            return sd.output(Map.of("x", input), "out").get("out").dup();
        } finally {
            env.allowHelpers(helpersWereAllowed);
            InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
        }
    }

    /** Forced, exclusive-mode execution (NVRTC_JIT / PTX_JIT / TRITON / VULKAN): asserts every
     *  segment's compiled backend contains {@code requiredTag} -- never trusting the mode's
     *  exclusivity alone -- and returns a settled execution's output. CPU-MLIR has no such
     *  exclusive mode and is NOT routed through this helper; see {@link #castForcedCpuMlir}. */
    private static INDArray castForced(GraphExecutionMode mode, DataType fromType, DataType toType,
                                        INDArray input, String requiredTag, String ctx) {
        boolean dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        boolean previousTritonAll = Nd4j.getEnvironment().tritonCompileAll();
        if (mode == GraphExecutionMode.TRITON) {
            Nd4j.getEnvironment().setTritonCompileAll(true);
        }
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = castGraph(fromType, toType, input.length())) {
            sd.setGraphExecutionMode(mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            INDArray actual = null;
            for (int step = 0; step < 6; step++) {
                actual = sd.output(Map.of("x", input), "out").get("out");
            }
            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled(), ctx + ": plan never compiled");
            assertTrue(handle.numSegments() > 0, ctx + ": no segments");
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                assertTrue(backend != null && backend.contains(requiredTag),
                        ctx + ": segment " + i + " compiled by " + backend + ", expected " + requiredTag);
            }
            return actual.dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
            if (mode == GraphExecutionMode.TRITON) {
                Nd4j.getEnvironment().setTritonCompileAll(previousTritonAll);
            }
        }
    }

    /** Runs one NARROW case (fromType -> fp8) under {@code mode} and checks it against native. */
    private static void checkNarrow(GraphExecutionMode mode, String requiredTag, DataType fromType,
                                     INDArray sourceValues, DataType fp8Type, String ctx) {
        INDArray input = sourceValues.castTo(fromType);
        INDArray expected = castNative(fromType, fp8Type, input);
        INDArray actual = castForced(mode, fromType, fp8Type, input, requiredTag, ctx);
        assertRawBitsEqual(expected, actual, fp8Type, ctx);
    }

    /** Runs one WIDEN case (fp8 -> toType) under {@code mode} and checks it against native. */
    private static void checkWiden(GraphExecutionMode mode, String requiredTag, DataType fp8Type,
                                    INDArray fp8Values, DataType toType, String ctx) {
        INDArray expected = castNative(fp8Type, toType, fp8Values);
        INDArray actual = castForced(mode, fp8Type, toType, fp8Values, requiredTag, ctx);
        assertRawBitsEqual(expected, actual, toType, ctx);
    }

    // ── CPU-MLIR ─────────────────────────────────────────────────────────────────

    /** {@code GraphBackend::name()} CPU-MLIR's segments are pinned to -- there is no exclusive
     *  {@code GraphExecutionMode} for this lane ({@code LaneUnderTest}'s own
     *  {@code AUTO_MODE_TAGGED_AUDIT} family doc: "CpuMlirKernelExprLaneParityTest never calls
     *  setGraphExecutionMode at all"). Plain AUTO can legitimately decline to native for a
     *  segment this small, which would silently turn this test into native-vs-native and leave
     *  CpuKernelExprLane.cpp/CpuIRBuilder.cpp's FP8 changes unexercised -- so every segment is
     *  pinned explicitly, the same way {@code CpuMlirMatmulContractTest#parity} and
     *  {@code LaneUnderTest#selectForPlan} do it. */
    private static final String CPU_MLIR_BACKEND = "MLIR CPU JIT";

    /** Forced CPU-MLIR execution: pins every segment to {@value #CPU_MLIR_BACKEND} via
     *  {@code DspHandle#setBackendPriority}/{@code BackendPlanManager#setSegmentBackendOverride}
     *  (the plan's priority must name the backend before a segment pin to it is accepted) and
     *  asserts every segment actually compiled under it -- never trusting AUTO's own choice. */
    private static INDArray castForcedCpuMlir(DataType fromType, DataType toType, INDArray input, String ctx) {
        boolean dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        // Pinned EXCLUSIVE before the first, compiling call (LaneUnderTest#pinBeforeFirstCompile), closed before the
        // graph: no other backend's admission runs on, or decides, the cast.
        try (SameDiff sd = castGraph(fromType, toType, input.length());
             LaneUnderTest.LanePin pin = LaneUnderTest.CPU_MLIR.pinBeforeFirstCompile(sd, ctx)) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            try {
                sd.output(Map.of("x", input), "out");
            } catch (RuntimeException failure) {
                throw pin.attributed(failure, null, ctx);
            }
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, ctx);
            handle.setBackendPriority(CPU_MLIR_BACKEND);
            assertTrue(handle.availableBackends().contains(CPU_MLIR_BACKEND),
                    ctx + ": " + CPU_MLIR_BACKEND + " is unavailable: " + handle.availableBackends());
            assertTrue(handle.numSegments() > 0, ctx + ": no segments");
            for (int i = 0; i < handle.numSegments(); i++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, CPU_MLIR_BACKEND);
                handle.invalidateSegmentCache(i);
            }

            INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(Map.of("x", input), "out").get("out").dup(), ctx);
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                assertTrue(backend != null && backend.contains(CPU_MLIR_BACKEND),
                        ctx + ": segment " + i + " compiled by " + backend + ", expected " + CPU_MLIR_BACKEND);
            }
            return actual;
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
        }
    }

    private static void checkNarrowCpuMlir(DataType fromType, INDArray sourceValues, DataType fp8Type, String ctx) {
        INDArray input = sourceValues.castTo(fromType);
        INDArray expected = castNative(fromType, fp8Type, input);
        INDArray actual = castForcedCpuMlir(fromType, fp8Type, input, ctx);
        assertRawBitsEqual(expected, actual, fp8Type, ctx);
    }

    private static void checkWidenCpuMlir(DataType fp8Type, INDArray fp8Values, DataType toType, String ctx) {
        INDArray expected = castNative(fp8Type, toType, fp8Values);
        INDArray actual = castForcedCpuMlir(fp8Type, toType, fp8Values, ctx);
        assertRawBitsEqual(expected, actual, toType, ctx);
    }

    @ParameterizedTest(name = "CPU-MLIR {0}")
    @EnumSource(Fp8Format.class)
    void cpuMlirNarrowAndWiden(Fp8Format format) {
        assumeTrue(!Nd4j.backends().isCudaAvailable() && !isVulkanBackend(),
                "CPU-MLIR: native CPU backend required");
        INDArray sourceValues = Nd4j.createFromArray(narrowSources(format));
        for (DataType fromType : NARROW_FLOAT_SOURCE_TYPES) {
            checkNarrowCpuMlir(fromType, sourceValues, format.type,
                    "CPU-MLIR narrow " + format + " from " + fromType);
        }
        INDArray intSourceValues = Nd4j.createFromArray(narrowIntSources(format));
        checkNarrowCpuMlir(DataType.INT32, intSourceValues, format.type,
                "CPU-MLIR narrow " + format + " from INT32");

        INDArray fp8Values = fp8FromBits(widenBits(format), format.type);
        for (DataType toType : WIDEN_TARGET_TYPES) {
            checkWidenCpuMlir(format.type, fp8Values, toType,
                    "CPU-MLIR widen " + format + " to " + toType);
        }
    }

    // ── Triton ───────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "Triton {0}")
    @EnumSource(Fp8Format.class)
    void tritonNarrowAndWiden(Fp8Format format) {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        INDArray sourceValues = Nd4j.createFromArray(narrowSources(format));
        for (DataType fromType : NARROW_FLOAT_SOURCE_TYPES) {
            checkNarrow(GraphExecutionMode.TRITON, "Triton", fromType, sourceValues, format.type,
                    "Triton narrow " + format + " from " + fromType);
        }
        INDArray intSourceValues = Nd4j.createFromArray(narrowIntSources(format));
        checkNarrow(GraphExecutionMode.TRITON, "Triton", DataType.INT32, intSourceValues, format.type,
                "Triton narrow " + format + " from INT32");

        INDArray fp8Values = fp8FromBits(widenBits(format), format.type);
        for (DataType toType : WIDEN_TARGET_TYPES) {
            checkWiden(GraphExecutionMode.TRITON, "Triton", format.type, fp8Values, toType,
                    "Triton widen " + format + " to " + toType);
        }
    }

    // ── NVRTC ────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "NVRTC {0}")
    @EnumSource(Fp8Format.class)
    void nvrtcNarrowAndWiden(Fp8Format format) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "NVRTC_JIT is a CUDA graph backend");
        INDArray sourceValues = Nd4j.createFromArray(narrowSources(format));
        for (DataType fromType : NARROW_FLOAT_SOURCE_TYPES) {
            checkNarrow(GraphExecutionMode.NVRTC_JIT, "NVRTC", fromType, sourceValues, format.type,
                    "NVRTC narrow " + format + " from " + fromType);
        }
        INDArray intSourceValues = Nd4j.createFromArray(narrowIntSources(format));
        checkNarrow(GraphExecutionMode.NVRTC_JIT, "NVRTC", DataType.INT32, intSourceValues, format.type,
                "NVRTC narrow " + format + " from INT32");

        INDArray fp8Values = fp8FromBits(widenBits(format), format.type);
        for (DataType toType : WIDEN_TARGET_TYPES) {
            checkWiden(GraphExecutionMode.NVRTC_JIT, "NVRTC", format.type, fp8Values, toType,
                    "NVRTC widen " + format + " to " + toType);
        }
    }

    // ── PTX ──────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "PTX {0}")
    @EnumSource(Fp8Format.class)
    void ptxNarrowAndWiden(Fp8Format format) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "PTX_JIT is a CUDA graph backend");
        INDArray sourceValues = Nd4j.createFromArray(narrowSources(format));
        for (DataType fromType : NARROW_FLOAT_SOURCE_TYPES) {
            checkNarrow(GraphExecutionMode.PTX_JIT, "PTX", fromType, sourceValues, format.type,
                    "PTX narrow " + format + " from " + fromType);
        }
        INDArray intSourceValues = Nd4j.createFromArray(narrowIntSources(format));
        checkNarrow(GraphExecutionMode.PTX_JIT, "PTX", DataType.INT32, intSourceValues, format.type,
                "PTX narrow " + format + " from INT32");

        INDArray fp8Values = fp8FromBits(widenBits(format), format.type);
        for (DataType toType : WIDEN_TARGET_TYPES) {
            checkWiden(GraphExecutionMode.PTX_JIT, "PTX", format.type, fp8Values, toType,
                    "PTX widen " + format + " to " + toType);
        }
    }

    // ── Vulkan ───────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "Vulkan {0}")
    @EnumSource(Fp8Format.class)
    void vulkanNarrowAndWiden(Fp8Format format) {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for FP8 conversion");
        // Forced, exclusive GraphExecutionMode.VULKAN (not AUTO): this lane was explicitly called
        // out as broken for FP8 ("accepts FP8 buffers but cannot convert values in or out"), so
        // the assertion must prove the Vulkan lane itself emitted the conversion, not merely that
        // AUTO's native-fallback path produced the right bytes.
        INDArray sourceValues = Nd4j.createFromArray(narrowSources(format));
        for (DataType fromType : NARROW_FLOAT_SOURCE_TYPES) {
            checkNarrow(GraphExecutionMode.VULKAN, "Vulkan", fromType, sourceValues, format.type,
                    "Vulkan narrow " + format + " from " + fromType);
        }
        INDArray intSourceValues = Nd4j.createFromArray(narrowIntSources(format));
        checkNarrow(GraphExecutionMode.VULKAN, "Vulkan", DataType.INT32, intSourceValues, format.type,
                "Vulkan narrow " + format + " from INT32");

        INDArray fp8Values = fp8FromBits(widenBits(format), format.type);
        for (DataType toType : WIDEN_TARGET_TYPES) {
            checkWiden(GraphExecutionMode.VULKAN, "Vulkan", format.type, fp8Values, toType,
                    "Vulkan widen " + format + " to " + toType);
        }
    }

    // ── FP8 storage-only data movement ───────────────────────────────────────────

    /**
     * The fourteen data-movement ops whose lanes only carry an element: a body-less position program, a compaction
     * select or a copy computes nothing on the value, so an FP8 element travels as its one-byte code. Every one of
     * the 256 codes, the NaN and infinity encodings included, must come out byte for byte as it went in -- a lane
     * that widened the element to a float and narrowed it back would quiet a NaN payload and fail here.
     */
    private enum Fp8MovementOp {
        RESHAPE, RESHAPE_NO_COPY, PERMUTE, EXPAND_DIMS, SQUEEZE, STRIDED_SLICE, SLICE, TILE, STACK, CONCAT, SPLIT,
        FLATTEN, BROADCAST_TO, WHERE
    }

    /** Calls of one movement plan: the first warms it up and seals it, the rest run frozen, each on new bytes. */
    private static final int MOVEMENT_CALLS = 8;

    /** Elements of every movement operand, so each call carries all 256 byte codes. */
    private static final int MOVEMENT_ELEMENTS = 256;

    /** {@code op}'s operand shape: 256 elements, laid out so the op has something to move. */
    private static long[] movementInputShape(Fp8MovementOp op) {
        switch (op) {
            case SQUEEZE: return new long[] {4, 1, 8, 8};
            case BROADCAST_TO: return new long[] {1, 8, 32};
            default: return new long[] {4, 8, 8};
        }
    }

    private static String[] movementOutputNames(Fp8MovementOp op) {
        return op == Fp8MovementOp.SPLIT ? new String[] {"out0", "out1"} : new String[] {"out"};
    }

    /** The movement op {@code op} over placeholders of storage type {@code type}; its outputs are named by
     *  {@link #movementOutputNames}. The one graph serves the lane run (an FP8 {@code type}) and the native
     *  reference (UINT8, the same bytes in a type every native movement kernel runs). */
    private static SameDiff movementGraph(Fp8MovementOp op, DataType type) {
        SameDiff sd = SameDiff.create();
        long[] shape = movementInputShape(op);
        SDVariable x = sd.placeHolder("x", type, shape);
        switch (op) {
            case RESHAPE:
                sd.reshape("out", x, 8, 32);
                break;
            case RESHAPE_NO_COPY:
                sd.updateVariableNameAndReference(
                        new ReshapeNoCopy(sd, x, new long[] {8, 32}, 'c').outputVariable(), "out");
                break;
            case PERMUTE:
                sd.permute("out", x, 2, 0, 1);
                break;
            case EXPAND_DIMS:
                sd.expandDims("out", x, 1);
                break;
            case SQUEEZE:
                sd.squeeze("out", x, 1);
                break;
            case STRIDED_SLICE:
                sd.stridedSlice("out", x, new long[] {0, 1, 2}, new long[] {4, 7, 8}, 2, 2, 2);
                break;
            case SLICE:
                sd.slice("out", x, new int[] {1, 2, 0}, 2, 4, 8);
                break;
            case TILE:
                sd.tile("out", x, 2, 1, 1);
                break;
            case STACK:
                sd.stack("out", 0, x, sd.placeHolder("y", type, shape));
                break;
            case CONCAT:
                sd.concat("out", 1, x, sd.placeHolder("y", type, shape));
                break;
            case SPLIT:
                sd.split(new String[] {"out0", "out1"}, x, 2, 1);
                break;
            case FLATTEN:
                sd.flatten("out", x);
                break;
            case BROADCAST_TO:
                sd.broadcastTo("out", x, sd.constant(Nd4j.createFromArray(4L, 8L, 32L)));
                break;
            case WHERE:
                sd.where("out", x, sd.placeHolder("y", type, shape), sd.placeHolder("cond", DataType.BOOL, shape));
                break;
            default:
                throw new IllegalStateException("Unhandled Fp8MovementOp " + op);
        }
        sd.setOutputs(movementOutputNames(op));
        return sd;
    }

    /** A dense array of {@code type} whose element bytes are {@code codes}: UINT8 as is, an FP8 type by
     *  {@link BitCast} -- never through NARROW, so the bytes under test are exactly the ones named here. */
    private static INDArray movementBytes(DataType type, int[] codes, long[] shape) {
        INDArray bytes = Nd4j.createFromArray(codes).castTo(DataType.UINT8).reshape(shape);
        if (type == DataType.UINT8) return bytes;
        INDArray out = Nd4j.create(type, shape);
        Nd4j.exec(new BitCast(bytes, type, out));
        return out;
    }

    /** Call {@code call}'s feeds. {@code x} holds all 256 codes, rotated by the call; {@code y} holds them in
     *  another order; the {@code Where} condition is the same in every call (its output shape may depend on
     *  condition values, which must not move the plan's shape key). */
    private static Map<String, INDArray> movementFeeds(Fp8MovementOp op, DataType type, int call) {
        long[] shape = movementInputShape(op);
        int[] xCodes = new int[MOVEMENT_ELEMENTS];
        int[] yCodes = new int[MOVEMENT_ELEMENTS];
        boolean[] mask = new boolean[MOVEMENT_ELEMENTS];
        for (int i = 0; i < MOVEMENT_ELEMENTS; i++) {
            xCodes[i] = (i + 17 * call) & 0xFF;
            yCodes[i] = (5 * i + 29 * call + 1) & 0xFF;
            mask[i] = (3 * i) % 5 < 2;
        }
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("x", movementBytes(type, xCodes, shape));
        if (op == Fp8MovementOp.STACK || op == Fp8MovementOp.CONCAT || op == Fp8MovementOp.WHERE) {
            feed.put("y", movementBytes(type, yCodes, shape));
        }
        if (op == Fp8MovementOp.WHERE) feed.put("cond", Nd4j.createFromArray(mask).reshape(shape));
        return feed;
    }

    /** The native eager reference, indexed [call][output]: the graph at UINT8 with DSP and helpers off, so only
     *  the native movement kernels run. */
    private static INDArray[][] movementNative(Fp8MovementOp op) {
        boolean dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        Environment env = Nd4j.getEnvironment();
        boolean helpersWereAllowed = env.helpersAllowed();
        String[] outputs = movementOutputNames(op);
        INDArray[][] results = new INDArray[MOVEMENT_CALLS][outputs.length];
        InferenceSession.setDynamicShapePlanEnabled(false);
        env.allowHelpers(false);
        try (SameDiff sd = movementGraph(op, DataType.UINT8)) {
            for (int call = 0; call < MOVEMENT_CALLS; call++) {
                Map<String, INDArray> produced = sd.output(movementFeeds(op, DataType.UINT8, call), outputs);
                for (int i = 0; i < outputs.length; i++) results[call][i] = produced.get(outputs[i]).dup();
            }
            return results;
        } finally {
            env.allowHelpers(helpersWereAllowed);
            InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
        }
    }

    /** {@code array}'s element bytes in logical C order. {@link BitCast} reads its input element by element
     *  whatever the layout, so a permuted or offset view yields the bytes a dense array does, and an FP8 element
     *  is read as its code, never as a float. */
    private static byte[] storageBytes(INDArray array) {
        INDArray bytes = Nd4j.create(DataType.UINT8, array.shape());
        Nd4j.exec(new BitCast(array, DataType.UINT8, bytes));
        return bytes.data().asBytes();
    }

    static Stream<Arguments> fp8MovementCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : Arrays.asList(LaneUnderTest.NVRTC, LaneUnderTest.PTX, LaneUnderTest.TRITON))
            for (Fp8Format format : Fp8Format.values())
                for (Fp8MovementOp op : Fp8MovementOp.values())
                    cases.add(Arguments.of(lane, format, op));
        return cases.stream();
    }

    /**
     * Each movement op over FP8 storage runs in the forced lane and returns the bytes native execution moves at
     * UINT8, every call, with the lane's own compiled segment proven to hold the op ({@link
     * LaneUnderTest#assertOpSegmentCompiledByLane}, {@link LaneUnderTest#assertEmittedInLane}). The coverage census
     * has no FP8 cell for a row (no row's dtype mask names an FP8 type), so the lane's admission of the op is
     * proven here by the compiled-segment audit, not by a census verdict.
     */
    @ParameterizedTest(name = "{0} {1} {2}")
    @MethodSource("fp8MovementCases")
    void fp8StorageOnlyMovementMatchesNative(LaneUnderTest lane, Fp8Format format, Fp8MovementOp op) {
        lane.requireRunnable();
        String context = lane + " " + op + " " + format + " (storage-only)";
        INDArray[][] expected = movementNative(op);

        boolean dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = movementGraph(op, format.type);
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            String[] outputs = movementOutputNames(op);
            for (int call = 0; call < MOVEMENT_CALLS; call++) {
                Map<String, INDArray> actual = sd.output(movementFeeds(op, format.type, call), outputs);
                for (int i = 0; i < outputs.length; i++) {
                    String at = context + ", call " + call + ", output " + outputs[i];
                    INDArray produced = actual.get(outputs[i]);
                    assertEquals(format.type, produced.dataType(), at + ": a movement op keeps its element type");
                    assertArrayEquals(expected[call][i].shape(), produced.shape(), at + ": shape");
                    assertArrayEquals(storageBytes(expected[call][i]), storageBytes(produced), at + ": element bytes");
                }
            }
            String opName = sd.getVariableOutputOp(outputs[0]).opName();
            lane.assertOpSegmentCompiledByLane(sd.dsp(), opName, context);
            lane.assertEmittedInLane(sd.dsp(), opName, DspDiagnostics.getJsonReport(), context);
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
        }
    }

    // ── Native CPU vs CUDA overflow-rule identity ───────────────────────────────

    /**
     * E4M3FN has no infinity encoding. A finite value too large to represent (500, -500, 1e30,
     * -1e30) MUST saturate to +-448. An actually-infinite input (mathematical +-Inf, not merely
     * a large finite value) MUST become a NaN, never saturate. Which NaN is free (ADR-0154 Rule 1), so
     * native's 0x7F / 0xFF is held only to being one of E4M3FN's NaN codes.
     * Both {@code cpu_float2e4m3_rn} (libnd4j/include/types/float8.h) and the CUDA
     * {@code float8_e4m3::assign(float)} hardware path must agree on these exact bytes: this is
     * the fixed spec, not a self-comparison, so it gates whichever single backend (native CPU or
     * native CUDA) is active in this JVM to the identical documented rule.
     */
    @Test
    void e4m3OverflowRuleMatchesSpec() {
        double[] sources = {500.0, -500.0, 1.0e30, -1.0e30, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY};
        long[] expectedBits = {0x7E, 0xFE, 0x7E, 0xFE, 0x7F, 0xFF};
        INDArray input = Nd4j.createFromArray(sources).castTo(DataType.FLOAT);
        INDArray actual = castNative(DataType.FLOAT, DataType.FLOAT8, input);
        long[] bits = rawBits(actual, DataType.FLOAT8);
        assertEquals(expectedBits.length, bits.length, "E4M3FN overflow rule: length");
        for (int i = 0; i < bits.length; i++) {
            assertTrue(KernelCatalogComparison.storageWordsAgree(DataType.FLOAT8, expectedBits[i], bits[i]),
                    "E4M3FN overflow rule at [" + i + "]: expected=" + Arrays.toString(expectedBits)
                            + " actual=" + Arrays.toString(bits)
                            + " (finite overflow must saturate to +-448 == 0x7E/0xFE; an actual "
                            + "infinite input must become a NaN, never saturate)");
        }
    }

    /**
     * E5M2 has real infinity. A finite value at or beyond the overflow threshold (61440, -61440,
     * 1e9, -1e9) and an actually-infinite input MUST both produce +-Inf (0x7C / 0xFC) -- the same
     * bits either way, unlike E4M3FN. A value strictly between max finite (57344) and the
     * threshold (59000) must round DOWN to max finite, not up to Inf. Both
     * {@code cpu_float2e5m2_rn} and the CUDA {@code float8_e5m2::assign(float)} hardware path
     * must agree on these exact bytes.
     */
    @Test
    void e5m2OverflowRuleMatchesSpec() {
        double[] sources = {59000.0, -59000.0, 61440.0, -61440.0, 1.0e9, -1.0e9,
                Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY};
        long[] expectedBits = {0x7B, 0xFB, 0x7C, 0xFC, 0x7C, 0xFC, 0x7C, 0xFC};
        INDArray input = Nd4j.createFromArray(sources).castTo(DataType.FLOAT);
        INDArray actual = castNative(DataType.FLOAT, DataType.FLOAT8_E5M2, input);
        long[] bits = rawBits(actual, DataType.FLOAT8_E5M2);
        assertArrayEquals(expectedBits, bits,
                "E5M2 overflow rule: expected=" + Arrays.toString(expectedBits)
                        + " actual=" + Arrays.toString(bits)
                        + " (59000/-> rounds DOWN to max finite 0x7B/0xFB; 61440 and beyond, and an "
                        + "actual infinite input, all produce +-Inf 0x7C/0xFC identically)");
    }
}
