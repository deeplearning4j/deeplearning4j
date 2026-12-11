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

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Bit-exact out-of-range CAST parity between the CPU-MLIR lane ({@code CpuIRBuilder}'s
 * {@code convertCpuCastValue} / {@code cpuCastFloatToInt}) and native CPU CAST, for every float
 * source dtype x every integer destination dtype, at the boundary values where float-to-integer
 * out-of-range conversion is undefined in raw C++ and would otherwise be compiler- and
 * backend-specific.
 *
 * <p>Without a single defined rule, x86's sentinel
 * truncation, ARM's {@code fcvtzs}/{@code fcvtzu} saturation (including a GCC-specific
 * {@code comiss/subss/cvttss2si/btc} UINT64 decomposition that disagrees with clang's own
 * AND/OR form and with GCC's own AVX-512-vectorized {@code vcvttps2uqq} loop), and native CPU's
 * raw {@code static_cast} under the host compiler's UB resolution would each produce a different
 * bit pattern at these boundaries. One
 * defined rule is shared by every native lane (CPU, CUDA, Vulkan, and this CPU-MLIR/
 * Hexagon lane) via {@code types/saturating_cast.h} ({@code sd::sd_cast} /
 * {@code sd::saturatingFloatToInt} / {@code sd::SaturatingIntBounds}): NaN -&gt; 0; otherwise
 * truncate toward zero and clamp to {@code [min(Z), max(Z)]}; +-inf saturate; -0 -&gt; 0. Native
 * CPU's {@code assign}/{@code cast} helpers and {@code CpuIRBuilder}'s {@code cpuCastFloatToInt}
 * both emit exactly this rule, with no per-architecture branching left in either, so this
 * test's bit patterns are specified, not whatever a given compiler happens to produce.
 * The test still asks the actual, currently-built native library for the expected
 * value (rather than hand-deriving one here) and compares both a contiguous and a strided input,
 * which is the right parity-test shape for a deterministic rule.
 *
 * <p><b>Protocol, in order:</b>
 * <ol>
 *   <li>Stage the boundary values as {@code DOUBLE} and narrow them to the source dtype with a
 *       direct (non-DSP) {@link INDArray#castTo(DataType)} float-to-float cast -- not the
 *       operation under test, so it is trusted to produce "the representable value at/near this
 *       boundary in {@code sourceType}" without this test hand-deriving per-dtype bit layouts
 *       (this degenerates harmlessly for narrow dtypes: 2^63 in FLOAT16 is already
 *       {@code +Infinity}, so that case folds into the explicit infinity case instead of needing
 *       special handling).</li>
 *   <li>Run the SAME cast eagerly through native (DSP disabled, helpers disabled) on a
 *       contiguous array AND on a stride-2 view carrying the identical logical values.</li>
 *   <li>If native disagrees between those two layouts, that is a <b>native</b> bug -- fail here
 *       immediately, naming it as such, and do not proceed to compare the lane against either
 *       variant. Picking whichever side the lane happens to match would hide the real defect
 *       (native needs one defined out-of-range rule in its own cast helper, applied on both
 *       layouts) behind a passing test.</li>
 *   <li>Only when native is self-consistent, compile the cast through the CPU-MLIR lane
 *       (segment-backend override, same mechanism as {@link CpuMlirKernelExprLaneParityTest})
 *       and assert the lane is bit-exact with native's single agreed value, again on both
 *       layouts.</li>
 * </ol>
 *
 * <p>Comparisons use {@link INDArray#getLong(long...)} as a raw bit container (not a numeric
 * value): for unsigned destination dtypes (UINT8/16/32/64) Java has no unsigned primitive, and
 * the established convention in this codebase is that the returned {@code long} is the
 * reinterpreted bit pattern, so {@code ==} on it is bit-for-bit equality regardless of signed vs
 * unsigned interpretation -- exactly the "bit-exact" property this test exists to check.
 */
class CpuMlirCastExactnessTest {

    private static final String MLIR_CPU = "MLIR CPU JIT";
    private static final int REPORTED_MISMATCHES = 8;

    private static volatile boolean anyLaneGenerated = false;

    /** Separate from {@link #anyLaneGenerated}: a passing integer-destination sweep must
     * not mask a coverage gap in the narrowing-into-HALF/BFLOAT16 sweep below. */
    private static volatile boolean anyNarrowFloatLaneGenerated = false;

    /** Every float dtype the CAST lane must bind as a source. */
    private static final DataType[] SOURCE_TYPES = {
            DataType.FLOAT, DataType.DOUBLE, DataType.FLOAT16, DataType.BFLOAT16
    };

    /** Every integer dtype CAST can target (UINT64 on x86 is the motivating case: see
     * the class javadoc). */
    private static final DataType[] DEST_TYPES = {
            DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64,
            DataType.UINT8, DataType.UINT16, DataType.UINT32, DataType.UINT64
    };

    /** One case per (source dtype, destination dtype) pair. */
    static final class CastCase {
        final DataType source;
        final DataType dest;

        CastCase(DataType source, DataType dest) {
            this.source = source;
            this.dest = dest;
        }

        @Override
        public String toString() {
            return source + "->" + dest;
        }
    }

    static Stream<CastCase> castCases() {
        List<CastCase> cases = new ArrayList<>();
        for (DataType source : SOURCE_TYPES) {
            for (DataType dest : DEST_TYPES) {
                cases.add(new CastCase(source, dest));
            }
        }
        return cases.stream();
    }

    /**
     * 2^63 and 2^64 bracket the signed/unsigned 64-bit integer range; the ulp-below values probe
     * the exact threshold where the x86 OR-idiom, GCC's scalar {@code btc}-based sequence, and
     * AVX-512's {@code vcvttps2uqq} all disagree. 1e30/-1e30 are far out of range for every
     * destination dtype here. -0.5/-5 probe round-toward-zero at a sub-unit and small negative
     * magnitude (including the negative-to-unsigned case, where C++ leaves the result
     * implementation-defined). NaN/+-inf probe the float-to-int paths that are undefined
     * behavior in C++ and therefore whatever the actual compiled native binary happens to do.
     */
    private static double[] boundaryDoubles() {
        double twoPow63 = Math.pow(2, 63);
        double twoPow64 = Math.pow(2, 64);
        return new double[]{
                Math.nextDown(twoPow63), twoPow63,
                Math.nextDown(twoPow64), twoPow64,
                1e30, -0.5, -5.0, -1e30,
                Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY
        };
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("castCases")
    void castIsExactAgainstNative(CastCase c) {
        // The CPU-MLIR lane is a CPU-only path (CpuIRBuilder/MlirCpuGraphBackend); running this
        // under CUDA would exercise Triton instead and the override below would never resolve.
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");

        double[] boundaries = boundaryDoubles();
        int n = boundaries.length;

        // .reshape() is explicit (not trusted from Nd4j.create(double[])'s default shape) to
        // guarantee the rank-1 [n] layout the placeholder below is declared with.
        INDArray sourceContiguous = Nd4j.create(boundaries).reshape(n).castTo(c.source);

        // Every other slot of a 2n-wide contiguous buffer, then sliced with a stride-2 interval:
        // a genuine non-unit-stride view (never ews()/elementWiseStride -- banned, unreliable for
        // views; stride(0) is checked directly) sharing the same logical values as the
        // contiguous array above, to probe native's own contiguous-vs-strided CAST consistency.
        double[] wide = new double[2 * n];
        for (int i = 0; i < n; i++) {
            wide[2 * i] = boundaries[i];
            wide[2 * i + 1] = 0.0;
        }
        INDArray sourceStrided =
                Nd4j.create(wide).reshape(2 * n).castTo(c.source).get(NDArrayIndex.interval(0, 2, 2 * n));
        assertEquals(2, sourceStrided.stride(0),
                c + ": test harness bug -- expected a genuine stride-2 view from NDArrayIndex.interval, "
                        + "not a collapsed/copied stride-1 array; the strided-vs-contiguous comparison below "
                        + "would be meaningless if this array were secretly contiguous.");

        INDArray nativeContiguous = nativeCast(c, sourceContiguous);
        INDArray nativeStrided = nativeCast(c, sourceStrided);
        assertNativeSelfConsistent(c, boundaries, nativeContiguous, nativeStrided);

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            buildCastGraph(sd, c, n);

            // Warm-up: compiles the plan (no override installed yet) so there is a handle and
            // segment list to override below.
            sd.output(inputs(sourceContiguous), "out");
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, c + " warm-up before MLIR override");
            DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
            for (int i = 0; i < handle.numSegments(); i++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                handle.invalidateSegmentCache(i);
            }

            // The call that first recompiles under the override only warms up and compiles
            // the segment; it does not itself run the MLIR lane. Settle on a call proven to
            // have actually executed it before asserting on the output.
            INDArray laneContiguous = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(inputs(sourceContiguous), "out").get("out"), c + " contiguous");
            assertBitExactInts(c, "contiguous", boundaries, nativeContiguous, laneContiguous);
            if (hasCompiledMlirSegment(handle)) {
                anyLaneGenerated = true;
            }

            INDArray laneStrided = executeStridedOnMlir(sd, sourceStrided, c + " strided");
            assertBitExactInts(c, "strided", boundaries, nativeContiguous, laneStrided);
            if (hasCompiledMlirSegment(sd.dsp())) {
                anyLaneGenerated = true;
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static boolean hasCompiledMlirSegment(DspHandle handle) {
        for (int i = 0; i < handle.numSegments(); i++) {
            String backend = handle.segmentCompiledBackend(i);
            if (backend != null && backend.contains("MLIR")) {
                return true;
            }
        }
        return false;
    }

    /**
     * Passing a strided view after a contiguous array switches DSP to a distinct stride-keyed
     * native plan handle (redispatchForCurrentShapes), so pin MLIR_CPU on that active handle too
     * and settle until the strided view genuinely executes through the CPU-MLIR lane.
     */
    private static INDArray executeStridedOnMlir(SameDiff sd, INDArray sourceStrided, String context) {
        sd.output(inputs(sourceStrided), "out");
        DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, context + " warm-up before MLIR override");
        DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
        for (int i = 0; i < handle.numSegments(); i++) {
            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
            handle.invalidateSegmentCache(i);
        }
        return DspPlanCompilation.executeUntilLaneExecuted(handle,
                () -> sd.output(inputs(sourceStrided), "out").get("out"), context);
    }

    /**
     * At least one (source, dest) pair in {@link #castCases()} must actually compile through the
     * CPU-MLIR lane. If the whole class passes on bit-exactness alone because every case either
     * declined or was claimed by another backend ahead of it, that is a coverage gap to escalate,
     * not a silent pass. This is {@code @AfterAll} (not {@code @Test}): JUnit 5's default
     * method-execution order is deterministic but NOT alphabetical and must never be relied
     * upon, so a standalone {@code @Test} sentinel could run before any {@code castCases()}
     * invocation ever set the flag. {@code @AfterAll} runs after every test method in this
     * class, including every parameterized {@code castIsExactAgainstNative} invocation,
     * regardless of declaration or execution order.
     */
    @AfterAll
    static void atLeastOneLaneRan() {
        if (Nd4j.backends().isCudaAvailable()) {
            return;
        }
        assertTrue(anyLaneGenerated,
                "no case in castCases() ever actually compiled through the CPU-MLIR lane "
                        + "(MlirCpuGraphBackend) -- either the backend never resolved on this build, or "
                        + "canResolveSegment's explicit-override admission (GraphBackendRequest."
                        + "explicitSegmentOverride) regressed. Run castIsExactAgainstNative first.");
    }

    // ── Harness ─────────────────────────────────────────────────────────────────

    private static void buildCastGraph(SameDiff sd, CastCase c, long n) {
        SDVariable x = sd.placeHolder("x", c.source, n);
        sd.castTo(x, c.dest).rename("out");
        sd.setOutputs("out");
    }

    private static Map<String, INDArray> inputs(INDArray x) {
        Map<String, INDArray> placeholders = new HashMap<>();
        placeholders.put("x", x);
        return placeholders;
    }

    /**
     * Eager, no-DSP, helpers-off native CAST -- the oracle this test and the lane are both
     * measured against. CAST has no oneDNN/ACL PLATFORM_IMPL override, so unlike the elementwise
     * lane parity test there is no separate "default helpers" reference needed here.
     */
    private static INDArray nativeCast(CastCase c, INDArray source) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Environment env = Nd4j.getEnvironment();
        boolean helpersWereAllowed = env.helpersAllowed();
        env.allowHelpers(false);
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            buildCastGraph(reference, c, source.length());
            return reference.output(inputs(source), "out").get("out").dup();
        } finally {
            env.allowHelpers(helpersWereAllowed);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * Fails loudly, and distinctly from {@link #assertBitExactInts}, when native itself
     * disagrees between layouts: see the class Javadoc for why this must stop here rather than
     * let the lane comparison silently pick a side.
     */
    private static void assertNativeSelfConsistent(CastCase c, double[] boundaries,
                                                     INDArray contiguous, INDArray strided) {
        StringBuilder report = new StringBuilder();
        int mismatches = 0;
        final long[] contiguousWords = elementWords(contiguous);
        final long[] stridedWords = elementWords(strided);
        for (int i = 0; i < boundaries.length; i++) {
            long cv = contiguousWords[i];
            long sv = stridedWords[i];
            if (!wordsAgree(contiguous.dataType(), cv, sv)) {
                if (mismatches++ < REPORTED_MISMATCHES) {
                    report.append("\n  [").append(i).append("] input=").append(boundaries[i])
                            .append(" native(contiguous)=0x").append(Long.toHexString(cv))
                            .append(" native(strided)=0x").append(Long.toHexString(sv));
                }
            }
        }
        if (mismatches > 0) {
            fail(c + ": NATIVE BUG, not a lane bug -- native's own CPU CAST disagrees between a "
                    + "contiguous and a stride-2 input carrying the same logical values, in "
                    + mismatches + "/" + boundaries.length + " elements. The CPU-MLIR lane has no single "
                    + "value to match until native's own cast helper defines one out-of-range rule and "
                    + "applies it on both layouts; do not weaken this assertion by comparing the lane "
                    + "against whichever native variant happens to agree with it." + report);
        }
    }

    private static void assertBitExactInts(CastCase c, String layout, double[] boundaries,
                                             INDArray expected, INDArray actual) {
        StringBuilder report = new StringBuilder();
        int mismatches = 0;
        assertEquals(expected.dataType(), actual.dataType(), c + " (" + layout + "): output dtype");
        final long[] expectedWords = elementWords(expected);
        final long[] actualWords = elementWords(actual);
        for (int i = 0; i < boundaries.length; i++) {
            long e = expectedWords[i];
            long a = actualWords[i];
            if (!wordsAgree(expected.dataType(), e, a)) {
                if (mismatches++ < REPORTED_MISMATCHES) {
                    report.append("\n  [").append(i).append("] input=").append(boundaries[i])
                            .append(" native=0x").append(Long.toHexString(e))
                            .append(" MLIR CPU JIT=0x").append(Long.toHexString(a));
                }
            }
        }
        if (mismatches > 0) {
            fail(c + " (" + layout + "): CPU-MLIR lane is not bit-exact with native in "
                    + mismatches + "/" + boundaries.length + " elements:" + report);
        }
    }

    /**
     * Every element as the word this test compares. An integer or BOOL element is its own value
     * ({@code getLong}, the raw container the class Javadoc describes). A float element is its stored
     * word ({@link KernelCatalogComparison#storageWords}), so a float destination is compared on its
     * bits, never on {@code getLong}'s truncated integer value, which hid every fractional bit and every NaN.
     */
    private static long[] elementWords(INDArray array) {
        if (array.dataType().isFPType()) return KernelCatalogComparison.storageWords(array);
        final int n = (int) array.length();
        final long[] words = new long[n];
        for (int i = 0; i < n; i++) words[i] = array.getLong(i);
        return words;
    }

    /**
     * An integer or BOOL destination's words are equal. A float destination's words agree under the
     * parity oracle ({@link KernelCatalogComparison#storageWordsAgree}): a float-to-float CAST is
     * VALUE_COMPUTE (ADR-0154 Rule 1 and the 2026-11-28 cast ruling), so a NaN narrows to a NaN of any
     * payload and sign. Every other word, ±Inf and overflow-to-Inf included, is exact.
     */
    private static boolean wordsAgree(DataType dtype, long expected, long actual) {
        return dtype.isFPType() ? KernelCatalogComparison.storageWordsAgree(dtype, expected, actual)
                : expected == actual;
    }

    // ── CPU-MLIR narrowing-into-HALF/BFLOAT16 special-value parity ──────

    /**
     * Every float dtype a narrowing CAST into HALF/BFLOAT16 must bind as a source, for the
     * special-value narrowing path. A plain {@code arith::TruncFOp} lets MLIR's APFloat
     * constant-folder rewrite a NaN, which is free under ADR-0154 Rule 1 (a NaN must stay a NaN, of
     * any payload and sign). It must also keep native's overflow-to-infinity rounding and every
     * finite word exact. CPU-MLIR routes every such narrowing TruncFOp through
     * {@code kernelspec::kspecTruncFDeviceNan} (MlirNarrowing.h).
     */
    private static final DataType[] NARROW_FLOAT_SOURCE_TYPES = {DataType.FLOAT, DataType.DOUBLE};

    /** Every narrow float dtype a CAST can target for the special-value narrowing regression guard. */
    private static final DataType[] NARROW_FLOAT_DEST_TYPES = {DataType.HALF, DataType.BFLOAT16};

    static Stream<CastCase> floatNarrowCases() {
        List<CastCase> cases = new ArrayList<>();
        for (DataType source : NARROW_FLOAT_SOURCE_TYPES) {
            for (DataType dest : NARROW_FLOAT_DEST_TYPES) {
                cases.add(new CastCase(source, dest));
            }
        }
        return cases.stream();
    }

    /**
     * +NaN, -NaN and the quiet- and signalling-payload NaNs (bit 51 is binary64's quiet bit) probe
     * that every NaN narrows to a NaN on both sides. The NaN's payload and sign are free (ADR-0154
     * Rule 1), and a NaN that became a number fails. +-Infinity and 1e5 / -1e5 (finite in BFLOAT16,
     * which shares FLOAT's exponent range, but far past HALF's 65504 finite max) probe the
     * ordinary, non-NaN overflow-to-infinity rounding path side by side with the NaN path, on
     * the same destination types -- a path this fix does not touch, so it must stay unchanged.
     */
    private static double[] narrowingSpecialValues() {
        double negativeNan = Double.longBitsToDouble(0xFFF8000000000000L);
        double quietPayloadNan = Double.longBitsToDouble(0x7FF8000000000001L);
        double signalingPayloadNan = Double.longBitsToDouble(0x7FF0000000000001L);
        return new double[]{
                Double.NaN, negativeNan, quietPayloadNan, signalingPayloadNan,
                Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY,
                1e5, -1e5
        };
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("floatNarrowCases")
    void castIsExactAgainstNativeForNarrowFloat(CastCase c) {
        // The CPU-MLIR lane is a CPU-only path (CpuIRBuilder/MlirCpuGraphBackend); running this
        // under CUDA would exercise Triton instead and the override below would never resolve.
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");

        double[] boundaries = narrowingSpecialValues();
        int n = boundaries.length;

        // .reshape() is explicit (not trusted from Nd4j.create(double[])'s default shape) to
        // guarantee the rank-1 [n] layout the placeholder below is declared with.
        INDArray sourceContiguous = Nd4j.create(boundaries).reshape(n).castTo(c.source);

        // Every other slot of a 2n-wide contiguous buffer, then sliced with a stride-2 interval:
        // a genuine non-unit-stride view (never ews()/elementWiseStride -- banned, unreliable for
        // views; stride(0) is checked directly) sharing the same logical values as the
        // contiguous array above, to probe native's own contiguous-vs-strided CAST consistency.
        double[] wide = new double[2 * n];
        for (int i = 0; i < n; i++) {
            wide[2 * i] = boundaries[i];
            wide[2 * i + 1] = 0.0;
        }
        INDArray sourceStrided =
                Nd4j.create(wide).reshape(2 * n).castTo(c.source).get(NDArrayIndex.interval(0, 2, 2 * n));
        assertEquals(2, sourceStrided.stride(0),
                c + ": test harness bug -- expected a genuine stride-2 view from NDArrayIndex.interval, "
                        + "not a collapsed/copied stride-1 array; the strided-vs-contiguous comparison below "
                        + "would be meaningless if this array were secretly contiguous.");

        INDArray nativeContiguous = nativeCast(c, sourceContiguous);
        INDArray nativeStrided = nativeCast(c, sourceStrided);
        assertNativeSelfConsistent(c, boundaries, nativeContiguous, nativeStrided);

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            buildCastGraph(sd, c, n);

            // Warm-up: compiles the plan (no override installed yet) so there is a handle and
            // segment list to override below.
            sd.output(inputs(sourceContiguous), "out");
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, c + " warm-up before MLIR override");
            DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
            for (int i = 0; i < handle.numSegments(); i++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                handle.invalidateSegmentCache(i);
            }

            // The call that first recompiles under the override only warms up and compiles
            // the segment; it does not itself run the MLIR lane. Settle on a call proven to
            // have actually executed it before asserting on the output.
            INDArray laneContiguous = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(inputs(sourceContiguous), "out").get("out"), c + " contiguous");
            assertBitExactInts(c, "contiguous", boundaries, nativeContiguous, laneContiguous);
            if (hasCompiledMlirSegment(handle)) {
                anyNarrowFloatLaneGenerated = true;
            }

            INDArray laneStrided = executeStridedOnMlir(sd, sourceStrided, c + " strided");
            assertBitExactInts(c, "strided", boundaries, nativeContiguous, laneStrided);
            if (hasCompiledMlirSegment(sd.dsp())) {
                anyNarrowFloatLaneGenerated = true;
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * At least one (source, dest) pair in {@link #floatNarrowCases()} must actually compile
     * through the CPU-MLIR lane -- mirroring {@link #atLeastOneLaneRan()} for the
     * narrowing-into-HALF/BFLOAT16 cases specifically, with its own flag ({@link
     * #anyNarrowFloatLaneGenerated}) so a passing integer-destination sweep cannot mask a
     * coverage gap here. {@code @AfterAll} (not {@code @Test}, see {@link #atLeastOneLaneRan()}):
     * JUnit 5's method order is not alphabetical and must never be relied upon.
     */
    @AfterAll
    static void atLeastOneNarrowFloatLaneRan() {
        if (Nd4j.backends().isCudaAvailable()) {
            return;
        }
        assertTrue(anyNarrowFloatLaneGenerated,
                "no case in floatNarrowCases() ever actually compiled through the CPU-MLIR lane "
                        + "(MlirCpuGraphBackend) -- either the backend never resolved on this build, or "
                        + "canResolveSegment's explicit-override admission (GraphBackendRequest."
                        + "explicitSegmentOverride) regressed. Run castIsExactAgainstNativeForNarrowFloat first.");
    }

    // ── CPU-MLIR int-to-int wrap CAST parity ───────────────────────────────────

    /**
     * Guards the int-to-int narrowing CAST rule CpuIRBuilder's local int-to-int (and
     * BOOL-source) emission must agree with bit-for-bit against native's own CAST
     * (two's-complement truncation, never saturation -- unlike the float-to-int boundary
     * rule above). Native CPU/CUDA CAST and the CPU-MLIR lane must produce the exact same
     * wrapped bits at the 8/16/32-bit truncation boundaries regardless of whether the lane's
     * emission is a one-off local sequence or the shared {@code kernelspec::composeIntegerWrap}
     * (ConversionCompositions.h) composition; this is a black-box bit-exactness regression
     * guard, independent of which of those two shapes the emission takes.
     */
    private static final DataType[] INT_WRAP_SOURCE_TYPES = {
            DataType.INT64, DataType.INT32, DataType.INT16, DataType.UINT32, DataType.UINT64
    };

    /** Every narrower integer dtype CAST can target for the wrap-rule regression guard. */
    private static final DataType[] INT_WRAP_DEST_TYPES = {
            DataType.INT8, DataType.INT16, DataType.INT32, DataType.UINT8, DataType.UINT16
    };

    static Stream<CastCase> intWrapCases() {
        List<CastCase> cases = new ArrayList<>();
        for (DataType source : INT_WRAP_SOURCE_TYPES) {
            for (DataType dest : INT_WRAP_DEST_TYPES) {
                if (source == dest) continue;
                cases.add(new CastCase(source, dest));
            }
        }
        return cases.stream();
    }

    /**
     * Longs that bracket the 8/16/32-bit two's-complement truncation boundaries (the
     * ulp-above/-below values probe where wraparound actually flips the sign bit of the
     * narrower destination), plus 0/+-1 and the 0xFF/0xFFFF unsigned-byte/short rollover
     * points. Each is staged as a LONG and narrowed with a direct (non-DSP)
     * {@link INDArray#castTo(DataType)} into the case's own source dtype -- not the operation
     * under test -- exactly mirroring {@link #boundaryDoubles()}'s protocol.
     */
    private static long[] boundaryLongs() {
        return new long[]{
                0L, 1L, -1L,
                Byte.MAX_VALUE, Byte.MIN_VALUE, (long) Byte.MAX_VALUE + 1, (long) Byte.MIN_VALUE - 1,
                Short.MAX_VALUE, Short.MIN_VALUE, (long) Short.MAX_VALUE + 1, (long) Short.MIN_VALUE - 1,
                Integer.MAX_VALUE, Integer.MIN_VALUE, (long) Integer.MAX_VALUE + 1, (long) Integer.MIN_VALUE - 1,
                255L, 256L, 65535L, 65536L
        };
    }

    private static double[] toDoubleArray(long[] values) {
        double[] result = new double[values.length];
        for (int i = 0; i < values.length; i++) result[i] = (double) values[i];
        return result;
    }

    private static double[] toDoubleArray(boolean[] values) {
        double[] result = new double[values.length];
        for (int i = 0; i < values.length; i++) result[i] = values[i] ? 1.0 : 0.0;
        return result;
    }

    private static volatile boolean anyIntWrapLaneGenerated = false;

    @ParameterizedTest(name = "{0}")
    @MethodSource("intWrapCases")
    void castIsExactForIntegerWrap(CastCase c) {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");

        long[] boundaries = boundaryLongs();
        int n = boundaries.length;

        INDArray sourceContiguous = Nd4j.createFromArray(boundaries).reshape(n).castTo(c.source);

        long[] wide = new long[2 * n];
        for (int i = 0; i < n; i++) {
            wide[2 * i] = boundaries[i];
            wide[2 * i + 1] = 0L;
        }
        INDArray sourceStrided =
                Nd4j.createFromArray(wide).reshape(2 * n).castTo(c.source).get(NDArrayIndex.interval(0, 2, 2 * n));
        assertEquals(2, sourceStrided.stride(0),
                c + ": test harness bug -- expected a genuine stride-2 view from NDArrayIndex.interval, "
                        + "not a collapsed/copied stride-1 array.");

        INDArray nativeContiguous = nativeCast(c, sourceContiguous);
        INDArray nativeStrided = nativeCast(c, sourceStrided);
        double[] boundariesForReport = toDoubleArray(boundaries);
        assertNativeSelfConsistent(c, boundariesForReport, nativeContiguous, nativeStrided);

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            buildCastGraph(sd, c, n);

            sd.output(inputs(sourceContiguous), "out");
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, c + " warm-up before MLIR override");
            DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
            for (int i = 0; i < handle.numSegments(); i++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                handle.invalidateSegmentCache(i);
            }

            INDArray laneContiguous = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(inputs(sourceContiguous), "out").get("out"), c + " contiguous");
            assertBitExactInts(c, "contiguous", boundariesForReport, nativeContiguous, laneContiguous);
            if (hasCompiledMlirSegment(handle)) {
                anyIntWrapLaneGenerated = true;
            }

            INDArray laneStrided = executeStridedOnMlir(sd, sourceStrided, c + " strided");
            assertBitExactInts(c, "strided", boundariesForReport, nativeContiguous, laneStrided);
            if (hasCompiledMlirSegment(sd.dsp())) {
                anyIntWrapLaneGenerated = true;
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @AfterAll
    static void atLeastOneIntWrapLaneRan() {
        if (Nd4j.backends().isCudaAvailable()) {
            return;
        }
        assertTrue(anyIntWrapLaneGenerated,
                "no case in intWrapCases() ever actually compiled through the CPU-MLIR lane "
                        + "(MlirCpuGraphBackend) -- either the backend never resolved on this build, or "
                        + "canResolveSegment's explicit-override admission (GraphBackendRequest."
                        + "explicitSegmentOverride) regressed. Run castIsExactForIntegerWrap first.");
    }

    // ── CPU-MLIR CAST-to-BOOL (truthiness) parity ──────────────────────────────

    /**
     * Guards the duplicate-truthiness-definition fix: CpuKernelExprLane.cpp's
     * {@code cpuLaneTruthy} (used for BOOL-destination CAST and for any lowering that needs
     * a truth value) and native's own CAST-to-BOOL must agree on "nonzero -&gt; true", including
     * the two cases a naive raw-bit truthy check gets wrong: NaN (numerically nonzero, so
     * true, even though some "is this bit pattern all-zero" checks would call it ambiguous)
     * and -0.0 (numerically equal to +0.0, so false, even though its sign bit is set).
     */
    private static final DataType[] BOOL_DEST_SOURCE_TYPES = {
            DataType.INT32, DataType.INT64, DataType.FLOAT, DataType.DOUBLE, DataType.UINT32
    };

    static Stream<CastCase> boolDestCases() {
        List<CastCase> cases = new ArrayList<>();
        for (DataType source : BOOL_DEST_SOURCE_TYPES) cases.add(new CastCase(source, DataType.BOOL));
        return cases.stream();
    }

    /** 0 and -0.0 probe the exact-zero/negative-zero truthiness boundary; +-1/+-2 probe
     *  ordinary nonzero truthiness; NaN and +-Infinity probe that a nonzero-but-unusual
     *  float value is still true. Integral source dtypes narrow these losslessly except for
     *  NaN/Infinity, which saturate to a large-magnitude (still nonzero, still true) integer
     *  under the trusted staging cast -- the truthiness outcome for those cases is unaffected. */
    private static double[] truthinessValues() {
        return new double[]{
                0.0, Double.longBitsToDouble(0x8000000000000000L) /* -0.0 */,
                1.0, -1.0, 2.0, -2.0,
                Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY
        };
    }

    private static volatile boolean anyBoolDestLaneGenerated = false;

    @ParameterizedTest(name = "{0}")
    @MethodSource("boolDestCases")
    void castIsExactForBoolDestination(CastCase c) {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");

        double[] boundaries = truthinessValues();
        int n = boundaries.length;

        INDArray sourceContiguous = Nd4j.create(boundaries).reshape(n).castTo(c.source);

        double[] wide = new double[2 * n];
        for (int i = 0; i < n; i++) {
            wide[2 * i] = boundaries[i];
            wide[2 * i + 1] = 0.0;
        }
        INDArray sourceStrided =
                Nd4j.create(wide).reshape(2 * n).castTo(c.source).get(NDArrayIndex.interval(0, 2, 2 * n));
        assertEquals(2, sourceStrided.stride(0),
                c + ": test harness bug -- expected a genuine stride-2 view from NDArrayIndex.interval, "
                        + "not a collapsed/copied stride-1 array.");

        INDArray nativeContiguous = nativeCast(c, sourceContiguous);
        INDArray nativeStrided = nativeCast(c, sourceStrided);
        assertNativeSelfConsistent(c, boundaries, nativeContiguous, nativeStrided);

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            buildCastGraph(sd, c, n);

            sd.output(inputs(sourceContiguous), "out");
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, c + " warm-up before MLIR override");
            DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
            for (int i = 0; i < handle.numSegments(); i++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                handle.invalidateSegmentCache(i);
            }

            INDArray laneContiguous = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(inputs(sourceContiguous), "out").get("out"), c + " contiguous");
            assertBitExactInts(c, "contiguous", boundaries, nativeContiguous, laneContiguous);
            if (hasCompiledMlirSegment(handle)) {
                anyBoolDestLaneGenerated = true;
            }

            INDArray laneStrided = executeStridedOnMlir(sd, sourceStrided, c + " strided");
            assertBitExactInts(c, "strided", boundaries, nativeContiguous, laneStrided);
            if (hasCompiledMlirSegment(sd.dsp())) {
                anyBoolDestLaneGenerated = true;
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @AfterAll
    static void atLeastOneBoolDestLaneRan() {
        if (Nd4j.backends().isCudaAvailable()) {
            return;
        }
        assertTrue(anyBoolDestLaneGenerated,
                "no case in boolDestCases() ever actually compiled through the CPU-MLIR lane "
                        + "(MlirCpuGraphBackend) -- either the backend never resolved on this build, or "
                        + "canResolveSegment's explicit-override admission (GraphBackendRequest."
                        + "explicitSegmentOverride) regressed. Run castIsExactForBoolDestination first.");
    }

    // ── CPU-MLIR CAST-from-BOOL parity ──────────────────────────────────────────

    /**
     * Guards CAST-from-BOOL (the other half of the duplicate-truthiness/BOOL-source cast
     * cleanup): native's own convention is {@code true -> 1}, {@code false -> 0} in the
     * destination's own representation, with no truthiness ambiguity on this side (BOOL
     * storage itself is already exactly 0 or 1).
     */
    private static final DataType[] BOOL_SOURCE_DEST_TYPES = {
            DataType.INT32, DataType.INT64, DataType.FLOAT, DataType.DOUBLE
    };

    static Stream<CastCase> boolSourceCases() {
        List<CastCase> cases = new ArrayList<>();
        for (DataType dest : BOOL_SOURCE_DEST_TYPES) cases.add(new CastCase(DataType.BOOL, dest));
        return cases.stream();
    }

    private static volatile boolean anyBoolSourceLaneGenerated = false;

    @ParameterizedTest(name = "{0}")
    @MethodSource("boolSourceCases")
    void castIsExactForBoolSource(CastCase c) {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");

        boolean[] values = {true, false, true, true, false, false, true, false};
        int n = values.length;

        INDArray sourceContiguous = Nd4j.createFromArray(values).reshape(n);

        boolean[] wide = new boolean[2 * n];
        for (int i = 0; i < n; i++) {
            wide[2 * i] = values[i];
            wide[2 * i + 1] = !values[i];
        }
        INDArray sourceStrided =
                Nd4j.createFromArray(wide).reshape(2 * n).get(NDArrayIndex.interval(0, 2, 2 * n));
        assertEquals(2, sourceStrided.stride(0),
                c + ": test harness bug -- expected a genuine stride-2 view from NDArrayIndex.interval, "
                        + "not a collapsed/copied stride-1 array.");

        INDArray nativeContiguous = nativeCast(c, sourceContiguous);
        INDArray nativeStrided = nativeCast(c, sourceStrided);
        double[] boundariesForReport = toDoubleArray(values);
        assertNativeSelfConsistent(c, boundariesForReport, nativeContiguous, nativeStrided);

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            buildCastGraph(sd, c, n);

            sd.output(inputs(sourceContiguous), "out");
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, c + " warm-up before MLIR override");
            DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
            for (int i = 0; i < handle.numSegments(); i++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                handle.invalidateSegmentCache(i);
            }

            INDArray laneContiguous = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(inputs(sourceContiguous), "out").get("out"), c + " contiguous");
            assertBitExactInts(c, "contiguous", boundariesForReport, nativeContiguous, laneContiguous);
            if (hasCompiledMlirSegment(handle)) {
                anyBoolSourceLaneGenerated = true;
            }

            INDArray laneStrided = executeStridedOnMlir(sd, sourceStrided, c + " strided");
            assertBitExactInts(c, "strided", boundariesForReport, nativeContiguous, laneStrided);
            if (hasCompiledMlirSegment(sd.dsp())) {
                anyBoolSourceLaneGenerated = true;
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @AfterAll
    static void atLeastOneBoolSourceLaneRan() {
        if (Nd4j.backends().isCudaAvailable()) {
            return;
        }
        assertTrue(anyBoolSourceLaneGenerated,
                "no case in boolSourceCases() ever actually compiled through the CPU-MLIR lane "
                        + "(MlirCpuGraphBackend) -- either the backend never resolved on this build, or "
                        + "canResolveSegment's explicit-override admission (GraphBackendRequest."
                        + "explicitSegmentOverride) regressed. Run castIsExactForBoolSource first.");
    }
}
