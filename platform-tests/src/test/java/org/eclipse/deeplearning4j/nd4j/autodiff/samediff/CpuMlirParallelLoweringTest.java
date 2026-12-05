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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.controlflow.Select;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RoPEBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedBiasDropoutResidual;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedElementwiseChain;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * CPU-MLIR lane threading: proves that every row kind the CPU-MLIR JIT lowers
 * (MAP, REDUCE-along-axis, NORM, MOMENTS, CAST, Philox random) runs on
 * {@code samediff::Threads}-managed worker threads via {@code sd_mlir_parallel_for}
 * (libnd4j/include/graph/cpu/MlirParallelRuntime.h, wired in through CpuIRBuilder.cpp's
 * beginCpuMlirParallelFor: CpuKernelExprLane.cpp's per-kernel row loop and
 * CpuExprLane::parallelChunks), rather than a single-threaded {@code scf.for}.
 *
 * <p>Two properties are checked per row kind:
 * <ol>
 *   <li><b>Raw-bit parity</b> across several explicit thread counts ({@link #THREAD_COUNTS}),
 *   against eager execution with native platform helpers disabled ({@code Environment.allowHelpers(false)}
 *   and {@code InferenceSession.setDynamicShapePlanEnabled(false)}).
 *   Every row kind here is partition-invariant (no row ever combines with another row -- see
 *   CpuIRBuilder.cpp's emitCpuMlirParallelFor doc comment), so the result must be bit-identical no
 *   matter how many threads {@code samediff::Threads::parallel_for} actually spawns.</li>
 *   <li><b>A performance gate</b> ({@link #perfGateAtRequiredSizes}) at the three sizes AGENTS.md's DSP
 *   benchmarking section requires ([4096], [1,11008], 16M elements), asserting the MLIR CPU JIT lane is
 *   not slower than the same graph executed eagerly with native helpers off.</li>
 * </ol>
 *
 * <p>Sizes are chosen to straddle {@code samediff::ThreadsHelper::numberOfThreads}'s per-thread element
 * floor (empirically >= 1024 elements/thread before it ever resolves more than one thread --
 * see MlirCpuReductionParityTest's whole-array case comment) so that at least one of
 * {@link #THREAD_COUNTS} actually produces a multi-thread split for every size under test, not just a
 * degenerate single-thread execution that would pass trivially.
 *
 * <p><b>Whole-array REDUCE</b> ({@link #wholeArrayReduceBitExactAcrossThreadSettings}) is the row kind
 * most directly exercised by CPU-MLIR lane threading: {@code KernelTemplates.h}'s
 * {@code contiguousChunkedPass} / {@code CpuKernelExprLane.cpp}'s {@code CpuExprLane::parallelChunks}
 * dispatch a whole-array SUM/PROD-class monoid's (sum, mean, norm2) per-chunk folds across real
 * {@code samediff::Threads} worker threads, then run the exact same LINEAR
 * {@code foldMerge} native CPU (reduce_float.hpp) already uses. Unlike the partition-invariant row
 * kinds above, this result genuinely depends on how many chunks {@code ThreadsHelper::numberOfThreads}
 * resolves (floating-point addition is not associative), so both the eager reference and the compiled
 * MLIR run are computed under the <i>same</i> explicit {@code maxMasterThreads} setting per case, at
 * {@code sum}/{@code mean}/{@code max}/{@code norm2}, across {@code FLOAT}/{@code DOUBLE}/
 * {@code HALF}/{@code BFLOAT16}, below and above the per-thread element floor, plus one odd/remainder
 * size ({@link #WHOLE_ARRAY_ODD_COUNT}). {@code max} is not a SUM/PROD-class monoid and is unaffected by
 * CPU-MLIR lane threading (it takes a different dispatch); it is included purely as a
 * regression guard confirming it remains unaffected. A dedicated 16M-element perf gate
 * ({@link #wholeArraySum16MFloat32KeepsNativeThroughputRatio}) follows CastRulePerfGateTest's and
 * DspOpenVinoSingleOpPerfGateTest's shared conventions (10 warm-ups, 30 interleaved timed iterations,
 * median-of-sorted-array, a ratio bound) rather than {@link #perfGateAtRequiredSizes}'s.
 */
@Tag("dsp")
class CpuMlirParallelLoweringTest {

    private static final String MLIR_CPU = "MLIR CPU JIT";

    /** Explicit thread counts swept per row kind: serial, and several real splits. */
    private static final int[] THREAD_COUNTS = {1, 2, 4, 8};

    // DSP applies a segment's effects exactly once per invocation
    // (NativeDynamicShapePlan_segments.cpp's executeSegmentWithSpecificBackend /
    // invocationSatisfiedByWarmup): the call that first warms a segment up after
    // invalidateSegmentCache also compiles it, but defers running the freshly-compiled
    // artifact to the NEXT call rather than executing it a second time in the same call.
    // Two calls after the reset are therefore expected (one warmup-commit, one real
    // backend execution); this bound leaves headroom for a segment that needs more than
    // one settling call.
    private static final int MAX_RECOMPILE_SETTLE_CALLS = 4;

    /** Row lengths straddling ThreadsHelper::numberOfThreads' per-thread element floor. */
    private static final long[] ROW_COUNTS = {64, 512, 1023, 1024, 4096, 16384};


    // W2 MLX regression: every result is checked after the compiled lane actually executes.
    private static void assertMlxReplay(Supplier<SameDiff> factory, Map<String, INDArray> feeds,
                                        String op, String context) {
        LaneUnderTest.MLX.requireRunnable();
        boolean oldDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (INDArray expected = eagerHelpersOff(factory, feeds, "out")) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            try (SameDiff sd = factory.get()) {
                sd.setGraphExecutionMode(LaneUnderTest.MLX.mode);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                assertRawBitEqual(expected, sd.output(feeds, "out").get("out"), context + " warmup");
                DspHandle handle = sd.dsp();
                DspPlanCompilation.requireCompiled(handle, context);
                try (INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                        () -> sd.output(feeds, "out").get("out").dup(),
                        MAX_RECOMPILE_SETTLE_CALLS, context)) {
                    assertRawBitEqual(expected, actual, context + " compiled");
                }
                LaneUnderTest.MLX.assertEmittedInLane(handle, op, "", context);
                // Reuse the SAME data buffer with different contents; no pointer-keyed value cache.
                for (INDArray input : feeds.values()) input.negi();
                try (INDArray changed = eagerHelpersOff(factory, feeds, "out")) {
                    for (int call = 0; call < 3; ++call)
                        assertRawBitEqual(changed, sd.output(feeds, "out").get("out"), context + " rebound " + call);
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(oldDsp);
        }
    }

    @Test
    void mlxStructuralProducerEmptyOperandAndBfloatCastReplay() {
        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 6);
            SDVariable range = sd.range("source", 0.0, 6.0, 1.0, DataType.FLOAT);
            SDVariable empty = sd.constant("empty", Nd4j.create(DataType.FLOAT, 0));
            SDVariable joined = sd.concat(0, empty, range.mul(2.0).add(x));
            joined.castTo(DataType.BFLOAT16).castTo(DataType.FLOAT).rename("out");
            return sd;
        };
        try (INDArray x = Nd4j.createFromArray(1.00390625f, -1.00390625f, 3.0f, 0.0f, -0.0f, 7.25f)) {
            assertMlxReplay(factory, Map.of("x", x), "cast", "MLX source/empty/BF16");
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"FLOAT", "HALF", "BFLOAT16", "DOUBLE", "LONG"})
    void mlxNonBooleanRawPredicateTruthiness(String typeName) {
        DataType predicateType = DataType.valueOf(typeName);
        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable p = sd.placeHolder("p", predicateType, 6);
            SDVariable yes = sd.constant("yes", Nd4j.createFromArray(1.f, 2.f, 3.f, 4.f, 5.f, 6.f));
            SDVariable no = sd.constant("no", Nd4j.createFromArray(-1.f, -2.f, -3.f, -4.f, -5.f, -6.f));
            new Select(sd, new SDVariable[]{p, yes, no}).outputVariable().rename("out");
            return sd;
        };
        float tiny = predicateType == DataType.BFLOAT16 ? Float.intBitsToFloat(0x00010000)
                : predicateType == DataType.HALF ? Float.intBitsToFloat(0x33800000) : Float.MIN_VALUE;
        try (INDArray source = predicateType == DataType.LONG
                ? Nd4j.createFromArray(0L, 1L, -1L, Long.MIN_VALUE, Long.MAX_VALUE, 0L)
                : predicateType == DataType.DOUBLE
                ? Nd4j.createFromArray(0.d, -0.d, Double.MIN_VALUE, -Double.MIN_VALUE, Double.NaN, Double.POSITIVE_INFINITY)
                : Nd4j.createFromArray(0.f, -0.f, tiny, -tiny, Float.NaN, Float.POSITIVE_INFINITY);
             INDArray predicate = source.dataType() == predicateType ? source.dup() : source.castTo(predicateType)) {
            assertMlxReplay(factory, Map.of("p", predicate), "select", "MLX truthiness " + typeName);
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"forward", "backward", "cached"})
    void mlxRotationUsesRowProgramsAndBindings(String variant) {
        for (int mode : new int[]{0, 1}) {
            Supplier<SameDiff> factory = () -> {
                SameDiff sd = SameDiff.create();
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 2, 8);
                SDVariable out;
                if (variant.equals("cached")) {
                    SDVariable cos = sd.constant("cos", Nd4j.linspace(DataType.FLOAT, 0.25, 0.125, 24).reshape(2, 3, 4));
                    SDVariable sin = sd.constant("sin", Nd4j.linspace(DataType.FLOAT, -0.25, 0.0625, 24).reshape(2, 3, 4));
                    out = new FusedRoPE(sd, x, cos, sin, mode).outputVariable();
                } else if (variant.equals("backward")) {
                    out = new RoPEBp(sd, x.mul(17.0), x, mode, 3, 4, 10000.0, 0.5).outputVariable();
                } else {
                    out = new RoPE(sd, x, mode, 3, 4, 10000.0, 0.5).outputVariable();
                }
                out.rename("out");
                return sd;
            };
            String op = variant.equals("cached") ? "fused_rope" : variant.equals("backward") ? "rope_bp" : "rope";
            try (INDArray x = Nd4j.linspace(DataType.FLOAT, 0.5, 0.125, 96).reshape(2, 3, 2, 8)) {
                assertMlxReplay(factory, Map.of("x", x), op, "MLX rotation " + variant + " mode=" + mode);
            }
        }
    }

    @Test
    void mlxFusedBiasAccumulatesBeforeBfloatNarrow() {
        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.BFLOAT16, 4);
            SDVariable bias = sd.constant("bias", Nd4j.createFromArray(0.00390625f, 0.00390625f, 0.00390625f, 0.00390625f).castTo(DataType.BFLOAT16));
            new FusedBiasDropoutResidual(sd, x, bias, x.neg(), 0.0, 123L, false).outputVariable().rename("out");
            return sd;
        };
        try (INDArray x = Nd4j.ones(DataType.BFLOAT16, 4)) {
            assertMlxReplay(factory, Map.of("x", x), "fused_bias_dropout_residual", "MLX BF16 fused bias rounding");
        }
    }

    private static Environment env() {
        return Nd4j.getEnvironment();
    }

    private static void withThreadCount(int threadCount, Runnable body) {
        Environment env = env();
        int previousMaxMasterThreads = env.maxMasterThreads();
        try {
            env.setMaxMasterThreads(threadCount);
            body.run();
        } finally {
            env.setMaxMasterThreads(previousMaxMasterThreads);
        }
    }

    private static INDArray eagerHelpersOff(Supplier<SameDiff> graphFactory,
                                             Map<String, INDArray> feeds, String outputName) {
        Environment env = env();
        boolean previousHelpersAllowed = env.helpersAllowed();
        boolean previousDspEnabled = InferenceSession.isDynamicShapePlanEnabled();
        env.allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = graphFactory.get()) {
            return sd.output(feeds, outputName).get(outputName).dup();
        } finally {
            env.allowHelpers(previousHelpersAllowed);
            InferenceSession.setDynamicShapePlanEnabled(previousDspEnabled);
        }
    }

    /**
     * Runs {@code graphFactory} through DSP, forces every segment onto the MLIR CPU JIT backend
     * (the resolver never picks it unless explicitly asked), and returns the
     * output after the override has taken effect.
     */
    private static INDArray compiledMlirCpu(Supplier<SameDiff> graphFactory,
                                             Map<String, INDArray> feeds, String outputName, String context) {
        return compiledMlirCpu(graphFactory, feeds, outputName, context, null);
    }

    private static INDArray compiledMlirCpu(Supplier<SameDiff> graphFactory,
                                             Map<String, INDArray> feeds, String outputName, String context,
                                             String requiredCompiledOp) {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = graphFactory.get()) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            // The warm-up only has to produce a compiled plan handle with populated segments;
            // its output is never read (DspPlanCompilation#executeUntilLaneExecuted below
            // re-executes after the MLIR override + invalidate). It runs in the plan's own
            // mode: forcing a foreign lane such as OPENVINO fails closed whenever that lane
            // declines an op, which says nothing about the MLIR CPU JIT lane under test.
            sd.output(feeds, outputName).get(outputName);

            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, context + " warm-up before MLIR override");
            DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);

            // invalidateSegmentCache resets every segment's native execution counter to 0
            // (DspSegmentLifecycle.h / NativeDynamicShapePlan::invalidateSegmentCache).
            for (int i = 0; i < handle.numSegments(); i++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                handle.invalidateSegmentCache(i);
            }

            // DSP applies a segment's effects exactly once per invocation
            // (NativeDynamicShapePlan_segments.cpp's executeSegmentWithSpecificBackend /
            // invocationSatisfiedByWarmup): the very next output() call after the override +
            // invalidate above only commits that call's slot-by-slot warmup output and defers
            // running the freshly-recompiled MLIR artifact to the call after that. A single
            // post-invalidate call's return value would therefore be the pre-MLIR warmup
            // dispatch, not the MLIR-compiled kernel's own output -- every caller of this shared
            // helper (dozens of test methods in this file) would silently stop exercising the
            // MLIR-compiled path and compare slot-by-slot native output against the oracle
            // instead. DspPlanCompilation#executeUntilLaneExecuted is the shared (bounded) settle
            // loop: it repeats until every segment's own execution counter proves the compiled
            // MLIR artifact actually ran, not merely that it compiled, and fails closed rather
            // than silently handing back a warmup-only result.
            INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(feeds, outputName).get(outputName).dup(),
                    MAX_RECOMPILE_SETTLE_CALLS, context);

            boolean compiledByMlir = false;
            boolean requiredOpEmitted = requiredCompiledOp == null;
            StringBuilder backends = new StringBuilder();
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                backends.append(i).append('=').append(backend).append("; ");
                assertEmittedSegment(handle, i);
                if (requiredCompiledOp != null)
                    requiredOpEmitted |= handle.segmentCompilationAudit(i).contains(
                            "\"opName\":\"" + requiredCompiledOp + "\",\"wasCompiled\":true");
                compiledByMlir = true;
            }
            assertTrue(requiredOpEmitted, context + ": no actual compiled audit entry for " + requiredCompiledOp);
            assertTrue(compiledByMlir, context + ": segment must be compiled by " + MLIR_CPU
                    + ", not a fallback. Segments: " + backends);
            return actual;
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void assertEmittedSegment(DspHandle handle, int segment) {
        String backend = handle.segmentCompiledBackend(segment);
        String audit = handle.segmentCompilationAudit(segment);
        assertTrue(backend != null && backend.contains(MLIR_CPU),
                "segment " + segment + " did not compile in CPU lane: " + backend + " audit=" + audit);
        assertTrue(audit != null && audit.contains("\"wasCompiled\":true")
                        && !audit.contains("\"wasCompiled\":false"),
                "every parallel-test slot must be EMITTED, never native-supplied: " + audit);
    }

    private static void assertRawBitEqual(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        try (INDArray e = expected.dup('c'); INDArray a = actual.dup('c')) {
            ByteBuffer eb = e.data().asNio();
            ByteBuffer ab = a.data().asNio();
            int bytes = Math.toIntExact(e.length() * e.dataType().width());
            for (int i = 0; i < bytes; ++i)
                assertEquals(eb.get(i), ab.get(i), context + ": raw storage byte " + i);
        }
    }

    static Stream<Arguments> primitivePoliciesAndThreads() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16})
            for (int threads : new int[]{1, 3})
                for (String policy : new String[]{"product_boundary", "double_floor_div", "predicate_scope", "unannotated"})
                    cases.add(Arguments.of(dtype, threads, policy));
        return cases.build();
    }

    private static SameDiff primitivePolicyGraph(DataType dtype, String policy) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, 4097);
        SDVariable y = sd.placeHolder("y", dtype, 4097);
        SDVariable z = sd.placeHolder("z", dtype, 4097);
        SDVariable out;
        if (policy.equals("unannotated")) out = x.mul(y).add(z);
        else {
            int first = policy.equals("double_floor_div") ? FusedElementwiseChain.OP_FLOORDIV
                    : policy.equals("predicate_scope") ? FusedElementwiseChain.OP_RELU6 : FusedElementwiseChain.OP_MUL;
            out = sd.nn.fusedElementwiseChain(x, new SDVariable[]{y, z},
                    new int[]{first, FusedElementwiseChain.OP_ADD});
        }
        sd.updateVariableNameAndReference(out, "out");
        sd.setOutputs("out");
        return sd;
    }

    @ParameterizedTest(name = "policy={2} dtype={0} threads={1}")
    @MethodSource("primitivePoliciesAndThreads")
    void primitiveScopesStorageRoundingAndNoContraction(DataType dtype, int threads, String policy) {
        withThreadCount(threads, () -> {
            double delta = dtype == DataType.DOUBLE ? Math.scalb(1.0, -27)
                    : dtype == DataType.FLOAT ? Math.scalb(1.0, -13)
                    : dtype == DataType.HALF ? Math.scalb(1.0, -6) : Math.scalb(1.0, -5);
            double subnormal = dtype == DataType.DOUBLE ? Double.MIN_VALUE
                    : dtype == DataType.FLOAT ? Float.MIN_VALUE
                    : dtype == DataType.HALF ? Math.scalb(1.0, -24) : Math.scalb(1.0, -133);
            // Element 0 distinguishes materialized MUL -> ADD from FMA, also
            // when storage is narrower than compute. Element 1 distinguishes
            // native-double FloorDiv from f32 (3 / 0.6f floors to 4, not 5).
            double[] xp = {1 + delta, 3, -0.0, 0.0, Double.NaN, Double.POSITIVE_INFINITY,
                    Double.NEGATIVE_INFINITY, subnormal, -subnormal, 1.75, -3.25};
            double[] yp = {1 - delta, 0.6, 1, 1, 1, 1, 1, 1, 1, -0.75, 2.5};
            double[] zp = {-1, -4, -0.0, -0.0, 0, 0, 0, 0, -0.0, 0.5, -0.25};
            double[] xs = new double[4097], ys = new double[4097], zs = new double[4097];
            for (int i = 0; i < xs.length; ++i) {
                xs[i] = xp[i % xp.length];
                ys[i] = yp[i % yp.length];
                zs[i] = zp[i % zp.length];
            }
            try (INDArray x = Nd4j.createFromArray(xs).castTo(dtype);
                 INDArray y = Nd4j.createFromArray(ys).castTo(dtype);
                 INDArray z = Nd4j.createFromArray(zs).castTo(dtype)) {
                Map<String, INDArray> feeds = Map.of("x", x, "y", y, "z", z);
                Supplier<SameDiff> factory = () -> primitivePolicyGraph(dtype, policy);
                INDArray expected = eagerHelpersOff(factory, feeds, "out");
                INDArray actual = compiledMlirCpu(factory, feeds, "out", "primitive " + policy + " " + dtype,
                        policy.equals("unannotated") ? null : "fused_elementwise_chain");
                assertRawBitEqual(expected, actual, "primitive " + policy + " " + dtype + " threads=" + threads);
                if (policy.equals("product_boundary"))
                    assertEquals(0.0, actual.getDouble(0), "MUL must round before ADD, never FMA");
                if (policy.equals("double_floor_div") && dtype == DataType.FLOAT)
                    assertEquals(0.0, actual.getDouble(1), "FloorDiv primitive must compute in f64 then store f32");
            }
        });
    }

    static Stream<Arguments> rowsAndThreads() {
        Stream.Builder<Arguments> b = Stream.builder();
        for (long rows : ROW_COUNTS) {
            for (int threads : THREAD_COUNTS) {
                b.add(Arguments.of(rows, threads));
            }
        }
        return b.build();
    }

    // ── MAP (one kernel row per element) ─────────────────────────────────────────────────

    private static SameDiff mapGraph(long n) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, n);
        x.mul("scaled", 1.5).add("shifted", 0.25).div("out", 2.0);
        sd.setOutputs("out");
        return sd;
    }

    private static INDArray mapInput(long n) {
        float[] values = new float[(int) n];
        for (int i = 0; i < values.length; i++) {
            values[i] = 1000.0f + (i % 37) * 0.0625f;
        }
        return Nd4j.createFromArray(values);
    }

    @ParameterizedTest(name = "rows={0} threads={1}")
    @MethodSource("rowsAndThreads")
    void mapParallelMatchesEagerAcrossThreadCounts(long n, int threads) {
        INDArray x = mapInput(n);
        INDArray expected = eagerHelpersOff(() -> mapGraph(n), Map.of("x", x), "out");
        withThreadCount(threads, () -> {
            INDArray actual = compiledMlirCpu(() -> mapGraph(n), Map.of("x", x), "out",
                    "MAP n=" + n + " threads=" + threads);
            assertRawBitEqual(expected, actual, "MAP n=" + n + " threads=" + threads);
        });
    }

    // ── CAST (its own elementwise batch, no fused producer) ──────────────────────────────

    private static SameDiff castGraph(long n) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, n);
        x.castTo("out", DataType.DOUBLE);
        sd.setOutputs("out");
        return sd;
    }

    @ParameterizedTest(name = "rows={0} threads={1}")
    @MethodSource("rowsAndThreads")
    void castParallelMatchesEagerAcrossThreadCounts(long n, int threads) {
        INDArray x = mapInput(n);
        INDArray expected = eagerHelpersOff(() -> castGraph(n), Map.of("x", x), "out");
        withThreadCount(threads, () -> {
            INDArray actual = compiledMlirCpu(() -> castGraph(n), Map.of("x", x), "out",
                    "CAST n=" + n + " threads=" + threads);
            assertEquals(DataType.DOUBLE, actual.dataType(), "CAST n=" + n + ": output dtype");
            double[] e = expected.dup().data().asDouble();
            double[] a = actual.dup().data().asDouble();
            for (int i = 0; i < e.length; i++) {
                assertEquals(Double.doubleToRawLongBits(e[i]), Double.doubleToRawLongBits(a[i]),
                        "CAST n=" + n + " threads=" + threads + ": element " + i);
            }
        });
    }

    // ── REDUCE-along-axis (the kernel's outer per-row loop) ──────────────────────────────

    private static SameDiff reduceAxisGraph(long rows) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, rows, 8);
        SDVariable v = x.mul("scaled", 1.5).add("shifted", 0.25);
        sd.sum("out", v, false, 1);
        sd.setOutputs("out");
        return sd;
    }

    private static INDArray reduceAxisInput(long rows) {
        float[] values = new float[(int) (rows * 8)];
        for (int i = 0; i < values.length; i++) {
            values[i] = 1000.0f + ((i * 7) % 11) * 0.0625f + (i % 5) * 0.001f;
        }
        return Nd4j.createFromArray(values).reshape(rows, 8);
    }

    @ParameterizedTest(name = "rows={0} threads={1}")
    @MethodSource("rowsAndThreads")
    void reduceAxisParallelMatchesEagerAcrossThreadCounts(long rows, int threads) {
        INDArray x = reduceAxisInput(rows);
        INDArray expected = eagerHelpersOff(() -> reduceAxisGraph(rows), Map.of("x", x), "out");
        withThreadCount(threads, () -> {
            INDArray actual = compiledMlirCpu(() -> reduceAxisGraph(rows), Map.of("x", x), "out",
                    "REDUCE-axis rows=" + rows + " threads=" + threads);
            assertRawBitEqual(expected, actual, "REDUCE-axis rows=" + rows + " threads=" + threads);
        });
    }

    // ── NORM (the kernel's outer per-row loop) ────────────────────────────────────────────

    private static final double EPSILON = 1e-5;

    private static SameDiff normGraph(long rows) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, rows, 16);
        SDVariable v = x.mul("scaled", 1.5).add("shifted", 0.25);
        SDVariable gamma = sd.placeHolder("gamma", DataType.FLOAT, 16L);
        new RmsNorm(sd, v, gamma, EPSILON).outputVariable().rename("out");
        sd.setOutputs("out");
        return sd;
    }

    private static INDArray normInput(long rows) {
        float[] values = new float[(int) (rows * 16)];
        for (int i = 0; i < values.length; i++) {
            values[i] = 1000.0f + ((i * 7) % 11) * 0.0625f + (i % 5) * 0.001f;
        }
        return Nd4j.createFromArray(values).reshape(rows, 16);
    }

    private static INDArray normGamma() {
        float[] g = new float[16];
        for (int i = 0; i < g.length; i++) g[i] = 0.8f + i * 0.01f;
        return Nd4j.createFromArray(g);
    }

    @ParameterizedTest(name = "rows={0} threads={1}")
    @MethodSource("rowsAndThreads")
    void normParallelMatchesEagerAcrossThreadCounts(long rows, int threads) {
        INDArray x = normInput(rows);
        INDArray gamma = normGamma();
        Map<String, INDArray> feeds = Map.of("x", x, "gamma", gamma);
        INDArray expected = eagerHelpersOff(() -> normGraph(rows), feeds, "out");
        withThreadCount(threads, () -> {
            INDArray actual = compiledMlirCpu(() -> normGraph(rows), feeds, "out",
                    "NORM rows=" + rows + " threads=" + threads);
            assertRawBitEqual(expected, actual, "NORM rows=" + rows + " threads=" + threads);
        });
    }

    // ── MOMENTS (ADR-0141 multi-output REDUCTION row: KernelSpec.reduceOutputRows =
    //    {"reduce_mean", "reduce_variance"}. moments' own reduceArgs decodes axes/keepDims for
    //    BOTH outputs identically; each output's program/accumulator/dtype resolves lazily
    //    through its own member row via describeReduceOutputContract) ───────────────────────

    private static SameDiff momentsGraph(long rows) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, rows, 32);
        SDVariable v = x.mul("scaled", 1.5).add("shifted", 0.25);
        SDVariable[] moments = sd.math().moments(new String[]{"mean", "variance"}, v, new long[]{1}, false);
        sd.setOutputs(moments[0].name(), moments[1].name());
        return sd;
    }

    private static INDArray momentsInput(long rows) {
        float[] values = new float[(int) (rows * 32)];
        for (int i = 0; i < values.length; i++) {
            values[i] = 1000.0f + ((i * 7) % 11) * 0.0625f + (i % 5) * 0.001f;
        }
        return Nd4j.createFromArray(values).reshape(rows, 32);
    }

    @ParameterizedTest(name = "rows={0} threads={1}")
    @MethodSource("rowsAndThreads")
    void momentsParallelMatchesEagerAcrossThreadCounts(long rows, int threads) {
        INDArray x = momentsInput(rows);
        Map<String, INDArray> feeds = Map.of("x", x);

        boolean prevHelpers = env().helpersAllowed();
        boolean prevDsp = InferenceSession.isDynamicShapePlanEnabled();
        INDArray expectedMean;
        INDArray expectedVariance;
        env().allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = momentsGraph(rows)) {
            Map<String, INDArray> out = sd.output(feeds, "mean", "variance");
            expectedMean = out.get("mean").dup();
            expectedVariance = out.get("variance").dup();
        } finally {
            env().allowHelpers(prevHelpers);
            InferenceSession.setDynamicShapePlanEnabled(prevDsp);
        }

        withThreadCount(threads, () -> {
            boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
            InferenceSession.setDynamicShapePlanEnabled(true);
            try (SameDiff sd = momentsGraph(rows)) {
                    sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);

                sd.output(feeds, "mean", "variance");
                DspHandle handle = sd.dsp();
                String context = "MOMENTS rows=" + rows + " threads=" + threads;
                DspPlanCompilation.requireCompiled(handle, context);
                DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
                for (int i = 0; i < handle.numSegments(); i++) {
                    BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                    handle.invalidateSegmentCache(i);
                }

                // The call right after override+invalidate only commits the warmup output and
                // defers the MLIR-compiled execution to the next call (DSP
                // one-application-per-invocation fix), so a single post-invalidate call's
                // "mean"/"variance" would be the pre-MLIR warmup dispatch, not this lane's own
                // compiled output. DspPlanCompilation#executeUntilLaneExecuted is the shared
                // (bounded) settle loop -- same one compiledMlirCpu uses.
                Map<String, INDArray> out = DspPlanCompilation.executeUntilLaneExecuted(handle,
                        () -> sd.output(feeds, "mean", "variance"),
                        MAX_RECOMPILE_SETTLE_CALLS, context);

                assertRawBitEqual(expectedMean, out.get("mean").dup(), "MOMENTS mean " + context);
                assertRawBitEqual(expectedVariance, out.get("variance").dup(), "MOMENTS variance " + context);
            } finally {
                InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            }
        });
    }

    // ── MOMENTS DTYPE / AXES-MODE PARITY (same reduceOutputRows row as above, exercising every
    //    axes-decode path INPUT_THEN_IARGS must resolve identically for BOTH member outputs) ──
    //
    // IARGS: axes via the op's own iArgs (as above). CONST_INPUT: axes via a second, constant
    // input -- the path describeReduceOutputContract's readAxesInput lambda and
    // reduceAxesAdmissionReason's own numOutputs check must both admit for a multi-output row.
    // EMPTY: no axes argument at all (full-array reduction; Moments.addArgs() only emits an
    // iArg when dimensions.length > 0, so null and empty-length axes decode identically).
    // Dtype sweep covers the native-matching FP path (output dtype == input dtype, mean via
    // plain sum/n through reduce_mean's own program, variance via non-bias-corrected Welford
    // through reduce_variance's own program -- NOT fused into one pass, since Welford's mean is
    // not bit-identical to plain sum/n) and the integer-input path (output dtype ==
    // Nd4j.defaultFloatingPointType(), per Moments.calculateOutputDataTypes), across keepDims
    // true/false.
    private enum MomentsAxesMode { IARGS, CONST_INPUT, EMPTY }

    private static final DataType[] MOMENTS_PARITY_DTYPES = {
            DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16, DataType.INT32, DataType.INT64
    };

    private static INDArray momentsDtypeInput(DataType dtype, long rows, long cols) {
        INDArray x = Nd4j.create(dtype, rows, cols);
        for (long r = 0; r < rows; r++) {
            for (long c = 0; c < cols; c++) {
                long i = r * cols + c;
                double v = dtype.isFPType()
                        ? 10.0 + ((i * 7) % 11) * 0.0625 + (i % 5) * 0.001
                        : 10.0 + (i % 23);
                x.putScalar(new long[]{r, c}, v);
            }
        }
        return x;
    }

    private static SameDiff momentsDtypeGraph(DataType dtype, MomentsAxesMode axesMode, boolean keepDims,
                                                long rows, long cols) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, rows, cols);
        String[] names = {"mean", "variance"};
        SDVariable[] moments;
        switch (axesMode) {
            case IARGS:
                moments = sd.math().moments(names, x, new long[]{1}, keepDims);
                break;
            case CONST_INPUT: {
                SDVariable axes = sd.constant("axes", Nd4j.createFromArray(new long[]{1}));
                moments = sd.math().moments(names, x, axes, keepDims);
                break;
            }
            case EMPTY:
                moments = sd.math().moments(names, x, new long[0], keepDims);
                break;
            default:
                throw new IllegalArgumentException(axesMode.toString());
        }
        sd.setOutputs(moments[0].name(), moments[1].name());
        return sd;
    }

    static Stream<Arguments> momentsDtypeAxesModeCases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (DataType dtype : MOMENTS_PARITY_DTYPES)
            for (MomentsAxesMode axesMode : MomentsAxesMode.values())
                for (boolean keepDims : new boolean[]{true, false})
                    cases.add(Arguments.of(dtype, axesMode, keepDims));
        return cases.build();
    }

    @ParameterizedTest(name = "dtype={0} axesMode={1} keepDims={2}")
    @MethodSource("momentsDtypeAxesModeCases")
    void momentsParityAcrossDtypesAxesModesAndKeepDims(DataType dtype, MomentsAxesMode axesMode, boolean keepDims) {
        long rows = 4;
        long cols = 8;
        INDArray x = momentsDtypeInput(dtype, rows, cols);
        Map<String, INDArray> feeds = Map.of("x", x);
        String context = "MOMENTS dtype=" + dtype + " axesMode=" + axesMode + " keepDims=" + keepDims;

        boolean prevHelpers = env().helpersAllowed();
        boolean prevDsp = InferenceSession.isDynamicShapePlanEnabled();
        INDArray expectedMean;
        INDArray expectedVariance;
        env().allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = momentsDtypeGraph(dtype, axesMode, keepDims, rows, cols)) {
            Map<String, INDArray> out = sd.output(feeds, "mean", "variance");
            expectedMean = out.get("mean").dup();
            expectedVariance = out.get("variance").dup();
        } finally {
            env().allowHelpers(prevHelpers);
            InferenceSession.setDynamicShapePlanEnabled(prevDsp);
        }

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = momentsDtypeGraph(dtype, axesMode, keepDims, rows, cols)) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            sd.output(feeds, "mean", "variance");
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, context);
            DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
            for (int i = 0; i < handle.numSegments(); i++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                handle.invalidateSegmentCache(i);
            }

            // The call right after override+invalidate only commits the warmup output and
            // defers the MLIR-compiled execution to the next call (DSP
            // one-application-per-invocation fix). DspPlanCompilation#executeUntilLaneExecuted
            // is the shared (bounded) settle loop -- same one compiledMlirCpu uses.
            Map<String, INDArray> out = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(feeds, "mean", "variance"),
                    MAX_RECOMPILE_SETTLE_CALLS, context);

            assertRawBitEqual(expectedMean, out.get("mean").dup(), context + " mean");
            assertRawBitEqual(expectedVariance, out.get("variance").dup(), context + " variance");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ── WHOLE-ARRAY REDUCE (CPU-MLIR lane threading's primary subject): sum/mean/max/norm2 ──────
    //
    // ThreadsHelper::numberOfThreads(maxThreads, numberOfElements) (libnd4j/include/execution/
    // impl/Threads.cpp) resolves optimalThreads = max(1, numberOfElements / 1024), capped at
    // maxThreads. So any size < 2048 elements always resolves to exactly one chunk no matter
    // what maxMasterThreads is (BELOW_THRESHOLD, never affected by CPU-MLIR lane threading), and
    // a size with floor(numberOfElements / 1024) >= 2 can split into more than one chunk once
    // maxMasterThreads allows it (ABOVE_THRESHOLD). WHOLE_ARRAY_ODD_COUNT (100,003) is additionally
    // odd, not a power of two, and not evenly divisible by 2/3/4/5/6/7/8 -- mirroring
    // MlirCpuReductionParityTest's whole-array case (2,103 = 3 x 701) at a size large enough that
    // every thread count in {@link #WHOLE_ARRAY_THREAD_SETTINGS} actually produces more than one
    // chunk, so a wrong split or a wrong remainder/"rest" handling in the fold shows up as a real
    // numeric mismatch rather than an accidental match.
    //
    // Unlike MAP/REDUCE-axis/NORM/MOMENTS above, this row kind's bit-exact result genuinely
    // depends on maxMasterThreads (the chunk count changes the LINEAR foldMerge order, and
    // floating-point addition is not associative), so the eager "helpers off" reference below is
    // computed under the exact same thread setting as the compiled MLIR run, inside the same
    // withThreadCountOrDefault(...) call -- it would be wrong to hoist it out the way the
    // partition-invariant row kinds above do.
    private static final long WHOLE_ARRAY_BELOW_COUNT = 512;
    private static final long WHOLE_ARRAY_ABOVE_COUNT = 16384;
    private static final long WHOLE_ARRAY_ODD_COUNT = 100003;

    /** {@code null} stands in for "leave Environment's current masterThreads setting alone". */
    private static final Integer[] WHOLE_ARRAY_THREAD_SETTINGS = {1, 3, null};

    private static final DataType[] WHOLE_ARRAY_DTYPES = {
            DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16
    };

    private enum WholeArrayOp { SUM, MEAN, MAX, NORM2 }

    private enum WholeArraySize { BELOW_THRESHOLD, ABOVE_THRESHOLD, ODD_REMAINDER }

    private static long wholeArrayElementCount(WholeArraySize size) {
        switch (size) {
            case BELOW_THRESHOLD:
                return WHOLE_ARRAY_BELOW_COUNT;
            case ABOVE_THRESHOLD:
                return WHOLE_ARRAY_ABOVE_COUNT;
            case ODD_REMAINDER:
                return WHOLE_ARRAY_ODD_COUNT;
            default:
                throw new IllegalArgumentException(size.toString());
        }
    }

    private static SameDiff wholeArrayReduceGraph(WholeArrayOp op, DataType dtype, long n) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, n);
        SDVariable v = x.mul("scaled", 1.5).add("shifted", 0.25);
        switch (op) {
            case SUM:
                sd.sum("out", v, false);
                break;
            case MEAN:
                sd.mean("out", v, false);
                break;
            case MAX:
                sd.max("out", v, false);
                break;
            case NORM2:
                sd.norm2("out", v, false);
                break;
            default:
                throw new IllegalArgumentException(op.toString());
        }
        sd.setOutputs("out");
        return sd;
    }

    /**
     * HALF's max finite value is 65504: a running sum/sum-of-squares of elements near the
     * ~1000 magnitude every other row kind in this file uses would overflow it at
     * {@link #WHOLE_ARRAY_ABOVE_COUNT}/{@link #WHOLE_ARRAY_ODD_COUNT} widths, so HALF gets its
     * own much smaller magnitude (worst case: ~0.475 average post scale-and-shift x 100,003
     * elements =~ 47,500, comfortably under 65504). BFLOAT16 shares FLOAT32's exponent range, so
     * the shared ~1000 magnitude is safe for it (only its 7-bit mantissa loses precision, which
     * does not threaten the raw-bit-parity property under test: both backends still fold the
     * exact same post-cast BFLOAT16 values in the exact same order).
     */
    private static INDArray wholeArrayReduceInput(DataType dtype, long n, int iteration) {
        boolean narrow = dtype == DataType.HALF;
        double base = narrow ? 0.1 : 1000.0;
        double spread = narrow ? 0.01 : 0.0625;
        double[] values = new double[(int) n];
        for (int i = 0; i < values.length; i++) {
            values[i] = base + ((i * 7 + iteration * 3) % 11) * spread + (i % 5) * (spread * 0.016);
        }
        INDArray asDouble = Nd4j.createFromArray(values);
        return dtype == DataType.DOUBLE ? asDouble : asDouble.castTo(dtype);
    }

    /**
     * Runs {@code body} at an explicit master-thread count, or leaves {@code Environment}'s
     * current setting untouched when {@code threadCount} is {@code null} -- the
     * "default/unset" sub-case {@link #WHOLE_ARRAY_THREAD_SETTINGS} requires in addition to 1
     * and 3.
     */
    private static void withThreadCountOrDefault(Integer threadCount, Runnable body) {
        if (threadCount == null) {
            body.run();
        } else {
            withThreadCount(threadCount, body);
        }
    }

    /**
     * Dtype-dispatching counterpart of {@link #assertRawBitEqual}: DOUBLE compares its own raw
     * 64-bit representation directly (widening it to float first, as the FLOAT/HALF/BFLOAT16
     * branch does, would silently discard the low mantissa bits a wrong merge order could
     * disturb). FLOAT/HALF/BFLOAT16 all widen losslessly/bijectively to FLOAT32 (HALF and
     * BFLOAT16 widen by zero-extending their mantissa, matching KernelExprLaneDtypeParityTest's
     * CUDA-side widen-to-FLOAT32 comparison idiom), so comparing the widened float's raw bits is
     * equivalent to comparing the original dtype's raw bits.
     */
    private static void assertRawBitEqualForDtype(DataType dtype, INDArray expected, INDArray actual,
                                                    String context) {
        assertEquals(dtype, actual.dataType(), context + ": declared output dtype");
        assertRawBitEqual(expected, actual, context);
    }

    static Stream<Arguments> wholeArrayReduceCases() {
        Stream.Builder<Arguments> b = Stream.builder();
        for (WholeArrayOp op : WholeArrayOp.values()) {
            for (DataType dtype : WHOLE_ARRAY_DTYPES) {
                for (WholeArraySize size : WholeArraySize.values()) {
                    for (Integer threads : WHOLE_ARRAY_THREAD_SETTINGS) {
                        b.add(Arguments.of(op, dtype, size, threads));
                    }
                }
            }
        }
        return b.build();
    }

    @ParameterizedTest(name = "op={0} dtype={1} size={2} masterThreads={3}")
    @MethodSource("wholeArrayReduceCases")
    void wholeArrayReduceBitExactAcrossThreadSettings(WholeArrayOp op, DataType dtype, WholeArraySize size,
                                                        Integer threads) {
        long n = wholeArrayElementCount(size);
        INDArray x = wholeArrayReduceInput(dtype, n, 0);
        Map<String, INDArray> feeds = Map.of("x", x);
        String context = "WHOLE-ARRAY " + op + " dtype=" + dtype + " size=" + size + " n=" + n
                + " masterThreads=" + threads;

        withThreadCountOrDefault(threads, () -> {
            INDArray expected = eagerHelpersOff(() -> wholeArrayReduceGraph(op, dtype, n), feeds, "out");
            INDArray actual = compiledMlirCpu(() -> wholeArrayReduceGraph(op, dtype, n), feeds, "out", context);
            assertRawBitEqualForDtype(dtype, expected, actual, context);
        });
    }

    // ── Explicit multi-chunk guarantee ────────────────────────────────────────────────────
    //
    // wholeArrayReduceBitExactAcrossThreadSettings above already covers this exact combination
    // (op=SUM, dtype=FLOAT, size=ABOVE_THRESHOLD, masterThreads=3) inside its parameterized
    // matrix, but a reviewer should not have to work through the matrix's cross product to find
    // a case that is *guaranteed* to exercise kernelspec::nativeCpuReduceOrder's order.chunks > 1
    // path rather than the degenerate sequential {1,1,1,0} order a too-small array or
    // maxMasterThreads=1 would produce. This dedicated, non-parameterized case pins that down:
    // WHOLE_ARRAY_ABOVE_COUNT (16384) with maxMasterThreads explicitly forced to 3 makes
    // order.chunks = min(floor(16384 / 1024), 3) = 3 on both the native "helpers off" reference
    // and the MLIR CPU JIT lane -- never 1 -- so a bit match here is proof the real
    // multi-thread CpuExprLane::parallelChunks dispatch (not a trivially-serial fallback)
    // produced the right answer.
    @Test
    void wholeArraySumAboveThresholdExercisesMultiChunkPath() {
        long n = WHOLE_ARRAY_ABOVE_COUNT;
        int masterThreads = 3;
        INDArray x = wholeArrayReduceInput(DataType.FLOAT, n, 0);
        Map<String, INDArray> feeds = Map.of("x", x);
        String context = "WHOLE-ARRAY SUM multi-chunk guarantee n=" + n + " masterThreads=" + masterThreads;

        withThreadCount(masterThreads, () -> {
            INDArray expected = eagerHelpersOff(() -> wholeArrayReduceGraph(WholeArrayOp.SUM, DataType.FLOAT, n),
                    feeds, "out");
            INDArray actual = compiledMlirCpu(() -> wholeArrayReduceGraph(WholeArrayOp.SUM, DataType.FLOAT, n),
                    feeds, "out", context);
            assertRawBitEqualForDtype(DataType.FLOAT, expected, actual, context);
        });
    }

    // ── Philox random: counters derive from the true global index, never re-based ────────
    //
    // MlirParallelRuntime.h's SdMlirParallelBodyFn contract guarantees `from`/`to` are the real
    // global [from, to) slice samediff::ThreadsHelper::threadRange assigned (never re-based to
    // 0), so CpuKernelExprLane.cpp's kexprPositionWord (which derives the Philox counter directly
    // from the loop induction variable) must produce the SAME draw at the SAME global position
    // no matter how many threads split the batch. This is checked directly here by comparing the
    // same seeded draw across every entry in THREAD_COUNTS, not just against eager.

    private static SameDiff randomGraph(long n) {
        SameDiff sd = SameDiff.create();
        SDVariable u = sd.random().uniform("out", 0.0, 1.0, DataType.FLOAT, n);
        sd.setOutputs("out");
        return sd;
    }

    @ParameterizedTest(name = "rows={0}")
    @ValueSource(longs = {64, 512, 1023, 1024, 4096, 16384})
    void randomParallelMatchesEagerAndIsThreadCountInvariant(long n) {
        long seed = 0x5EED_1234L ^ n;

        INDArray expected;
        boolean prevHelpers = env().helpersAllowed();
        boolean prevDsp = InferenceSession.isDynamicShapePlanEnabled();
        env().allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = randomGraph(n)) {
            Nd4j.getRandom().setSeed(seed);
            expected = sd.output(Map.of(), "out").get("out").dup();
        } finally {
            env().allowHelpers(prevHelpers);
            InferenceSession.setDynamicShapePlanEnabled(prevDsp);
        }

        for (int threads : THREAD_COUNTS) {
            withThreadCount(threads, () -> {
                boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
                InferenceSession.setDynamicShapePlanEnabled(true);
                try (SameDiff sd = randomGraph(n)) {
                            sd.setDspAutoCompileEnabled(true);
                    sd.setDspNativeAutoCompileEnabled(true);

                    Nd4j.getRandom().setSeed(seed);
                    sd.output(Map.of(), "out");
                    DspHandle handle = sd.dsp();
                    String context = "RANDOM n=" + n + " threads=" + threads;
                    DspPlanCompilation.requireCompiled(handle, context);
                    DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
                    // invalidateSegmentCache resets every segment's native execution
                    // counter to 0 (DspSegmentLifecycle.h).
                    for (int i = 0; i < handle.numSegments(); i++) {
                        BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                        handle.invalidateSegmentCache(i);
                    }

                    // The override + invalidation above forces every segment back
                    // through warmup before it recompiles for MLIR_CPU. DSP applies a
                    // segment's effects exactly once per invocation: the very next
                    // output() call only commits the warmup's native draw and defers
                    // the compiled MLIR execution to the call after that.
                    // DspPlanCompilation#executeUntilLaneExecuted is the shared (bounded)
                    // settle loop; the RNG seed is reset before every call it makes so the
                    // accepted call's draws are comparable to the eager oracle above.
                    INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                            () -> Nd4j.getRandom().setSeed(seed),
                            () -> sd.output(Map.of(), "out").get("out").dup(),
                            MAX_RECOMPILE_SETTLE_CALLS, context);
                    for (int i = 0; i < handle.numSegments(); i++) {
                        String compiledBackend = handle.segmentCompiledBackend(i);
                        assertTrue(compiledBackend != null && compiledBackend.contains(MLIR_CPU),
                                context + ": segment " + i + " did not compile to " + MLIR_CPU
                                        + " (was " + compiledBackend + ")");
                    }
                    assertRawBitEqual(expected, actual, context);
                } finally {
                    InferenceSession.setDynamicShapePlanEnabled(previousDsp);
                }
            });
        }
    }

    // ── Performance gate: lane must not be slower than native helpers-off ────────────────
    //
    // AGENTS.md requires 250-token decode benchmarks for LLM perf claims; for a kernel-level gate
    // like this one the equivalent is enough warm-up iterations to get past one-time JIT
    // compilation plus enough measured iterations to average out scheduler noise. The three sizes
    // below are exactly the ones called out for this lane's perf gate: [4096], [1,11008], 16M
    // elements (4096*4096, a clean shape for a 2-D elementwise+reduce producer/consumer chain).

    static Stream<Arguments> perfGateShapes() {
        return Stream.of(
                Arguments.of("4096", new long[]{4096}),
                Arguments.of("1x11008", new long[]{1, 11008}),
                Arguments.of("16M(4096x4096)", new long[]{4096, 4096}));
    }

    private static final int PERF_WARMUP_ITERATIONS = 5;
    private static final int PERF_MEASURED_ITERATIONS = 10;

    private static SameDiff perfGraph(long[] shape) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, shape);
        SDVariable v = x.mul("scaled", 1.5).add("shifted", 0.25);
        sd.sum("out", v, false, shape.length - 1);
        sd.setOutputs("out");
        return sd;
    }

    private static INDArray perfInput(long[] shape) {
        long n = 1;
        for (long d : shape) n *= d;
        float[] values = new float[(int) n];
        for (int i = 0; i < values.length; i++) {
            values[i] = 1000.0f + (i % 37) * 0.0625f;
        }
        return Nd4j.createFromArray(values).reshape(shape);
    }

    private static long measureMedianNanos(Runnable iteration, int warmups, int measured) {
        for (int i = 0; i < warmups; i++) iteration.run();
        long[] samples = new long[measured];
        for (int i = 0; i < measured; i++) {
            long start = System.nanoTime();
            iteration.run();
            samples[i] = System.nanoTime() - start;
        }
        Arrays.sort(samples);
        return samples[samples.length / 2];
    }

    @ParameterizedTest(name = "shape={0}")
    @MethodSource("perfGateShapes")
    void perfGateAtRequiredSizes(String label, long[] shape) {
        INDArray x = perfInput(shape);
        Map<String, INDArray> feeds = Map.of("x", x);

        boolean prevHelpers = env().helpersAllowed();
        boolean prevDsp = InferenceSession.isDynamicShapePlanEnabled();
        env().allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        long nativeNanos;
        try (SameDiff sd = perfGraph(shape)) {
            nativeNanos = measureMedianNanos(() -> sd.output(feeds, "out"),
                    PERF_WARMUP_ITERATIONS, PERF_MEASURED_ITERATIONS);
        } finally {
            env().allowHelpers(prevHelpers);
            InferenceSession.setDynamicShapePlanEnabled(prevDsp);
        }

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        long laneNanos;
        try (SameDiff sd = perfGraph(shape)) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.output(feeds, "out");

            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, "perf gate " + label);
            DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
            for (int i = 0; i < handle.numSegments(); i++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                handle.invalidateSegmentCache(i);
            }

            laneNanos = measureMedianNanos(() -> sd.output(feeds, "out"),
                    PERF_WARMUP_ITERATIONS, PERF_MEASURED_ITERATIONS);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }

        assertTrue(laneNanos <= nativeNanos,
                "perf gate " + label + ": MLIR CPU JIT lane (" + laneNanos
                        + "ns median) must not be slower than native with helpers off (" + nativeNanos
                        + "ns median) because the lane is multi-threaded");
    }

    // ── Whole-array SUM 16M perf gate: CastRulePerfGateTest / DspOpenVinoSingleOpPerfGateTest ──
    //
    // This is a distinct, explicitly required gate (not a reuse of perfGateAtRequiredSizes above):
    // a true whole-array (all-axes) SUM -- not reduce-along-the-last-axis -- at exactly 16,777,216
    // FLOAT32 elements (4096 x 4096, the 16M AGENTS.md's DSP benchmarking section references), with
    // a 1.25x tolerance rather than parity. Iteration counts, interleaved per-iteration timing,
    // median-of-sorted-array, the println diagnostic before the assertion, and the backend-name
    // Assumption are copied from whichever of CastRulePerfGateTest / DspOpenVinoSingleOpPerfGateTest
    // share them (both: 10 warm-ups / 30 timed iterations, sorted-array median, a ratio bound,
    // a CPU/native backend-name Assumption; DspOpenVinoSingleOpPerfGateTest additionally: toggle
    // DSP on/off per call so eager and compiled can interleave against the same two SameDiff
    // instances without rebuilding either per iteration).
    private static final long WHOLE_ARRAY_PERF_ELEMENT_COUNT = 16_777_216L;
    private static final int WHOLE_ARRAY_PERF_WARMUP_ITERATIONS = 10;
    private static final int WHOLE_ARRAY_PERF_TIMED_ITERATIONS = 30;
    private static final double WHOLE_ARRAY_PERF_MAX_RATIO = 1.25;

    private static void runWholeArrayPerfEagerHelpersOff(SameDiff sd, Map<String, INDArray> feeds) {
        Environment env = env();
        boolean previousHelpersAllowed = env.helpersAllowed();
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        env.allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            sd.output(feeds, "out");
        } finally {
            env.allowHelpers(previousHelpersAllowed);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void runWholeArrayPerfCompiled(SameDiff sd, Map<String, INDArray> feeds) {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try {
            sd.output(feeds, "out");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @Test
    void wholeArraySum16MFloat32KeepsNativeThroughputRatio() {
        String backendName = Nd4j.getBackend().getClass().getName().toLowerCase();
        Assumptions.assumeTrue(backendName.contains("cpu") || backendName.contains("native"),
                "this gate measures the MLIR CPU JIT lane against native CPU with helpers off");

        INDArray x = wholeArrayReduceInput(DataType.FLOAT, WHOLE_ARRAY_PERF_ELEMENT_COUNT, 0);
        Map<String, INDArray> feeds = Map.of("x", x);

        SameDiff nativeSd = wholeArrayReduceGraph(WholeArrayOp.SUM, DataType.FLOAT, WHOLE_ARRAY_PERF_ELEMENT_COUNT);
        SameDiff mlirSd = wholeArrayReduceGraph(WholeArrayOp.SUM, DataType.FLOAT, WHOLE_ARRAY_PERF_ELEMENT_COUNT);
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            mlirSd.setDspAutoCompileEnabled(true);
            mlirSd.setDspNativeAutoCompileEnabled(true);
            mlirSd.output(feeds, "out");

            DspHandle handle = mlirSd.dsp();
            DspPlanCompilation.requireCompiled(handle, "whole-array SUM 16M perf gate warm-up");
            DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
            for (int i = 0; i < handle.numSegments(); i++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                handle.invalidateSegmentCache(i);
            }

            for (int i = 0; i < WHOLE_ARRAY_PERF_WARMUP_ITERATIONS; i++) {
                runWholeArrayPerfEagerHelpersOff(nativeSd, feeds);
                runWholeArrayPerfCompiled(mlirSd, feeds);
            }

            assertTrue(handle.numSegments() > 0, "16M gate has no compiled segment");
            for (int i = 0; i < handle.numSegments(); ++i) assertEmittedSegment(handle, i);

            double[] nativeMs = new double[WHOLE_ARRAY_PERF_TIMED_ITERATIONS];
            double[] mlirMs = new double[WHOLE_ARRAY_PERF_TIMED_ITERATIONS];
            for (int i = 0; i < WHOLE_ARRAY_PERF_TIMED_ITERATIONS; i++) {
                long t0 = System.nanoTime();
                runWholeArrayPerfEagerHelpersOff(nativeSd, feeds);
                nativeMs[i] = (System.nanoTime() - t0) / 1.0e6;

                long t1 = System.nanoTime();
                runWholeArrayPerfCompiled(mlirSd, feeds);
                mlirMs[i] = (System.nanoTime() - t1) / 1.0e6;
            }

            for (int i = 0; i < handle.numSegments(); ++i) assertEmittedSegment(handle, i);
            Arrays.sort(nativeMs);
            Arrays.sort(mlirMs);
            double nativeMedian = nativeMs[WHOLE_ARRAY_PERF_TIMED_ITERATIONS / 2];
            double mlirMedian = mlirMs[WHOLE_ARRAY_PERF_TIMED_ITERATIONS / 2];
            double ratio = mlirMedian / nativeMedian;

            System.out.println("CpuMlirParallelLoweringTest wholeArraySum16MFloat32 mlirMedianMs=" + mlirMedian
                    + " nativeMedianMs=" + nativeMedian + " ratio=" + ratio);

            assertTrue(ratio <= WHOLE_ARRAY_PERF_MAX_RATIO,
                    "whole-array SUM at " + WHOLE_ARRAY_PERF_ELEMENT_COUNT + " FLOAT32 elements: MLIR CPU JIT "
                            + "lane is " + ratio + "x native CPU helpers-off (limit " + WHOLE_ARRAY_PERF_MAX_RATIO
                            + "x): " + mlirMedian + " ms vs " + nativeMedian + " ms");
        } finally {
            mlirSd.close();
            nativeSd.close();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
