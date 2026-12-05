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

import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspDebugger;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Regression gate for parallel multi-program GRID reduction in the
 * KernelSpec DSL, {@code kernelspec::gridPass}'s {@code gridPrograms} lane hook in
 * {@code KernelTemplates.h}. Every lane (Triton included) takes the
 * unconditional fallback branch of {@code gridPass} -- the {@code if constexpr
 * (LaneHasGridPrograms<Lane>::value)} dispatch in {@code KernelTemplates.h} is false for
 * every lane in the tree, since no lane implements {@code gridPrograms} -- so this
 * class exercises the sequential {@code e.loop(blocks, ...)}
 * fold {@code gridPass} runs. Its purpose is to be the oracle a Triton
 * {@code gridPrograms} implementation (ADR-0146) must keep green: whichever lane path
 * produced {@code partials}, {@code gridPass}'s own tail (the padded/lanes halving tree,
 * {@code foldMerge}, {@code foldFinish}) is unchanged by a {@code gridPrograms} implementation,
 * so the raw bits this class asserts must still hold bit-for-bit once a lane takes the
 * {@code gridPrograms} path.
 *
 * <p>Lengths {@code 65535} and {@code 300001} sit at the two values where
 * {@code ReduceLaunch::GRID}'s block count is already saturated (65535) and well past
 * saturation (300001) at {@code ReduceBlockSpec::maxBlocks} (512) -- the regime where the
 * sequential fold's per-iteration carried state (a {@code padded}-wide tensor, not a scalar)
 * is largest and {@code gridPrograms} parallelism would matter most.
 *
 * <p>Covers five ops ({@code reduce_sum}, {@code reduce_max},
 * {@code reduce_mean}, {@code norm2}, {@code logsumexp}) x {FLOAT, HALF}, all reduced over
 * every axis of a rank-1 input so {@code kernelspec::nativeReduceOrder} resolves
 * {@code ReduceLaunch::GRID} (the only launch {@code gridPass}/{@code gridPrograms} apply
 * to -- a partial-axis reduction takes the unrelated BLOCK launch and
 * {@code streamedPass}, never this function).
 *
 * <p><b>Run:</b>
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=TritonGridProgramsReduceParityTest \
 *       -Dbackend.artifactId=nd4j-cuda-12.9 \
 *       2&gt;&amp;1 | tee /tmp/triton-gridprograms-reduce-parity.log
 * </pre>
 */
@Slf4j
@Tag("dsp")
@DisplayName("Triton GRID reduction raw-bit parity + compile timing")
public class TritonGridProgramsReduceParityTest {

    private static final int TRITON_STEPS = 3;
    private static final String TRITON_INCLUDE_TYPES = "REDUCTION,ELEMENTWISE";

    /** 65535 sits at {@code ReduceBlockSpec::maxBlocks}'s "already saturated" boundary;
     *  300001 is well past every tier. JIT time is constant across this whole range because
     *  it tracks the capped block count, not the reduced length. */
    private static final long[] GRID_LENGTHS = {65535, 300001};

    @BeforeEach
    public void setUp() {
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    enum Op { SUM, MAX, MEAN, NORM2, LOGSUMEXP }

    private static SDVariable apply(Op op, SDVariable x, long... axes) {
        switch (op) {
            case SUM: return x.sum("out", false, axes);
            case MAX: return x.max("out", false, axes);
            case MEAN: return x.mean("out", false, axes);
            case NORM2: return x.norm2("out", false, axes);
            case LOGSUMEXP: return x.getSameDiff().math().logSumExp("out", x, axes);
            default: throw new IllegalArgumentException("unhandled op " + op);
        }
    }

    /** Deterministic per-case data: a fixed seed derived from the case itself, not
     *  wall-clock/JVM entropy, so a failure reproduces exactly across reruns. */
    private static double[] deterministicData(long length, long seed) {
        Random random = new Random(seed);
        double[] data = new double[(int) length];
        for (int i = 0; i < data.length; i++) {
            data[i] = (random.nextDouble() - 0.5) * 4.0;
        }
        return data;
    }

    static final class Case {
        final Op op;
        final long length;
        final DataType dtype;

        Case(Op op, long length, DataType dtype) {
            this.op = op;
            this.length = length;
            this.dtype = dtype;
        }

        @Override
        public String toString() {
            return op + "_L" + length + "_" + dtype;
        }
    }

    static Stream<Case> gridProgramsCases() {
        List<Case> cases = new ArrayList<>();
        for (Op op : Op.values()) {
            for (long length : GRID_LENGTHS) {
                for (DataType dtype : new DataType[] {DataType.FLOAT, DataType.HALF, DataType.DOUBLE}) {
                    cases.add(new Case(op, length, dtype));
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("gridProgramsCases")
    @DisplayName("GRID full-axis reduce: op/length/dtype matrix")
    public void testGridProgramsRawBitParity(Case c) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "raw-bit parity targets native CUDA — skipping without CUDA");
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton unavailable — skipping");

        double[] input = deterministicData(c.length, c.op.ordinal() * 1_000_003L + c.length + c.dtype.ordinal());
        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("input", c.dtype, c.length);
            apply(c.op, x, 0);
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        INDArray raw = Nd4j.createFromArray(input).castTo(c.dtype);
        placeholders.put("input", raw);
        try {
            assertGridProgramsMatchesNative(c.toString(), factory, placeholders);
        } finally {
            raw.close();
        }
    }

    // Task 286: every GPU GRID lane must compile, never silently execute native.
    static Stream<Arguments> gpuGridLaneCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : new LaneUnderTest[] {
                LaneUnderTest.TRITON, LaneUnderTest.NVRTC, LaneUnderTest.PTX, LaneUnderTest.VULKAN}) {
            for (Op op : Op.values()) {
                for (long length : new long[] {0, 1, 513, 65535, 300001}) {
                    for (DataType type : new DataType[] {
                            DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE}) {
                        cases.add(Arguments.of(lane, new Case(op, length, type)));
                    }
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("gpuGridLaneCases")
    void testGpuGridLaneReplayParity(LaneUnderTest lane, Case c) {
        lane.requireRunnable();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Environment env = Nd4j.getEnvironment();
        final boolean previousHelpers = env.helpersAllowed();
        final Runnable restoreLaneEnvironment = lane.applyEnvironment();
        final int previousLevel = Nd4j.getNativeOps().dspDiagGetLevel();
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope scope = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.JIT | DspDiagnostics.GRAPH_REPLAY);
             SameDiff reference = SameDiff.create(); SameDiff candidate = SameDiff.create();
             INDArray raw = Nd4j.create(c.dtype, c.length)) {
            DspDiagnostics.setLevel(Math.max(previousLevel, DspDiagnostics.LEVEL_DETAILED));
            apply(c.op, reference.placeHolder("input", c.dtype, c.length), 0);
            apply(c.op, candidate.placeHolder("input", c.dtype, c.length), 0);
            reference.setOutputs("out");
            candidate.setOutputs("out");
            candidate.setGraphExecutionMode(lane.mode);
            candidate.setDspAutoCompileEnabled(true);
            candidate.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> placeholders = new LinkedHashMap<>();
            placeholders.put("input", raw);
            for (int step = 0; step < 4; ++step) {
                // Distinct contents expose stale partials/tickets across launches.
                try (INDArray input = Nd4j.createFromArray(deterministicData(
                        c.length, c.length + 17L * step + c.op.ordinal())).castTo(c.dtype)) {
                    raw.assign(input);
                }
                InferenceSession.setDynamicShapePlanEnabled(false);
                env.allowHelpers(false);
                INDArray expected = reference.output(placeholders, "out").get("out").dup();
                env.allowHelpers(previousHelpers);
                InferenceSession.setDynamicShapePlanEnabled(true);
                try (INDArray actual = candidate.output(placeholders, "out").get("out").dup()) {
                    assertEquals(expected.dataType(), actual.dataType(), lane + "/" + c + " output dtype");
                    assertRawBitsEqual(lane + "/" + c, step, expected.dataType(), expected, actual);
                } finally {
                    expected.close();
                }
            }
            lane.assertEmittedInLane(candidate.dsp(), candidate.getVariableOutputOp("out").opName(),
                    DspDiagnostics.getJsonReport(), lane + "/" + c);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            env.allowHelpers(previousHelpers);
            restoreLaneEnvironment.run();
        }
    }

    // grid286: GRID coordinates are independent of accumulator dtype and view offsets.
    static Stream<Arguments> gpuGridOffsetCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : new LaneUnderTest[] {
                LaneUnderTest.TRITON, LaneUnderTest.NVRTC, LaneUnderTest.PTX, LaneUnderTest.VULKAN}) {
            for (Op op : Op.values()) {
                for (long length : new long[] {1, 255, 257, 513, 65535, 300001}) {
                    for (DataType type : new DataType[] {
                            DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE}) {
                        for (int stride : new int[] {1, 2}) {
                            cases.add(Arguments.of(lane, new Case(op, length, type), stride));
                        }
                    }
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} {1} offset=5 stride={2}")
    @MethodSource("gpuGridOffsetCases")
    void testGpuGridLaneOffsetReplayParity(LaneUnderTest lane, Case c, int stride) {
        lane.requireRunnable();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Environment env = Nd4j.getEnvironment();
        final boolean previousHelpers = env.helpersAllowed();
        final Runnable restoreLaneEnvironment = lane.applyEnvironment();
        final int previousLevel = Nd4j.getNativeOps().dspDiagGetLevel();
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope scope = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.JIT | DspDiagnostics.GRAPH_REPLAY);
             SameDiff reference = SameDiff.create(); SameDiff candidate = SameDiff.create();
             INDArray backing = Nd4j.create(c.dtype, stride * c.length + 11);
             INDArray raw = backing.get(NDArrayIndex.interval(5, stride, 5 + stride * c.length))) {
            DspDiagnostics.setLevel(Math.max(previousLevel, DspDiagnostics.LEVEL_DETAILED));
            apply(c.op, reference.placeHolder("input", c.dtype, c.length), 0);
            apply(c.op, candidate.placeHolder("input", c.dtype, c.length), 0);
            reference.setOutputs("out");
            candidate.setOutputs("out");
            candidate.setGraphExecutionMode(lane.mode);
            candidate.setDspAutoCompileEnabled(true);
            candidate.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> placeholders = new LinkedHashMap<>();
            placeholders.put("input", raw);
            for (int step = 0; step < 4; ++step) {
                // Guard values expose treating a view-relative address as an allocation offset.
                backing.assign(97 + step);
                try (INDArray input = Nd4j.createFromArray(deterministicData(
                        c.length, 31L * step + c.op.ordinal() + c.length)).castTo(c.dtype)) {
                    raw.assign(input);
                }
                InferenceSession.setDynamicShapePlanEnabled(false);
                env.allowHelpers(false);
                INDArray expected;
                // The oracle gets independent contiguous storage, not the same view-indexing path.
                try (INDArray contiguousInput = raw.dup('c')) {
                    Map<String, INDArray> referencePlaceholders = new LinkedHashMap<>();
                    referencePlaceholders.put("input", contiguousInput);
                    expected = reference.output(referencePlaceholders, "out").get("out").dup();
                }
                env.allowHelpers(previousHelpers);
                InferenceSession.setDynamicShapePlanEnabled(true);
                try (INDArray actual = candidate.output(placeholders, "out").get("out").dup()) {
                    assertEquals(expected.dataType(), actual.dataType(), lane + "/" + c + " output dtype");
                    assertRawBitsEqual(lane + "/offset/" + c, step, expected.dataType(), expected, actual);
                } finally {
                    expected.close();
                }
            }
            lane.assertEmittedInLane(candidate.dsp(), candidate.getVariableOutputOp("out").opName(),
                    DspDiagnostics.getJsonReport(), lane + "/offset/" + c);
        } finally {
            DspDiagnostics.setLevel(previousLevel);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            env.allowHelpers(previousHelpers);
            restoreLaneEnvironment.run();
        }
    }

    // ───────────────────────── shared harness ─────────────────────────

    private void assertGridProgramsMatchesNative(String label, Supplier<SameDiff> factory,
            Map<String, INDArray> placeholders) {
        INDArray reference;
        DataType outputDtype;
        try (SameDiff nativeGraph = factory.get()) {
            nativeGraph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
            reference = nativeGraph.output(placeholders, "out").get("out").dup();
            outputDtype = reference.dataType();
        }

        Environment env = Nd4j.getEnvironment();
        boolean compileAllBefore = env.tritonCompileAll();
        boolean alwaysCompileBefore = env.tritonAlwaysCompile();
        String includeBefore = env.tritonIncludeTypes();
        try {
            env.setTritonCompileAll(true);
            env.setTritonAlwaysCompile(true);
            env.setTritonIncludeTypes(TRITON_INCLUDE_TYPES);
            try (SameDiff tritonGraph = factory.get()) {
                tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    long startNanos = System.nanoTime();
                    INDArray actual = tritonGraph.output(placeholders, "out").get("out").dup();
                    long elapsedNanos = System.nanoTime() - startNanos;
                    if (step == 0) {
                        // Step 0 is the only call that can include DSP plan compilation and
                        // Triton PTX-JIT -- the compile-time regression window. Logged, not
                        // asserted against a ceiling: JIT wall time is
                        // machine-dependent, but this line is what regresses visibly once a
                        // lane's gridPrograms hook lands and this number should drop.
                        log.info("{}: Triton compile+first-call wall time = {} ms",
                                label, elapsedNanos / 1_000_000.0);
                    }
                    assertRawBitsEqual(label, step, outputDtype, reference, actual);
                    actual.close();
                }
                assertTritonCompiled(label, tritonGraph);
            }
        } finally {
            env.setTritonCompileAll(compileAllBefore);
            env.setTritonAlwaysCompile(alwaysCompileBefore);
            env.setTritonIncludeTypes(includeBefore);
            reference.close();
        }
    }

    /** Fails loudly if this row silently stayed native instead of compiling through
     *  Triton -- a raw-bit match against the SLOT_BY_SLOT reference proves nothing about
     *  the gridPrograms path if the TRITON-mode graph never actually produced a
     *  Triton island for it. */
    private static void assertTritonCompiled(String label, SameDiff tritonGraph) {
        DspDebugger.PlanReport report = DspDebugger.attach(tritonGraph).analyzePlan();
        int islands = 0;
        for (int seg = 0; seg < report.numSegments; seg++) {
            islands += DspPlanAssertions.getSegmentIslandUnitCount(tritonGraph, seg);
        }
        assertTrue(islands > 0,
                label + ": no Triton island compiled across " + report.numSegments
                        + " segment(s) -- the raw-bit comparison exercised native only, so it "
                        + "cannot stand as a gridPrograms regression oracle");
    }

    /** Raw bit pattern of element {@code i}, as a sign-extension-safe {@code long}.
     *  FLOAT32/DOUBLE reinterpret directly; HALF/BFLOAT16 have no Java bit-reinterpret
     *  primitive, so the whole array is bitcast once to INT16 and read back masked to 16
     *  bits -- the same technique NvrtcPtxCastRoundingParityTest#rawBits uses. */
    private static long rawBits(INDArray array, DataType dtype, int i) {
        switch (dtype) {
            case FLOAT:
                return Float.floatToRawIntBits(array.getFloat(i)) & 0xFFFFFFFFL;
            case DOUBLE:
                return Double.doubleToRawLongBits(array.getDouble(i));
            case HALF:
            case BFLOAT16: {
                INDArray asInt16 = Nd4j.exec(new BitCast(array, DataType.INT16))[0];
                try {
                    return asInt16.getInt(i) & 0xFFFFL;
                } finally {
                    asInt16.close();
                }
            }
            default:
                throw new IllegalArgumentException("rawBits: unsupported dtype " + dtype);
        }
    }

    private static void assertRawBitsEqual(String label, int step, DataType dtype, INDArray expected,
            INDArray actual) {
        assertEquals(expected.length(), actual.length(), label + " step " + step + " output length");
        List<Long> mismatchPositions = new ArrayList<>();
        for (int i = 0; i < expected.length(); i++) {
            long e = rawBits(expected, dtype, i);
            long a = rawBits(actual, dtype, i);
            if (e != a) mismatchPositions.add((long) i);
        }
        if (mismatchPositions.isEmpty()) return;
        StringBuilder shown = new StringBuilder();
        for (int p = 0; p < Math.min(6, mismatchPositions.size()); p++) {
            int i = mismatchPositions.get(p).intValue();
            shown.append(String.format(" [i=%d native=0x%x triton=0x%x]", i,
                    rawBits(expected, dtype, i), rawBits(actual, dtype, i)));
        }
        assertEquals(0, mismatchPositions.size(), String.format("%s step %d: %d/%d elements differ%s",
                label, step, mismatchPositions.size(), expected.length(), shown));
    }
}
