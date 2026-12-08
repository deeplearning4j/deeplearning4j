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

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Runs one SameDiff graph twice for the whole-space lane parity tests: once as native's own eager execution (DSP off,
 * the oracle) and once with its single segment pinned to the MLX lane and executed until the lane itself ran it.
 *
 * <p>The MLX lane is a whole-space lane: it holds each operand as one lazy tensor, so a row program runs as whole
 * tensors. A graph here is a single operation, so it compiles to exactly one segment, segment 0. Every comparison
 * is by canonical bits (NaN equal to NaN, a flipped zero sign a mismatch), except where a test names a declared
 * transcendental share through {@link #assertLaneParity}.
 */
final class WholeSpaceLaneRun {

    /** The MLX lane's backend name in a plan's segment pins. */
    static final String MLX = "MLX Apple Silicon";
    /** The coverage census's name for the MLX lane. */
    static final String MLX_ENGINE = LaneUnderTest.MLX.coverageEngineName;
    /** The coverage census's name for the StableHLO lowering the TPU backend compiles. */
    static final String STABLEHLO_ENGINE = LaneUnderTest.TPU.coverageEngineName;
    /** Explanation when a DOUBLE libm transcendental has no exact soft-binary64 form on Metal GPU. */
    static final String METAL_DOUBLE_LIBM =
            "Metal has no hardware float64: DOUBLE libm transcendentals have no exact soft-binary64 form on MLX Metal GPU";

    private static final long[] PROBE_SHAPE = {4, 4};
    private static volatile Boolean mlxAvailable;
    private static volatile Boolean mlxGpu;

    private WholeSpaceLaneRun() {
    }

    // ── host capability ─────────────────────────────────────────────────────────────────────────

    /** Whether this process's MLX default device is a GPU class (Metal or MLX CUDA), read from the catalog's
     *  registered transcendental evaluator ({@code MLX_DEVICE} on GPU, {@code EXACT} on CPU). */
    static boolean mlxDeviceIsGpu() {
        Boolean cached = mlxGpu;
        if (cached == null) {
            cached = "MLX_DEVICE".equals(TranscendentalUlp.evaluatorOf(MLX_ENGINE, TranscendentalUlp.inventoryReport()));
            mlxGpu = cached;
        }
        return cached;
    }

    /** True when MLX's active device is Apple Metal GPU (no hardware float64; DOUBLE uses FP64_SOFT_EXACT). */
    static boolean mlxIsMetalGpu() {
        return mlxDeviceIsGpu() && System.getProperty("os.name", "").toLowerCase(Locale.ROOT).contains("mac");
    }

    /** Whether the MLX lane is compiled into this binary and reports available for a plain add. A build/host
     *  capability probe through the shared DSP plan compiler, never a stand-in for an admission decision. */
    static boolean mlxAvailableOnThisHost() {
        Boolean cached = mlxAvailable;
        if (cached == null) {
            cached = probeMlx();
            mlxAvailable = cached;
        }
        return cached;
    }

    private static boolean probeMlx() {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, PROBE_SHAPE);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, PROBE_SHAPE);
            x.add(y).rename("out");
            sd.setOutputs("out");
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> probeInputs = new LinkedHashMap<>();
            probeInputs.put("x", Nd4j.rand(DataType.FLOAT, PROBE_SHAPE));
            probeInputs.put("y", Nd4j.rand(DataType.FLOAT, PROBE_SHAPE));
            sd.output(probeInputs, "out");
            DspHandle handle = sd.dsp();
            if (!handle.isCompiled()) return false;
            handle.setBackendPriority(MLX);
            return handle.availableBackends().contains(MLX);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    // ── the coverage census ─────────────────────────────────────────────────────────────────────

    /** The verdict a row reaches when the lane implements it through the central typed admission. */
    static final String CENTRAL_ADMISSION = "CENTRAL_TYPED_ADMISSION";

    /** The MLX lane implements {@code row} at {@code dtype} itself: the coverage verdict is the lane's own typed
     *  admission, never a decline of the whole-space presentation and never a native supply. */
    static void assertMlxAdmitsCentrally(String row, DataType dtype) {
        assumeTrue(mlxAvailableOnThisHost(), MLX + " is not built into this binary/host");
        KernelSpecContract.CoverageCell cell = KernelSpecContract.coverage(row, MLX_ENGINE, dtype);
        assertNotNull(cell, "the census carries no " + MLX_ENGINE + " cell for " + row + "/" + dtype);
        assertEquals(CENTRAL_ADMISSION, cell.getVerdict(), MLX_ENGINE + " " + row + "/" + dtype + ": verdict="
                + cell.getVerdict() + " cause=" + cell.getCause() + " detail=" + cell.getDetail());
    }

    /**
     * The same for the StableHLO lowering. A DOUBLE cell is asserted when the lowering holds DOUBLE storage at all (a
     * plain elementwise add is admitted at DOUBLE): a type the lowering converts is converted for every row, never
     * declined.
     */
    static void assertStableHloAdmitsCentrally(String row, DataType dtype) {
        KernelSpecContract.CoverageCell cell = KernelSpecContract.coverage(row, STABLEHLO_ENGINE, dtype);
        assumeTrue(cell != null, "the " + STABLEHLO_ENGINE + " engine registered no table for " + row + "/" + dtype
                + " in this artifact");
        if (dtype == DataType.DOUBLE) {
            KernelSpecContract.CoverageCell elementwise = KernelSpecContract.coverage("add", STABLEHLO_ENGINE, dtype);
            assumeTrue(elementwise != null && CENTRAL_ADMISSION.equals(elementwise.getVerdict()),
                    "the " + STABLEHLO_ENGINE + " lowering holds no DOUBLE storage in this artifact");
        }
        assertEquals(CENTRAL_ADMISSION, cell.getVerdict(), STABLEHLO_ENGINE + " " + row + "/" + dtype + ": verdict="
                + cell.getVerdict() + " cause=" + cell.getCause() + " detail=" + cell.getDetail());
    }

    // ── generator state ─────────────────────────────────────────────────────────────────────────

    /** Seeds the context generator and returns the action that puts it back to that entry state, so each execution
     *  of a context-seeded sampler draws what a fresh {@code setSeed} would. */
    static Runnable contextGenerator(long seed) {
        Nd4j.getRandom().setSeed(seed);
        final long root = Nd4j.getRandom().rootState();
        final long node = Nd4j.getRandom().nodeState();
        return () -> Nd4j.getRandom().setStates(root, node);
    }

    /** The action of a graph whose draws do not read the context generator. */
    static Runnable noGenerator() {
        return () -> { };
    }

    // ── running a graph ─────────────────────────────────────────────────────────────────────────

    private static Map<String, INDArray> duplicated(Map<String, INDArray> outputs, String... names) {
        Map<String, INDArray> copy = new LinkedHashMap<>();
        for (String name : names) {
            INDArray value = outputs.get(name);
            assertTrue(value != null, "the graph produced no output named " + name);
            copy.put(name, value.dup());
        }
        return copy;
    }

    /** Native's own result: the eager graph with DSP off, after {@code beforeCall}, the oracle every comparison is
     *  held to. */
    static Map<String, INDArray> runEager(SameDiff sd, Map<String, INDArray> inputs, Runnable beforeCall,
                                          String... outputs) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            beforeCall.run();
            return duplicated(sd.output(inputs, outputs), outputs);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    /**
     * The graph's segment 0 pinned to the MLX backend and executed until the lane ran it, with {@code beforeEachCall}
     * run before every execution. The segment's compile audit must show the lane compiled it with no native supplier
     * inside: the verdict "implemented" as opposed to "supplied by a native region".
     */
    static Map<String, INDArray> runMlxPinned(String testName, SameDiff sd, Map<String, INDArray> inputs,
                                              Runnable beforeEachCall, String... outputs) {
        InferenceSession.setDynamicShapePlanEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        beforeEachCall.run();
        sd.output(inputs, outputs);

        DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, testName + " warm-up");
        BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), 0, MLX);
        handle.invalidateSegmentCache(0);

        Map<String, INDArray> actual = DspPlanCompilation.executeUntilLaneExecuted(handle, beforeEachCall,
                () -> duplicated(sd.output(inputs, outputs), outputs),
                DspPlanCompilation.DEFAULT_MAX_LANE_SETTLE_CALLS, testName + " settle after override");
        String compiled = handle.segmentCompiledBackend(0);
        assertTrue(compiled != null && compiled.contains(MLX),
                testName + ": segment 0 was not compiled by " + MLX + ", was " + compiled);
        String audit = handle.segmentCompilationAudit(0);
        assertTrue(audit != null && audit.contains("\"wasCompiled\":true"),
                testName + ": the lane did not compile segment 0: " + audit);
        assertFalse(audit.contains("\"isNativeHandled\":true"),
                testName + ": a native supplier ran inside the MLX segment: " + audit);
        return actual;
    }

    // ── what an ordered region built ────────────────────────────────────────────────────────────

    /** The MLX lane's own size report of an ordered region (MlxKernelRegion.cpp's reportRegion). */
    private static final Pattern MLX_REGION = Pattern.compile(
            "mlx\\.region kind=(\\w+) strategy=(\\w+) extent=(-?\\d+) nodes=(\\d+) stages=(-?\\d+)");

    /**
     * One ordered region the MLX lane built, as it reported it through DSP diagnostics (category JIT): the {@code kind}
     * of region ({@code fold}, {@code scan}, {@code affine_scan}, {@code bounded_loop}), the {@code strategy} that
     * realized it ({@code UNROLL}, {@code HOST_SCAN}, {@code DEVICE_KERNEL}, {@code HOST_STAGED}), the {@code extent}
     * it covers (the scanned or folded axis, a loop's cap), the most MLX {@code nodes} one emission held and the
     * {@code stages} a staged loop ran.
     */
    static final class MlxRegion {
        final String kind;
        final String strategy;
        final long extent;
        final long nodes;
        final long stages;

        MlxRegion(String kind, String strategy, long extent, long nodes, long stages) {
            this.kind = kind;
            this.strategy = strategy;
            this.extent = extent;
            this.nodes = nodes;
            this.stages = stages;
        }

        @Override
        public String toString() {
            return kind + "/" + strategy + " extent=" + extent + " nodes=" + nodes + " stages=" + stages;
        }
    }

    /** The regions of {@code kind} the diagnostics report names, in the order the lane built them. */
    static List<MlxRegion> mlxRegions(String diagnosticsReport, String kind) {
        List<MlxRegion> regions = new ArrayList<>();
        Matcher matcher = MLX_REGION.matcher(diagnosticsReport);
        while (matcher.find()) {
            if (!matcher.group(1).equals(kind)) continue;
            regions.add(new MlxRegion(kind, matcher.group(2), Long.parseLong(matcher.group(3)),
                    Long.parseLong(matcher.group(4)), Long.parseLong(matcher.group(5))));
        }
        return regions;
    }

    /**
     * Runs {@code action} with the JIT diagnostics category recording into a cleared ring and returns the regions of
     * {@code kind} it built. The ring records at every level, so this needs no FULL level (which would echo every event
     * and perturb a replay); the previous categories and level are restored on exit.
     */
    static List<MlxRegion> recordMlxRegions(String kind, Runnable action) {
        try (DspDiagnostics.Scope ignored = DspDiagnostics.scope(DspDiagnostics.JIT)) {
            DspDiagnostics.clear();
            action.run();
            return mlxRegions(DspDiagnostics.getJsonReport(), kind);
        }
    }

    /** The regions of {@code regions} that cover {@code extent}. */
    static List<MlxRegion> regionsAtExtent(List<MlxRegion> regions, long extent) {
        List<MlxRegion> matching = new ArrayList<>();
        for (MlxRegion region : regions) if (region.extent == extent) matching.add(region);
        return matching;
    }

    // ── comparison ──────────────────────────────────────────────────────────────────────────────

    /** Every element widened to DOUBLE (exact for FLOAT, DOUBLE and the integer widths used here) and compared by
     *  canonical bits, so a lost or flipped zero sign fails and two NaNs agree. Shape and dtype must also agree. */
    static void assertBitExact(String testName, INDArray expected, INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), testName + ": shape mismatch");
        assertEquals(expected.dataType(), actual.dataType(), testName + ": dtype mismatch");
        double[] want = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] got = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        assertEquals(want.length, got.length, testName + ": element count");
        for (int i = 0; i < want.length; i++) {
            if (Double.doubleToLongBits(want[i]) != Double.doubleToLongBits(got[i])) {
                fail(String.format("%s element %d: expected=%.20g actual=%.20g", testName, i, want[i], got[i]));
            }
        }
    }

    /** The lane's output against native's through the one declaration: the share the catalog declares for {@code
     *  rows} on the MLX engine when there is one, else zero ULP. */
    static void assertLaneParity(String testName, List<String> rows, INDArray expected, INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), testName + ": shape mismatch");
        assertEquals(expected.dataType(), actual.dataType(), testName + ": dtype mismatch");
        if (KernelCatalogComparison.assertWithinDeclaredEngineBound(MLX_ENGINE, rows, testName, expected, actual)) {
            return;
        }
        TranscendentalUlp.assertWithin(testName, expected, actual, 0.0, i -> "");
    }

    // ── data ────────────────────────────────────────────────────────────────────────────────────

    static int elementCount(long... shape) {
        long count = 1;
        for (long dim : shape) count *= dim;
        return Math.toIntExact(count);
    }

    /** {@code values} (c order) as an array of {@code dtype} and {@code shape}. */
    static INDArray array(double[] values, DataType dtype, long... shape) {
        return Nd4j.createFromArray(values).reshape(shape).castTo(dtype);
    }

    /** Both signs over four decades: a sum of these is sensitive to its association at every length. */
    static double[] mixedMagnitudes(long seed, int count) {
        Random random = new Random(seed);
        double[] values = new double[count];
        for (int i = 0; i < count; i++) {
            double magnitude = Math.pow(10.0, random.nextDouble() * 4.0 - 2.0);
            values[i] = (random.nextBoolean() ? 1.0 : -1.0) * (0.5 + random.nextDouble()) * magnitude;
        }
        return values;
    }

    /** Factors close to one: a product of these stays representable and rounds at every step. */
    static double[] nearOne(long seed, int count) {
        Random random = new Random(seed);
        double[] values = new double[count];
        for (int i = 0; i < count; i++) values[i] = 1.0 + (random.nextDouble() - 0.5) * 0.04;
        return values;
    }

    /** Values in [-0.5, 0.5). */
    static double[] signedUniform(long seed, int count) {
        Random random = new Random(seed);
        double[] values = new double[count];
        for (int i = 0; i < count; i++) values[i] = random.nextDouble() - 0.5;
        return values;
    }
}
