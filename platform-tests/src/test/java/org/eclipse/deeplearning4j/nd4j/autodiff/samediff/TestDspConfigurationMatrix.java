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
import org.eclipse.deeplearning4j.model.benchmark.BenchmarkConfig;
import org.eclipse.deeplearning4j.model.benchmark.BenchmarkConfigApplier;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspDebugger;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Restores the DSP 8-configuration regression matrix referenced by
 * {@code platform-tests/run-dsp-matrix.sh} and by the "DSP Configuration Matrix" /
 * "Key Regression Test Classes" sections of {@code AGENTS.md}.
 *
 * <p>This class did not exist anywhere in git history; the script and docs referenced
 * it without a backing test (see ADR-0137 "Lowering Plan Compiler and Emitter
 * Interfaces", which documents this exact gap). None of the existing candidate classes
 * ({@code TestDspCaptureConfigMatrix} — a 320-combo capture-config matrix with a
 * different naming/purpose; {@code TestDspConfigEnumeration} — raw env-flag
 * enumeration with no golden comparison; {@link DspLifecycleValidationTest} — a
 * {@code BenchmarkConfig}-parameterized suite with no 8-name list matching this one)
 * cover this exact 8-config sweep with a single golden comparison, phase assertions,
 * and a "DSP health OK" summary line, so this class fills the gap rather than
 * re-pointing the script.
 *
 * <p>Each of the 8 named configs below corresponds 1:1 (same order) with the
 * {@code CONFIGS} array in {@code run-dsp-matrix.sh} — keep both in sync.
 *
 * <p>Pattern follows {@link DspLifecycleValidationTest}: build a tiny MLP, run a
 * {@code SLOT_BY_SLOT} reference as the golden, apply the named {@link BenchmarkConfig}
 * via {@link BenchmarkConfigApplier#apply(BenchmarkConfig)}, re-run under the
 * configured mode, and compare element-wise against the golden. The fixture is scaled
 * (He-ish: weights {@code / sqrt(fanIn)}, unscaled unit-variance inputs) so activations
 * are O(1) rather than O(1e-3) — a fixed single tolerance cannot be meaningful if the
 * signal itself is comparable to the tolerance, so a non-degeneracy guard fails loudly
 * (as a fixture error, not a skipped assumption) if the golden output ever collapses
 * toward zero. TF32 is forced off on every config (including the golden) via explicit
 * {@code cublasTf32(false)}/{@code tritonTf32(false)}, since
 * {@code BenchmarkConfigApplier.apply()} applies those two flags unconditionally from
 * the config regardless of {@code isTriton()}. All 8 configs therefore use a single
 * strict FP32 tolerance; if a config genuinely needs more slack than that, that is a
 * correctness finding to report, not a tolerance to widen here.
 *
 * <p>Configs that compile a native DSP plan (every config except the two
 * {@code SLOT_BY_SLOT_*} ones) run for {@link #REPLAY_STEPS} fixed-shape steps and
 * assert full capture/replay via {@link DspPlanAssertions}, including
 * {@code AUTO_defaults} — on a CUDA-capable build, AUTO is expected to resolve to a
 * capture-capable backend and reach {@code REPLAYING} just like the other non-slot
 * configs (see {@code DspLifecycleValidationTest#testStaticKvLargePrefillDecode}, which
 * asserts {@code assertFullyReplaying} for its AUTO-mode config).
 *
 * <p><b>Running a single configuration:</b> use {@code ./run-dsp-matrix.sh --config NAME}.
 * Surefire's method filter cannot select one parameterized invocation (neither
 * {@code testConfiguration[CUDA_GRAPHS_frozen]} nor an index form matches anything), so
 * {@link #dspConfigurations()} narrows itself to the {@code dsp.matrix.config} property:
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=TestDspConfigurationMatrix \
 *       -Ddsp.matrix.config=CUDA_GRAPHS_frozen \
 *       -Dbackend.artifactId=nd4j-cuda-12.9 \
 *       2&gt;&amp;1 | tee /tmp/dsp-matrix-CUDA_GRAPHS_frozen.log
 * </pre>
 */
@Slf4j
@Tag(TagNames.FULL_CI)
public class TestDspConfigurationMatrix {

    // ─── Tolerance ──────────────────────────────────────────────────────────
    // Single strict FP32 tolerance for every config. With TF32 forced off (see
    // class javadoc) and a rescaled O(1) fixture, native kernels executed via a
    // different DSP path (replay, Triton codegen) should match the SLOT_BY_SLOT
    // golden to within ordinary FP32 rounding. Do NOT widen this to make a
    // specific config pass — a mismatch beyond this bound is a bug to report.
    private static final double STRICT_RTOL = 1e-4;
    private static final double STRICT_ATOL = 1e-6;

    // Non-degeneracy floor: the golden output must clear this multiple of atol
    // or the comparison is vacuous (a completely wrong/zero output would still
    // satisfy "absDiff <= atol"). Failure here is a fixture bug, not a test
    // failure in the thing under test — see the guard in testConfiguration().
    private static final double NON_DEGENERACY_FACTOR = 100.0;

    private static final long FIXED_SEED = 123456L;

    private static final int MLP_BATCH = 2;
    private static final int MLP_IN = 16;
    private static final int MLP_HIDDEN = 32;

    private static final int WARMUP_STEPS = 5;
    private static final int REPLAY_STEPS = 20;

    // Single-config selection, forwarded to the fork by platform-tests/pom.xml.
    private static final String SELECTED_CONFIG_PROPERTY = "dsp.matrix.config";

    // The production TRITON include list (TestDspValidation, TestMythicPdfRegression).
    // BenchmarkConfigApplier.apply() is a no-op for every Triton-specific knob unless
    // tritonIncludeTypes is non-empty (BenchmarkConfig#isTriton() gates the whole push
    // block). Admission follows shouldStayNativeOrdered() in SectionTypeConfig.h:
    // without compileAll only ELEMENTWISE/IDENTITY sections compile; with compileAll
    // the list is a whitelist on top of those two. MATMUL is not listed, so matmul
    // sections — and the relu epilogues absorbed into them — always stay native here,
    // which is why the fixture carries a standalone elementwise prologue and a
    // layer_norm (see buildMlp).
    private static final String TRITON_INCLUDE_TYPES =
            "CONST_GEN,GATHER,CONCAT,SPLIT,STACK,NORMALIZATION,ATTENTION";

    @AfterEach
    public void afterEach() {
        // BenchmarkConfigApplier.apply() resets and re-applies every DSP/Triton knob
        // it manages on every call (its "neutral baseline" reset block runs first),
        // so per-config env state cannot leak between parameterized invocations here.
        // The one thing it does NOT own is DspDiagnostics categories/level, which some
        // configs enable as a side effect (tritonGraphCapture / CUDA_GRAPHS
        // auto-enable COMPILE|FALLBACK|BACKEND at LEVEL_DETAILED) — reset those
        // explicitly so they don't leak into the next parameterized invocation or test
        // class, exactly as DspLifecycleValidationTest#afterEach documents (a leaked
        // EXECUTE category previously caused a real divergence in
        // DspSlotLifecycleAuditTest when run as part of a batch).
        Nd4j.getExecutioner().commit();
        DspDiagnostics.setCategories(DspDiagnostics.NONE);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_SUMMARY);
    }

    static Stream<String> dspConfigurations() {
        // Order mirrors CONFIGS in run-dsp-matrix.sh — keep both in sync.
        List<String> configs = List.of(
                "SLOT_BY_SLOT_baseline",
                "SLOT_BY_SLOT_batchedGemm",
                "AUTO_defaults",
                "AUTO_frozen",
                "TRITON_sectionFusion",
                "TRITON_compileAll",
                "TRITON_frozen_batchedGemm",
                "CUDA_GRAPHS_frozen"
        );
        String selected = System.getProperty(SELECTED_CONFIG_PROPERTY, "").trim();
        if (selected.isEmpty()) {
            return configs.stream();
        }
        if (!configs.contains(selected)) {
            throw new IllegalArgumentException("Unknown " + SELECTED_CONFIG_PROPERTY + "='" + selected
                    + "'; expected one of " + configs);
        }
        return Stream.of(selected);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("dspConfigurations")
    @DisplayName("DSP 8-config matrix: golden (SLOT_BY_SLOT) vs configured execution path")
    public void testConfiguration(String configName) {
        BenchmarkConfig cfg = buildConfig(configName);
        assumeBackendAvailable(configName, cfg);

        boolean expectReplay = expectsDspPlan(configName);
        int steps = expectReplay ? REPLAY_STEPS : WARMUP_STEPS;

        Nd4j.getRandom().setSeed(FIXED_SEED);
        // He-ish scaling (weights / sqrt(fanIn), unit-variance inputs) keeps
        // activations O(1) through two ReLU layers instead of collapsing toward
        // zero, so STRICT_ATOL is actually discriminating (see class javadoc).
        INDArray xScale = Nd4j.randn(DataType.FLOAT, MLP_IN).muli(0.25).addi(1.0);
        INDArray w0 = Nd4j.randn(DataType.FLOAT, MLP_IN, MLP_HIDDEN).muli(1.0 / Math.sqrt(MLP_IN));
        INDArray lnGain = Nd4j.randn(DataType.FLOAT, MLP_HIDDEN).muli(0.1).addi(1.0);
        INDArray lnBias = Nd4j.randn(DataType.FLOAT, MLP_HIDDEN).muli(0.1);
        INDArray w1 = Nd4j.randn(DataType.FLOAT, MLP_HIDDEN, MLP_IN).muli(1.0 / Math.sqrt(MLP_HIDDEN));
        INDArray w2 = Nd4j.randn(DataType.FLOAT, MLP_IN, MLP_HIDDEN / 4).muli(1.0 / Math.sqrt(MLP_IN));

        List<INDArray> inputs = new ArrayList<>();
        for (int i = 0; i < steps; i++) {
            inputs.add(Nd4j.randn(DataType.FLOAT, MLP_BATCH, MLP_IN));
        }

        SameDiff golden = buildMlp(xScale.dup(), w0.dup(), lnGain.dup(), lnBias.dup(), w1.dup(), w2.dup());
        SameDiff tested = buildMlp(xScale.dup(), w0.dup(), lnGain.dup(), lnBias.dup(), w1.dup(), w2.dup());

        List<Map<String, INDArray>> goldenOutputs = new ArrayList<>();
        List<Map<String, INDArray>> testedOutputs = new ArrayList<>();
        try {
            BenchmarkConfig refCfg = baseConfig("REF_SLOT_BY_SLOT")
                    .executionMode(GraphExecutionMode.SLOT_BY_SLOT);
            goldenOutputs = runSteps(golden, refCfg, inputs);

            double maxAbsGolden = maxAbsOut(goldenOutputs);
            double floor = NON_DEGENERACY_FACTOR * STRICT_ATOL;
            if (maxAbsGolden < floor) {
                fail(configName + ": fixture error — golden 'out' is degenerate (max|golden|="
                        + maxAbsGolden + ", required >= " + floor + " = " + NON_DEGENERACY_FACTOR
                        + "x STRICT_ATOL). Fix the MLP fixture scaling; do not weaken STRICT_ATOL "
                        + "to compensate.");
            }

            testedOutputs = runSteps(tested, cfg, inputs);

            assertTrue(goldenOutputs.size() == testedOutputs.size(),
                    configName + ": step count differs between golden and tested runs");
            double worstAbsOverall = 0;
            double worstRelOverall = 0;
            for (int step = 0; step < goldenOutputs.size(); step++) {
                double[] worst = assertOutputsClose(goldenOutputs.get(step), testedOutputs.get(step),
                        STRICT_RTOL, STRICT_ATOL, configName + " step=" + step);
                worstAbsOverall = Math.max(worstAbsOverall, worst[0]);
                worstRelOverall = Math.max(worstRelOverall, worst[1]);
            }
            log.info("[{}] accuracy vs golden: worstAbs={} worstRel={} (rtol={} atol={})",
                    configName, worstAbsOverall, worstRelOverall, STRICT_RTOL, STRICT_ATOL);

            if (expectReplay) {
                DspPlanAssertions.assertNoCaptureFailures(tested, configName);
                DspPlanAssertions.assertNoPhaseContractViolations(tested, configName);
                DspPlanAssertions.assertFullyReplaying(tested, configName);
            }
            if (cfg.getExecutionMode() == GraphExecutionMode.TRITON) {
                assertTritonIslandsCompiled(configName, tested);
            }

            logDspHealth(configName, expectReplay, tested);
        } finally {
            for (Map<String, INDArray> out : goldenOutputs) closeAll(out);
            for (Map<String, INDArray> out : testedOutputs) closeAll(out);
            for (INDArray in : inputs) in.close();
            xScale.close();
            w0.close();
            lnGain.close();
            lnBias.close();
            w1.close();
            w2.close();
            golden.close();
            tested.close();
        }
    }

    // ─── Config construction ────────────────────────────────────────────────

    /**
     * Base config with TF32 explicitly forced off. {@code BenchmarkConfigApplier.apply()}
     * calls {@code env.setCublasTf32Enabled(config.isCublasTf32())} and
     * {@code env.setTritonTf32Enabled(config.isTritonTf32())} unconditionally (not
     * gated by {@code isTriton()}), so this is authoritative for every config built
     * from it, independent of {@code BenchmarkConfig}'s own field defaults.
     */
    private static BenchmarkConfig baseConfig(String name) {
        return BenchmarkConfig.create(name).cublasTf32(false).tritonTf32(false);
    }

    private static BenchmarkConfig buildConfig(String name) {
        switch (name) {
            case "SLOT_BY_SLOT_baseline":
                return baseConfig(name).executionMode(GraphExecutionMode.SLOT_BY_SLOT);
            case "SLOT_BY_SLOT_batchedGemm":
                // dspBatchedGemm is a DSP-plan knob; SLOT_BY_SLOT never compiles a
                // plan, so this is a bisection control proving the flag is harmless
                // with no plan present. The replay-path exercise of this flag is
                // covered by TRITON_frozen_batchedGemm below.
                return baseConfig(name)
                        .executionMode(GraphExecutionMode.SLOT_BY_SLOT)
                        .dspBatchedGemm(true);
            case "AUTO_defaults":
                return baseConfig(name).executionMode(GraphExecutionMode.AUTO);
            case "AUTO_frozen":
                return baseConfig(name)
                        .executionMode(GraphExecutionMode.AUTO)
                        .dspFreezeMergeSegments(true);
            case "TRITON_sectionFusion":
                return baseConfig(name)
                        .executionMode(GraphExecutionMode.TRITON)
                        .tritonIncludeTypes(TRITON_INCLUDE_TYPES)
                        .tritonSectionFusion(true)
                        .tritonGraphCapture(true);
            case "TRITON_compileAll":
                return baseConfig(name)
                        .executionMode(GraphExecutionMode.TRITON)
                        .tritonIncludeTypes(TRITON_INCLUDE_TYPES)
                        .tritonCompileAll(true)
                        .tritonGraphCapture(true);
            case "TRITON_frozen_batchedGemm":
                return baseConfig(name)
                        .executionMode(GraphExecutionMode.TRITON)
                        .tritonIncludeTypes(TRITON_INCLUDE_TYPES)
                        .tritonGraphCapture(true)
                        .dspFreezeMergeSegments(true)
                        .dspBatchedGemm(true);
            case "CUDA_GRAPHS_frozen":
                return baseConfig(name)
                        .executionMode(GraphExecutionMode.CUDA_GRAPHS)
                        .dspFreezeMergeSegments(true);
            default:
                throw new IllegalArgumentException("Unknown DSP matrix config: " + name);
        }
    }

    /** True for every config except the two SLOT_BY_SLOT ones, which never compile a DSP plan. */
    private static boolean expectsDspPlan(String name) {
        return !"SLOT_BY_SLOT_baseline".equals(name) && !"SLOT_BY_SLOT_batchedGemm".equals(name);
    }

    /**
     * Skip configs that target an unavailable backend capability, via a named JUnit
     * assumption (never a silent pass). Triton is gated purely on
     * {@code isTritonAvailable()} — Triton is multi-backend, never CUDA-only. CUDA_GRAPHS
     * has no meaning without a CUDA device and is gated on CUDA availability; this
     * intentionally does not follow {@link GraphExecutionMode}'s javadoc suggestion of
     * CPU-graph-backend portability for CUDA_GRAPHS, since no such backend exists yet
     * in this tree.
     */
    private static void assumeBackendAvailable(String name, BenchmarkConfig cfg) {
        if (cfg.getExecutionMode() == GraphExecutionMode.CUDA_GRAPHS) {
            assumeTrue(Nd4j.backends().isCudaAvailable(),
                    "CUDA_GRAPHS has no meaning without a CUDA device — skipping " + name);
        }
        if (cfg.getExecutionMode() == GraphExecutionMode.TRITON || cfg.isTriton()) {
            assumeTrue(isTritonAvailable(), "Triton unavailable — skipping " + name);
        }
    }

    /**
     * Deliberately does NOT catch Throwable: a native setup failure
     * (UnsatisfiedLinkError, ExceptionInInitializerError) must fail the test loudly,
     * not be silently reinterpreted as "Triton unavailable" and skip 3 configs.
     */
    private static boolean isTritonAvailable() {
        return Nd4j.getNativeOps().isTritonAvailable();
    }

    // ─── Fixture ────────────────────────────────────────────────────────────

    /**
     * Section layout under the TRITON configs (identifySections + shouldStayNativeOrdered):
     * <ul>
     *   <li>{@code xs = tanh(x * xScale)} — a standalone ELEMENTWISE section. It has no
     *       producer section, so it cannot be absorbed as a matmul epilogue, and
     *       ELEMENTWISE compiles in every TRITON config.</li>
     *   <li>{@code mmul + relu} — MATMUL with an absorbed epilogue; native (MATMUL is not
     *       in {@link #TRITON_INCLUDE_TYPES} and stays native under graph capture).</li>
     *   <li>{@code layer_norm} — NORMALIZATION; compiled only under compileAll, where it
     *       is explicitly included.</li>
     * </ul>
     * Without the first and third, every slot is a native gap, the segment is captured
     * as a native-only monolithic graph, and the TRITON configs exercise no Triton code.
     */
    private static SameDiff buildMlp(INDArray xScale, INDArray w0, INDArray lnGain, INDArray lnBias,
                                     INDArray w1, INDArray w2) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, MLP_BATCH, MLP_IN);
        SDVariable xScaleV = sd.var("xScale", xScale);
        SDVariable w0v = sd.var("w0", w0);
        SDVariable lnGainV = sd.var("lnGain", lnGain);
        SDVariable lnBiasV = sd.var("lnBias", lnBias);
        SDVariable w1v = sd.var("w1", w1);
        SDVariable w2v = sd.var("w2", w2);
        SDVariable xs = sd.math.tanh("xs", x.mul("xScaled", xScaleV));
        SDVariable h0 = sd.mmul("h0", xs, w0v);
        SDVariable a0 = sd.nn.relu("a0", h0, 0);
        SDVariable n0 = sd.nn.layerNorm("n0", a0, lnGainV, lnBiasV, false, 1);
        SDVariable h1 = sd.mmul("h1", n0, w1v);
        SDVariable a1 = sd.nn.relu("a1", h1, 0);
        sd.mmul("out", a1, w2v);
        sd.setOutputs("out");
        return sd;
    }

    // ─── Execution helpers ──────────────────────────────────────────────────

    private static List<Map<String, INDArray>> runSteps(
            SameDiff sd, BenchmarkConfig cfg, List<INDArray> inputs) {
        BenchmarkConfigApplier.apply(cfg);
        if (cfg.getExecutionMode() != null) {
            sd.setGraphExecutionMode(cfg.getExecutionMode());
        }
        if (cfg.getExecutionMode() != GraphExecutionMode.SLOT_BY_SLOT) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
        }
        List<Map<String, INDArray>> results = new ArrayList<>();
        for (INDArray in : inputs) {
            Map<String, INDArray> raw = sd.output(Map.of("x", in), "out");
            Map<String, INDArray> dup = new LinkedHashMap<>();
            for (Map.Entry<String, INDArray> e : raw.entrySet()) {
                INDArray v = e.getValue();
                dup.put(e.getKey(), v == null ? null : v.dup());
            }
            results.add(dup);
        }
        return results;
    }

    private static double maxAbsOut(List<Map<String, INDArray>> outputs) {
        double max = 0;
        for (Map<String, INDArray> out : outputs) {
            INDArray o = out.get("out");
            if (o == null) continue;
            INDArray oD = o.castTo(DataType.DOUBLE);
            long n = oD.length();
            for (long i = 0; i < n; i++) {
                double v = Math.abs(oD.getDouble(i));
                if (v > max) max = v;
            }
            if (oD != o && oD.closeable() && !oD.wasClosed()) {
                oD.close();
            }
        }
        return max;
    }

    /**
     * Compares golden vs tested outputs element-wise. On the first element whose
     * absolute AND relative error both exceed tolerance, fails with full context.
     * Returns {@code {worstAbs, worstRel}} observed across all compared elements
     * (even on a passing comparison) so callers can report measured divergence —
     * required evidence for deciding whether a tolerance is actually too tight,
     * rather than guessing.
     */
    private static double[] assertOutputsClose(Map<String, INDArray> golden, Map<String, INDArray> tested,
                                                 double rtol, double atol, String context) {
        double worstAbsAll = 0;
        double worstRelAll = 0;
        for (Map.Entry<String, INDArray> e : golden.entrySet()) {
            String name = e.getKey();
            INDArray a = e.getValue();
            INDArray b = tested.get(name);
            assertNotNull(b, context + ": output '" + name + "' missing in tested result");
            assertTrue(Arrays.equals(a.shape(), b.shape()),
                    context + ": output '" + name + "' shape mismatch golden="
                            + Arrays.toString(a.shape()) + " tested=" + Arrays.toString(b.shape()));
            INDArray goldenD = a.castTo(DataType.DOUBLE);
            INDArray testedD = b.castTo(DataType.DOUBLE);
            long n = goldenD.length();
            int firstBad = -1;
            double worstAbs = 0;
            double worstRel = 0;
            for (long i = 0; i < n; i++) {
                double gv = goldenD.getDouble(i);
                double tv = testedD.getDouble(i);
                double absDiff = Math.abs(gv - tv);
                double relDiff = absDiff / (Math.abs(gv) + 1e-12);
                if (absDiff > atol && relDiff > rtol) {
                    if (firstBad < 0) firstBad = (int) i;
                }
                if (absDiff > worstAbs) worstAbs = absDiff;
                if (relDiff > worstRel) worstRel = relDiff;
            }
            if (firstBad >= 0) {
                fail(context + ": output '" + name + "' diverges at index " + firstBad
                        + " golden=" + goldenD.getDouble(firstBad) + " tested=" + testedD.getDouble(firstBad)
                        + " (worstAbs=" + worstAbs + " worstRel=" + worstRel
                        + " atol=" + atol + " rtol=" + rtol + ")");
            }
            worstAbsAll = Math.max(worstAbsAll, worstAbs);
            worstRelAll = Math.max(worstRelAll, worstRel);
        }
        return new double[]{worstAbsAll, worstRelAll};
    }

    private static void closeAll(Map<String, INDArray> arrays) {
        if (arrays == null) return;
        for (INDArray arr : arrays.values()) {
            if (arr != null && arr.closeable() && !arr.wasClosed()) {
                arr.close();
            }
        }
    }

    /**
     * A plan whose every slot stayed native still reaches REPLAYING (as a native-only
     * monolithic graph) and matches the golden exactly, so accuracy and phase checks
     * alone cannot tell whether a TRITON config compiled anything. A captured Triton
     * segment carries REPLAY_UNIT_TRITON_ISLAND units in its composite schedule; the
     * native-only capture path clears that schedule.
     */
    private static void assertTritonIslandsCompiled(String configName, SameDiff sd) {
        DspDebugger.PlanReport report = DspDebugger.attach(sd).analyzePlan();
        if (Nd4j.getEnvironment().isCPU()) {
            int compiledSegments = 0;
            for (int seg = 0; seg < report.numSegments; seg++) {
                String backend = sd.dsp().segmentCompiledBackend(seg);
                String audit = sd.dsp().segmentCompilationAudit(seg);
                if (backend != null && backend.contains("Triton")
                        && audit != null && audit.contains("\"wasCompiled\":true")) {
                    compiledSegments++;
                }
            }
            assertTrue(compiledSegments > 0, configName + ": no Triton CPU segment compiled across "
                    + report.numSegments + " segment(s) — every slot ran natively, so this config did not exercise Triton");
            log.info("[{}] Triton CPU compiled segments: {} across {} segment(s)",
                    configName, compiledSegments, report.numSegments);
            return;
        }
        if (Nd4j.getBackend().getClass().getSimpleName().contains("Vulkan")) {
            int compiledSegments = 0;
            for (int seg = 0; seg < report.numSegments; seg++) {
                String backend = sd.dsp().segmentCompiledBackend(seg);
                String audit = sd.dsp().segmentCompilationAudit(seg);
                if (backend != null && backend.contains("Vulkan")
                        && audit != null && audit.contains("\"wasCompiled\":true")) {
                    compiledSegments++;
                }
            }
            assertTrue(compiledSegments > 0, configName + ": no Vulkan MLIR/SPIR-V segment compiled across "
                    + report.numSegments + " segment(s) — every slot ran natively, so this config did not exercise compiled execution");
            log.info("[{}] Vulkan compiled segments: {} across {} segment(s)",
                    configName, compiledSegments, report.numSegments);
            return;
        }
        int islands = 0;
        for (int seg = 0; seg < report.numSegments; seg++) {
            islands += DspPlanAssertions.getSegmentIslandUnitCount(sd, seg);
        }
        assertTrue(islands > 0, configName + ": no Triton island compiled across " + report.numSegments
                + " segment(s) — every slot ran as a native gap, so this config did not exercise Triton");
        log.info("[{}] Triton islands compiled: {} across {} segment(s)", configName, islands, report.numSegments);
    }

    private static void logDspHealth(String configName, boolean expectReplay, SameDiff sd) {
        if (!expectReplay) {
            log.info("[{}] DSP health OK mode=SLOT_BY_SLOT (no DSP plan expected)", configName);
            return;
        }
        DspDebugger.PlanReport report = DspDebugger.attach(sd).analyzePlan();
        int totalExec = 0;
        for (DspDebugger.SegmentReport seg : report.segments) {
            totalExec += seg.executionCount;
        }
        log.info("[{}] DSP health OK phase={} segments={} totalSegmentExec={}",
                configName, report.planPhase, report.numSegments, totalExec);
    }
}
