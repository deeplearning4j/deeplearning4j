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

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.Digamma;
import org.nd4j.linalg.api.ops.custom.Igamma;
import org.nd4j.linalg.api.ops.custom.Igammac;
import org.nd4j.linalg.api.ops.custom.Lgamma;
import org.nd4j.linalg.api.ops.custom.Polygamma;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.random.custom.RandomPoisson;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Lane-admission + numerical-parity coverage for the specialMathExpr campaign
 * (LGAMMA/DIGAMMA/POLYGAMMA/IGAMMA/IGAMMAC, ADR-0141).
 *
 * <p>Two properties are checked for every op, independent of which backend this is run on:
 *
 * <ol>
 *   <li><b>Numerical parity:</b> the DSP-fused result (whichever lane, if any, actually admits
 *       the op's KernelSpec row on this build) matches the eager native result bit for bit over a
 *       curated edge-value set (poles, zero, tiny, huge, NaN, +-Inf, and the
 *       series/continued-fraction crossover point for igamma/igammac), or within the bound the
 *       central catalog declares for the row on the executing lane's engine (a transcendental
 *       leaf the target evaluates itself). LGAMMA/DIGAMMA/POLYGAMMA are multi-term composed
 *       {@code ExprGraph}s (Cody rational Gamma + Stirling series + sin(pi x) reduction;
 *       Euler-Maclaurin zeta summation), each a direct operator-for-operator port of the native
 *       algorithm in {@code KernelExprMath.cpp}, so bit-exact parity holds by construction.</li>
 *   <li><b>Admission matches the per-op design, not just "something ran":</b>
 *       <ul>
 *         <li>Every one of the five ops must NEVER show a "is generated from KernelSpec" line on
 *             the CPU-SDK lanes (ACL, NNAPI, OpenVINO, OneDnnGraph). ACL, NNAPI and OneDnnGraph are
 *             deliberately left without a {@code .compose(...)} call for any of the five; they
 *             decline with the lane's own no-supplier-for-ordinal reason. OpenVINO is a delegation
 *             lane (ADR-0184): its vendor op list is the whole of what it lowers, it never composes,
 *             and {@code OpenVinoKernelExprLane.cpp} rejects all five with the vendor reason (opset16
 *             has no lgamma, digamma, polygamma or regularized incomplete gamma op), so a segment
 *             holding one is refused whole and runs on another lane or native. MLX is NOT one of
 *             them: {@code MlxKernelExprLane.cpp}'s {@code mlxExprTable()} composes all five
 *             gamma-family ops (LGAMMA/DIGAMMA/POLYGAMMA directly; IGAMMA/IGAMMAC because it also maps
 *             {@code ExprOp::BOUNDED_LOOP}), unlike ACL/NNAPI/OpenVINO/OneDnnGraph, so it belongs in
 *             {@link #COMPOSING_LANE_TAGS} instead. This assertion needs no backend-availability
 *             guard: it must hold on every build.</li>
 *         <li>Each op SHOULD show a "is generated from KernelSpec" line on whichever of its own
 *             composing lanes ({@link SpecialOp#composingLaneTags}: {Triton, Nvrtc, Ptx, Cpu, Mlx}
 *             for all five ops) is actually live
 *             in this JVM. Which lanes are live depends on the backend under test (CUDA machine
 *             with Triton/NVRTC/PTX JIT vs. CPU machine with the CPU-MLIR lane vs. a
 *             {@code -Ptest-vulkan} run), so this half of the check is soft: it only asserts
 *             admission if the diagnostics show that lane infrastructure actually attempted to
 *             fuse something at all in this run; if none of an op's own composing lanes are
 *             live, the positive-admission half is skipped (the numerical-parity check above
 *             still must pass regardless, against whichever path -- composed or native/legacy
 *             fallback -- actually ran).</li>
 *       </ul>
 *   </li>
 * </ol>
 *
 * <p>A third method, {@link #poissonPtrsSurvivesLgammaRewire()}, is a regression guard for
 * {@code RandomGenerationContract.cpp}'s {@code poissonLogBound}: without a real LGAMMA
 * {@code ExprOp}, {@code log(k!)} would need a 10-entry {@code logFactorialSmall} lookup table
 * (k &lt; 10) plus a hand-rolled 10-term Stirling series (k &gt;= 10) instead. {@code poissonLogBound}
 * reads {@code log(k!) = lgamma(k + 1)} directly through the real LGAMMA intrinsic, the same
 * algorithm {@code samplePoisson}'s PTRS branch calls natively ({@code random_samplers.h:146},
 * {@code math::sd_lgamma<T, T>(k + T(1))}). This test does not (and cannot, for a random
 * sampler) assert bit-exact parity; it asserts the empirical mean/variance of a
 * large-lambda Poisson sample (large lambda is what selects the PTRS branch in the first place)
 * stay within a standard statistical tolerance of lambda, which would fail if
 * {@code poissonLogBound} shifted the PTRS accept/reject boundary.
 *
 * <p>Lane-tag strings used below ("Triton", "NVRTC", "PTX", "Acl", "Nnapi", "OpenVino", "Mlx",
 * "OneDnnGraph", "Vulkan") are read from the native {@code "<Lane>KernelExprLane: %s is generated
 * from KernelSpec %s"} call sites and the central emission path's {@code "<engine>: ..."} form
 * (normalized by {@link #laneTag}), and the {@code DspHandle#segmentCompiledBackend} tag used by
 * the existing {@code TritonKernelExprLaneParityTest}/{@code NvrtcKernelExprLaneParityTest}. Vulkan
 * has no such per-lane "is generated from KernelSpec" diagnostic line
 * (its compile diagnostics go through {@code VulkanPipelineCache}'s cache HIT/MISS/rebuilt
 * lines keyed by op name instead); the CPU-MLIR tag is assumed to be "Cpu" by the same naming
 * convention as the other {@code <Lane>KernelExprLane} log sites and has not been independently
 * confirmed against a real log.
 */
class SpecialMathLaneParityTest {

    /** {@code "<Lane>KernelExprLane: X is generated from KernelSpec Y"} from a lane's own log site,
     *  or {@code "<engine>: X is generated from KernelSpec Y"} from the central emission path; group 1
     *  is the lane token {@link #laneTag} normalizes. */
    private static final Pattern LANE_GENERATED = Pattern.compile(
            "(?<![\\w])(\\w+?)(?:KernelExprLane)?: (\\S+) is generated from KernelSpec (\\S+)");

    /** The lane tag for a generated line's lane token: the class-name prefix as logged, or the tag
     *  of the engine name the central emission path logs. */
    private static String laneTag(String token) {
        switch (token) {
            case "triton": return "Triton";
            case "nvrtc": return "Nvrtc";
            case "ptx": return "Ptx";
            case "cpu_mlir": return "Cpu";
            case "acl": return "Acl";
            case "nnapi": return "Nnapi";
            case "openvino": return "OpenVino";
            case "mlx": return "Mlx";
            case "onednn_graph": return "OneDnnGraph";
            default: return token;
        }
    }

    /** CPU-SDK lanes that decline ALL five special-math ops, every time. MLX is deliberately NOT
     *  here -- see {@link #COMPOSING_LANE_TAGS}. OpenVino is a delegation lane (ADR-0184): it lowers
     *  only the ops on its vendor list and composes nothing, and
     *  OpenVinoKernelExprLane.cpp rejects lgamma, digamma, polygamma, igamma and igammac with the
     *  reason that opset16 has no such op. OpenVinoLgammaDigammaLaneTest holds the lane to that
     *  decline for lgamma and digamma (pin refusal, no OpenVINO-compiled segment, native parity);
     *  this class asserts the "never generated" half for all five. */
    private static final String[] CPU_SDK_LANE_TAGS =
            {"Acl", "Nnapi", "OneDnnGraph", "OpenVino"};

    /** Every lane with its own "is generated from KernelSpec" diagnostic tag that composes at
     *  least one of these five ops. lgamma/digamma/polygamma compose on all five of Triton,
     *  Nvrtc, Ptx, Cpu, Mlx; igamma/igammac compose through the shared
     *  {@code ExprOp::BOUNDED_LOOP} intrinsic on the same five (Ptx opens it as a real
     *  label/branch loop over mutable registers, PtxKernelExprLane.h's ptxBoundedLoop), see
     *  {@link SpecialOp#composingLaneTags}. Vulkan has no such diagnostic line (class javadoc) so
     *  it is not in this set even though it composes all five. */
    private static final String[] COMPOSING_LANE_TAGS =
            {"Triton", "Nvrtc", "Ptx", "Cpu", "Mlx"};

    @FunctionalInterface
    interface Build2 {
        SDVariable build(SameDiff sd, SDVariable a, SDVariable b);
    }

    enum SpecialOp {
        LGAMMA("lgamma", 1, new String[]{"Triton", "Nvrtc", "Ptx", "Cpu", "Mlx"},
                (sd, a, b) -> new Lgamma(sd, a).outputVariable()),
        DIGAMMA("digamma", 1, new String[]{"Triton", "Nvrtc", "Ptx", "Cpu", "Mlx"},
                (sd, a, b) -> new Digamma(sd, a).outputVariable()),
        POLYGAMMA("polygamma", 2, new String[]{"Triton", "Nvrtc", "Ptx", "Cpu", "Mlx"},
                (sd, a, b) -> new Polygamma(sd, a, b).outputVariable()),
        // igamma/igammac (task igammaSeries) compose through the shared ExprOp::BOUNDED_LOOP
        // intrinsic on Triton/Nvrtc/Ptx/Cpu/Mlx (and Vulkan, which has no diagnostic tag here -- see
        // class javadoc). Ptx maps ExprOp::BOUNDED_LOOP: its flat, register-allocated instruction
        // stream has a label/branch primitive and mutable registers, so ptxBoundedLoop opens the
        // loop for real and igamma/igammac compose there like lgamma/digamma/polygamma.
        // Mlx takes igamma/igammac on every device: a GPU-classified MLX table maps BOUNDED_LOOP
        // (kexprBoundedLoop, built by the loop region of MlxKernelRegion.h: one kernel thread per
        // element with a per-iteration early exit) and composes both like Triton/Nvrtc/Cpu;
        // the CPU-classified table supplies BOUNDED_LOOP and both ops as native regions inside the
        // MLX graph (MlxKernelExprLane.cpp). Mlx is
        // listed here so it is never asserted to decline either op.
        IGAMMA("igamma", 2, new String[]{"Triton", "Nvrtc", "Ptx", "Cpu", "Mlx"},
                (sd, a, b) -> new Igamma(sd, a, b).outputVariable()),
        IGAMMAC("igammac", 2, new String[]{"Triton", "Nvrtc", "Ptx", "Cpu", "Mlx"},
                (sd, a, b) -> new Igammac(sd, a, b).outputVariable());

        final String specName;
        final int arity;
        /** This op's own composing lanes, a subset of {@link #COMPOSING_LANE_TAGS}. Every lane
         *  in {@link #COMPOSING_LANE_TAGS} not listed here must decline this op (in addition to
         *  every CPU-SDK lane, which always declines all five). Empty would mean "declines
         *  everywhere" (task specialMathExpr's original premise for igamma/igammac, before task
         *  igammaSeries gave them a real ExprOp::BOUNDED_LOOP-backed composition); no current op
         *  is empty. */
        final String[] composingLaneTags;
        /** Derived: whether this op composes on at least one lane. */
        final boolean composesSomewhere;
        final Build2 build;

        SpecialOp(String specName, int arity, String[] composingLaneTags, Build2 build) {
            this.specName = specName;
            this.arity = arity;
            this.composingLaneTags = composingLaneTags;
            this.composesSomewhere = composingLaneTags.length > 0;
            this.build = build;
        }
    }

    static final class Case {
        final SpecialOp op;
        final DataType dtype;

        Case(SpecialOp op, DataType dtype) {
            this.op = op;
            this.dtype = dtype;
        }

        @Override
        public String toString() {
            return op + "_" + dtype;
        }
    }

    static Stream<Case> cases() {
        List<Case> out = new ArrayList<>();
        for (SpecialOp op : SpecialOp.values()) {
            for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
                out.add(new Case(op, dtype));
            }
        }
        return out.stream();
    }

    // ── Edge-value operand pairs, per op (first operand "a", second "b") ────────
    //
    // lgamma/digamma ignore "b" entirely (arity 1). FLOAT edges deliberately stay below 1e8:
    // composeDigammaAsymptotic (KernelExprMath.cpp) always evaluates the 7-term asymptotic
    // correction series rather than native diGammaScalar's dtype-branched early "return log(x)"
    // short-circuit at >=1e8 (float) / >=1e16 (double) -- the two are equal to within a
    // negligible O(1/x^2) term, documented as intentional in KernelExpr.h, but that boundary
    // region is deliberately NOT exercised here to avoid asserting a property this suite cannot
    // currently verify against a real build.
    private static final double[] GAMMA_X_A = {
            0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, -20.0, 0.5, -0.5, 1.5, -1.5, 10.5, 20.5,
            0.1, -0.1, 1e-6, -1e-6, 1e6, Double.MIN_NORMAL, -1e-300, 88.0, -88.5, 100.0, -100.5,
            Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NaN
    };

    // polygamma(n, x): n is the order (restricted to integers >= 1 -- order 0 and fractional
    // orders are the array-level op's job in polyGamma.cpp, not polyGammaScalar/composePolygamma,
    // see KernelExpr.h's POLYGAMMA doc comment), x restricted to the positive domain (Hurwitz
    // zeta's native recurrence for negative x has not been independently re-verified, so
    // this suite deliberately only exercises the domain composePolygamma/native unambiguously
    // agree on).
    private static final double[] POLY_N = {1, 2, 1, 3, 2, 4, 1, 3, 2, 1};
    private static final double[] POLY_X = {
            1e-6, 0.1, 0.5, 1.0, 1.5, 2.0, 5.0, 20.5, 1e3, 1e6
    };

    // igamma(a, x) / igammac(a, x): "a" tiny/typical/huge, "x" at 0, well below a, equal to a
    // (series/continued-fraction crossover), well above a, and huge/NaN/Inf.
    private static final double[] IGAMMA_A = {
            1e-3, 0.5, 1.0, 1.0, 2.0, 2.0, 5.0, 5.0, 50.0, 50.0, 500.0, 1e6, 1.0, 1.0, 1.0
    };
    private static final double[] IGAMMA_X = {
            0.0, 0.0, 0.0, 1.0, 0.5, 2.0, 5.0, 50.0, 25.0, 50.5, 500.0, 1e6, 1e-6, Double.POSITIVE_INFINITY, Double.NaN
    };

    // ── Numerical parity + admission ─────────────────────────────────────────────

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void specialMathIsCorrectAndAdmissionMatchesDesign(Case c) {
        double[] av = c.op.arity == 1 ? GAMMA_X_A
                : c.op == SpecialOp.POLYGAMMA ? POLY_N : IGAMMA_A;
        double[] bv = c.op.arity == 1 ? GAMMA_X_A /* unused by build() */
                : c.op == SpecialOp.POLYGAMMA ? POLY_X : IGAMMA_X;
        INDArray a = Nd4j.createFromArray(av).castTo(c.dtype);
        INDArray b = Nd4j.createFromArray(bv).castTo(c.dtype);

        INDArray expected = nativeReference(c, a, b);

        NativeOps nativeOps = Nd4j.getNativeOps();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final int previousMask = nativeOps.dspDiagGetEnabledMask();
        final int previousLevel = nativeOps.dspDiagGetLevel();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(DspDiagnostics.COMPILE | DspDiagnostics.FUSION
                    | DspDiagnostics.JIT | DspDiagnostics.FALLBACK);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            SDVariable x = sd.placeHolder("x", c.dtype, av.length);
            SDVariable y = c.op.arity == 2 ? sd.placeHolder("y", c.dtype, bv.length) : null;
            c.op.build.build(sd, x, y).rename("out");
            sd.setOutputs("out");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("x", a);
            if (y != null) placeholders.put("y", b);
            INDArray actual = sd.output(placeholders, "out").get("out");
            String diagnostics = DspDiagnostics.getJsonReport();
            DspHandle handle = sd.dsp();

            // All assertions that touch `handle` or anything DSP-plan-owned must happen here,
            // while `sd` (and the plan/handle it owns) is still open -- not after this
            // try-with-resources block closes it.
            assertMatchesNative(c, a, b, diagnostics, expected, actual);

            // Decline assertions: unconditional, must hold on every build.
            if (!c.op.composesSomewhere) {
                assertNeverGenerated(c, diagnostics, concat(CPU_SDK_LANE_TAGS, COMPOSING_LANE_TAGS),
                        c.op.specName + " must decline on every lane (no composition is registered)");
            } else {
                // Every lane in COMPOSING_LANE_TAGS that is NOT one of this op's own composing
                // lanes must still decline it (today every composing lane composes all five, so the
                // loop adds nothing, and it stays the guard for an op whose tag list shrinks).
                List<String> declineLanes = new ArrayList<>(Arrays.asList(CPU_SDK_LANE_TAGS));
                for (String tag : COMPOSING_LANE_TAGS) {
                    if (!Arrays.asList(c.op.composingLaneTags).contains(tag)) declineLanes.add(tag);
                }
                assertNeverGenerated(c, diagnostics, declineLanes.toArray(new String[0]),
                        c.op.specName + " must decline on every CPU-SDK lane (ACL/NNAPI/"
                                + "OneDnnGraph were deliberately not given a .compose() call, and "
                                + "OpenVino is a delegation lane whose vendor list rejects all five; MLX "
                                + "composes them, so it is in COMPOSING_LANE_TAGS instead) "
                                + "and on every composing lane not in its own composingLaneTags");

                // Soft positive-admission check: only enforced if one of THIS op's own composing
                // lanes is live (CPU-SDK lanes being live tells us nothing about these ops, which
                // they all decline).
                boolean anyComposingLaneLive = anyGenerated(diagnostics, c.op.composingLaneTags);
                if (anyComposingLaneLive) {
                    assertGeneratedBySomeLane(c, diagnostics, c.op.composingLaneTags);
                    assertTrue(handle.isCompiled(), c + ": a composing lane generated " + c.op.specName
                            + " but the plan never compiled");
                }
                // Vulkan has no "is generated from KernelSpec" diagnostic line to key off of (see
                // class javadoc); a -Ptest-vulkan run must verify admission by other means
                // (VulkanPipelineCache cache HIT/MISS/rebuilt-for-op lines, or handle.segmentCompiledBackend
                // containing "Vulkan" the way the existing Triton/NVRTC parity tests check their own lane).
            }
        } finally {
            DspDiagnostics.setLevel(previousLevel);
            DspDiagnostics.setCategories(previousMask);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ── Poisson PTRS regression ──────────────────────────────────────

    /**
     * Guards RandomGenerationContract.cpp's LGAMMA-based poissonLogBound: lambda large enough to
     * force samplePoisson's PTRS branch (native threshold is lambda >= 10, see random_samplers.h),
     * then checks the empirical mean/variance of a large DSP-fused sample against the standard
     * Poisson tolerance (mean == variance == lambda). A regression in the LGAMMA-based
     * log(k!) read -- for example falling back to a logFactorialSmall/Stirling approximation
     * instead -- would skew the PTRS accept/reject ratio and show up here as a biased mean or
     * inflated variance.
     */
    @Test
    void poissonPtrsSurvivesLgammaRewire() {
        final double lambda = 250.0;
        final long n = 200_000L;
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{n}));
            SDVariable lam = sd.constant(Nd4j.scalar(DataType.DOUBLE, lambda));
            SDVariable sample = new RandomPoisson(sd, shape, lam).outputVariable();
            sample.rename("out");
            sd.setOutputs("out");

            INDArray out = sd.output(new HashMap<>(), "out").get("out");
            double[] v = out.castTo(DataType.DOUBLE).data().asDouble();
            double mean = 0.0;
            for (double x : v) mean += x;
            mean /= v.length;
            double var = 0.0;
            for (double x : v) var += (x - mean) * (x - mean);
            var /= (v.length - 1);

            double meanTolerance = 5.0 * Math.sqrt(lambda / n);
            double varTolerance = 0.08 * lambda;
            assertTrue(Math.abs(mean - lambda) < meanTolerance,
                    "poissonLogBound regression? mean=" + mean + " expected~=" + lambda
                            + " tolerance=" + meanTolerance);
            assertTrue(Math.abs(var - lambda) < varTolerance,
                    "poissonLogBound regression? variance=" + var + " expected~=" + lambda
                            + " tolerance=" + varTolerance);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ── Harness ───────────────────────────────────────────────────────────────────

    private static INDArray nativeReference(Case c, INDArray a, INDArray b) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            SDVariable x = sd.placeHolder("x", c.dtype, a.length());
            SDVariable y = c.op.arity == 2 ? sd.placeHolder("y", c.dtype, b.length()) : null;
            c.op.build.build(sd, x, y).rename("out");
            sd.setOutputs("out");
            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("x", a);
            if (y != null) placeholders.put("y", b);
            return sd.output(placeholders, "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * The lane the diagnostics show generated this op, the Vulkan lane when this JVM runs the Vulkan
     * backend (it logs no generated line), and null when the plan ran native.
     */
    private static LaneUnderTest executingLane(Case c, String diagnosticJson) {
        if (diagnosticJson != null) {
            Matcher m = LANE_GENERATED.matcher(diagnosticJson);
            while (m.find()) {
                if (!m.group(2).equals(c.op.specName)) continue;
                switch (laneTag(m.group(1))) {
                    case "Triton": return LaneUnderTest.TRITON;
                    case "Nvrtc": return LaneUnderTest.NVRTC;
                    case "Ptx": return LaneUnderTest.PTX;
                    case "Cpu": return LaneUnderTest.CPU_MLIR;
                    case "Mlx": return LaneUnderTest.MLX;
                    default: break;
                }
            }
        }
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN ? LaneUnderTest.VULKAN : null;
    }

    /**
     * The compiled result against native's: the bound the central catalog declares for this row on the
     * executing lane's engine when it declares one, bit equality otherwise (NaN equals NaN, signed zeros
     * and infinities by their bits).
     */
    private static void assertMatchesNative(Case c, INDArray a, INDArray b, String diagnosticJson, INDArray expected,
                                            INDArray actual) {
        String context = c + " a=" + a + (c.op.arity == 2 ? " b=" + b : "");
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        LaneUnderTest lane = executingLane(c, diagnosticJson);
        if (lane == null) {
            KernelCatalogComparison.assertBitExact(context, expected, actual);
        } else {
            KernelCatalogComparison.assertLaneMatchesNative(lane, List.of(c.op.specName), context, expected, actual);
        }
    }

    private static boolean anyGenerated(String diagnosticJson, String[] tags) {
        if (diagnosticJson == null) return false;
        Matcher m = LANE_GENERATED.matcher(diagnosticJson);
        while (m.find()) {
            for (String tag : tags) if (laneTag(m.group(1)).equals(tag)) return true;
        }
        return false;
    }

    private static void assertNeverGenerated(Case c, String diagnosticJson, String[] tags, String why) {
        if (diagnosticJson == null) return;
        Matcher m = LANE_GENERATED.matcher(diagnosticJson);
        while (m.find()) {
            if (!m.group(2).equals(c.op.specName)) continue;
            for (String tag : tags) {
                assertFalse(laneTag(m.group(1)).equals(tag),
                        c + ": " + why + ", but found \"" + m.group(0) + "\"");
            }
        }
    }

    private static void assertGeneratedBySomeLane(Case c, String diagnosticJson, String[] tags) {
        Matcher m = LANE_GENERATED.matcher(diagnosticJson == null ? "" : diagnosticJson);
        while (m.find()) {
            if (!m.group(2).equals(c.op.specName)) continue;
            for (String tag : tags) if (laneTag(m.group(1)).equals(tag)) return;
        }
        assertTrue(false, c + ": a composing lane is live in this run but never generated "
                + c.op.specName + " from its KernelSpec row. Diagnostics: " + diagnosticJson);
    }

    private static String[] concat(String[] x, String[] y) {
        String[] out = new String[x.length + y.length];
        System.arraycopy(x, 0, out, 0, x.length);
        System.arraycopy(y, 0, out, x.length, y.length);
        return out;
    }
}
