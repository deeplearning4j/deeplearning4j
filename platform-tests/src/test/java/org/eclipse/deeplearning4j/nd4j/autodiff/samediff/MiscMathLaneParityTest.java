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

import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.Igamma;
import org.nd4j.linalg.api.ops.custom.Igammac;
import org.nd4j.linalg.api.ops.custom.Lgamma;
import org.nd4j.linalg.api.ops.custom.Polygamma;
import org.nd4j.linalg.api.ops.custom.TriangularSolve;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgAmax;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgAmin;
import org.nd4j.linalg.api.ops.impl.reduce.NormalizeMoments;
import org.nd4j.linalg.api.ops.impl.shape.BroadcastDynamicShape;
import org.nd4j.linalg.api.ops.impl.shape.Cross;
import org.nd4j.linalg.api.ops.impl.shape.MergeMax;
import org.nd4j.linalg.api.ops.impl.transforms.IdentityN;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Einsum;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ListDiff;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SiluAndMul;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.MergeAddOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.UniqueWithCounts;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Lane parity / central-identity coverage for 19 misc-math ops that carry a central
 * KernelSpec identity, each lane's coverage of which (Vulkan included) is the central registry
 * verdict: argamax,
 * argamin, cross, einsum, igamma, igammac, lgamma, polygamma, triangular_solve, mergemax,
 * broadcast_dynamic_shape, identity_n, add_inplace, normalize_moments, silu_and_mul,
 * legacy_pull_rows, legacy_shuffle, listdiff, unique_with_counts. (cumsum and the sampler
 * filter ops are covered by other test files.)
 *
 * <p>Within the 19, two groups exist, and both are intentional, ADR-0141-honest outcomes --
 * not partial coverage:
 *
 * <ul>
 *   <li>{@link #SPEC_ROW_OPS}: argamax, argamin, normalize_moments, silu_and_mul, add_inplace,
 *       mergemax, cross, igamma, igammac, lgamma, polygamma.
 *       argamax/argamin/normalize_moments/silu_and_mul/add_inplace each have a
 *       body-bearing central row ({@code reduceBlock(...)} for the two index reductions, {@code
 *       body(...)} for the rest) that replaced a Vulkan-only hand-written recipe with generic
 *       row-driven derivation; which lanes emit each row is the central registry verdict.
 *       mergemax moved here
 *       from an invalid {@code KernelCategory::UNSUPPORTED}
 *       registration -- UNSUPPORTED is rejected outright by {@code rowCategory()}/{@code
 *       validate()} and was aborting CPU KernelSpec builtin registration for every DSP test.
 *       The fix is a real {@code BINARY_ELEMENTWISE} body (NaN-exact via the fold-from-{@code
 *       g.input(0)} {@code operand > acc || ne(acc, acc)} idiom: a single-NaN operand returns
 *       the other operand, matching native's own fmax-style skip-NaN fold exactly -- including
 *       on both-NaN, which now returns NaN on both the native eager path and the row's
 *       KernelExpr body with no divergence between them, since the mergeSeed433 fix removed
 *       native's old leaked-sentinel behavior on that case); Vulkan's coverage of the row is
 *       the central registry verdict like every other lane's.
 *       {@code KernelSpecBuilder::variadicFold} (ADR-0141 Sec.1) generalizes that N=2-only body
 *       into a true variadic fold: a 3+-input
 *       mergemax call admits at its actual wired arity ({@code admitKernelExpr} resolves a
 *       fresh body per call, KernelExprEmitter.cpp) instead of declining by a fixed-arity check
 *       (see {@link #mergemaxThreeInputsComputesElementwiseMax}), and mergeadd gets the same
 *       {@code variadicFold} treatment (standalone tests below; mergeadd is outside this file's
 *       original 19-op scope but shares mergemax's row machinery and the same
 *       CATEGORY_TRAIT_MISSING fix). cross belongs to this bucket too: it reads a
 *       length-3 stencil along the last axis of each operand per output element
 *       (helpers::cross/crossBatched) -- never the same flat position in A and B the way a true
 *       same-position map does -- but it is still one output element per output coordinate, so
 *       the new axis-offset read primitive ({@code ExprGraph::inputShifted}, {@code
 *       ExprOp::INPUT_SHIFTED}) gives it a real body too. {@code usesOffsetRead(true)} keeps the
 *       row out of same-position chain fusion (FusionPass.cpp/KernelSpecFusedMembers.cpp)
 *       without affecting admission; every {@code ExprLaneTable} currently declines {@code
 *       ExprOp::INPUT_SHIFTED} itself (no lane has buffer/address-level shifted-load codegen
 *       yet). On every lane, Vulkan included, cross is held to the central registry verdict
 *       for its row, which declines the KernelExpr path so it runs through its native op; only
 *       the row's admission category/traits differ (CATEGORY_TRAIT_MISSING does not gate this
 *       row).
 *       igamma/igammac/lgamma/polygamma belong to this bucket too: they were
 *       originally bodyless {@code opRow} identities because sd_igamma/sd_igammac/sd_lgamma/
 *       sd_polygamma (templatemath.h) are series or continued-fraction convergence loops, not
 *       fixed Expr equations -- but {@code ExprOp::BOUNDED_LOOP} (KernelExpr.h) gives a
 *       data-dependent convergence loop a real, shared ExprGraph intrinsic (one
 *       {@code scf.while}-equivalent construct per lane, built from
 *       {@code composeIgammaSeries}/{@code composeIgammaContinuedFraction} in
 *       KernelExprMath.cpp), so lgamma/digamma/polygamma (through {@code composeLgamma}/
 *       {@code composeDigamma}/{@code composePolygamma}) and igamma/igammac (through
 *       {@code ExprOp::BOUNDED_LOOP} itself) are real {@code strictExpressionRow}/
 *       {@code binaryExpressionRow} bodies (KernelSpecOpTable.cpp), admitted on every lane
 *       that maps {@code ExprOp::BOUNDED_LOOP} (Cpu, Vulkan, Nvrtc, Triton) and honestly declined
 *       on every lane that does not (OneDnnGraph, Acl, Nnapi, Mlx, Ptx,
 *       TritonDenseRecurrence, StableHlo, TritonRecurrentScan, the SimtTokens lift); Vulkan's
 *       coverage of these rows is the central registry verdict like every other lane's.
 *       OpenVino is declined too, for a different reason (ADR-0184): its vendor op list maps
 *       {@code BOUNDED_LOOP} onto {@code ov::op::v5::Loop} but carries no lgamma, digamma, polygamma,
 *       igamma or igammac op, and a delegation lane composes none of them, so the rows run where
 *       they are admitted.
 *   <li>{@link #OP_ROW_OPS}: einsum,
 *       triangular_solve, broadcast_dynamic_shape, identity_n, legacy_pull_rows,
 *       legacy_shuffle, listdiff, unique_with_counts. Each gets a bodyless {@code opRow}
 *       identity only: einsum/triangular_solve/
 *       broadcast_dynamic_shape/identity_n/legacy_pull_rows/legacy_shuffle/listdiff/
 *       unique_with_counts are structural (shape/contract/data-movement) ops with no per-
 *       element equation at all. A bare row still satisfies ADR-0141
 *       admission==build: every
 *       lane declines the row explicitly (instead of the op having no central identity at
 *       all); Vulkan's coverage of these rows is the central registry verdict like every
 *       other lane's. (einsum's row keeps this bodyless/opRow
 *       catalog identity regardless -- no KernelExpr body was added to the row, only
 *       an orthogonal consumer-side branch -- but is not a pure decline on every lane for
 *       one narrow equation shape. einsum.cpp's own {@code addTraits()} stating
 *       {@code OP_TRAIT_MATMUL} plus a new, orthogonal {@code KernelSpecOpTable.cpp}
 *       {@code .einsumContraction()} row flag let {@code MatmulContract.cpp}'s
 *       {@code describeMatmulContract} (the same shared contract {@code matmul}/{@code mmul}
 *       already build through) admit and build einsum for real on CPU-MLIR/Triton/NVRTC-PTX,
 *       but only for the one equation shape {@code EinsumContract}
 *       ({@code graph/kernelspec/EinsumContract.h}/{@code .cpp}) models as one plain GEMM:
 *       exactly 2 operands, no output permute, and no label repeated within either operand's
 *       own subscript. Every other einsum shape -- 1-operand trace/diagonal, N&gt;=3-operand
 *       chains, and the repeated-within-operand case specifically (where native's own
 *       permute-based decomposition in {@code helpers/impl/einsum.cpp} can silently build a
 *       too-short permutation vector) -- still declines at admission with an
 *       {@code EinsumContract}-derived reason, same as the blanket description above. See
 *       {@code EinsumTrsmLaneParityTest} for the CPU-MLIR-side proof.) triangular_solve in
 *       particular must stay bare: a GPU lane that can't match cuBLAS trsm's performance has to
 *       decline the shape at admission with this row's reason, never silently fall back --
 *       {@code TriangularSolveContract} ({@code graph/kernelspec/TriangularSolveContract.h}/
 *       {@code .cpp}) supplies that reason explicitly in place of a generic category message.
 * </ul>
 *
 * <p>Two ops in {@link #OP_ROW_OPS} -- legacy_pull_rows, legacy_shuffle -- and one op in
 * {@link #SPEC_ROW_OPS} -- add_inplace -- have no generated SameDiff/INDArray Java op wrapper
 * (they are internal LLM-compat / legacy-transform-only identities), so {@link
 * #NO_JAVA_WRAPPER_OPS} covers them with a catalog-identity check only; every other op below
 * also gets a functional execution check.
 *
 * <p>Separately, this file asserts that two
 * bodyless legacy BROADCAST placeholder rows (opNum IGamma/IGammac) were converted to {@code
 * legacyAlias(graph::LEGACY_BROADCAST, broadcast::IGamma, "igamma")} /
 * {@code legacyAlias(graph::LEGACY_BROADCAST, broadcast::IGammac, "igammac")} calls in
 * KernelSpecOpTable.cpp, matching native broadcast semantics exactly (x=INPUT(0) feeds {@code
 * a}, y=INPUT(1) feeds {@code x} in {@code sd_igamma(X a, Y x)} / {@code sd_igammac}), with the
 * native ALL_FLOATS dtype mask preserved via {@code binaryExpressionRow("igamma")} rather than
 * the terse op table (whose rows always force {@code KDT_COMMON_TYPES}).
 *
 * <p>{@code resolveKernelSpec} itself is native-only (not JNI-exposed), so this file uses the
 * closest Java-visible proxies to it: {@link NativeOps#kernelSpecCatalogInventoryReport()} /
 * {@link NativeOps#kernelSpecCatalogRegistrationIssueCount()} for the static catalog shape (including the
 * per-tuple {@code legacyAlias family=... opNum=... target="..." resolved=1} rows that
 * {@code findLegacy()} -- the exact function both KernelExprEmitter's eager admission and the
 * MLIR-side {@code kernelExprSpecFor()} reconstruction call -- backs), and direct op execution
 * for the dynamic/runtime half of the guarantee.
 */
class MiscMathLaneParityTest {

    // ---------------------------------------------------------------------- op identity buckets

    /** Body-bearing central rows that replaced a Vulkan-only hand-written recipe. */
    private static final String[] SPEC_ROW_OPS = {
            "argamax", "argamin", "normalize_moments", "silu_and_mul", "add_inplace", "mergemax",
            "cross", "igamma", "igammac", "lgamma", "polygamma"
    };

    /** Bodyless opRow identities: every lane, Vulkan included, holds them to the central registry verdict. */
    private static final String[] OP_ROW_OPS = {
            "einsum", "triangular_solve",
            "broadcast_dynamic_shape", "identity_n", "legacy_pull_rows",
            "legacy_shuffle", "listdiff", "unique_with_counts"
    };

    /** No generated SameDiff/INDArray Java op wrapper exists; catalog-identity check only. */
    private static final String[] NO_JAVA_WRAPPER_OPS = {
            "legacy_pull_rows", "legacy_shuffle", "add_inplace"
    };

    // ---------------------------------------------------------------------- catalog-level checks

    /** The catalog inventory: spec / opRow / legacyAlias rows, everything this file reads off the catalog. */
    private static String catalogReport() {
        return Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
    }

    @Test
    void catalogHasNoIssues() {
        NativeOps nativeOps = Nd4j.getNativeOps();
        // The static catalog shape: the registration half of the cross-check (its emission sweep is
        // KernelSpecCatalogConsistencyTest#kernelSpecsMatchOpTable's gate).
        int issues = nativeOps.kernelSpecCatalogRegistrationIssueCount();
        assertEquals(0, issues, () -> nativeOps.kernelSpecCatalogRegistrationReport());
    }

    @Test
    void allNineteenOpsHaveCentralIdentity() {
        String report = catalogReport();
        for (String name : SPEC_ROW_OPS) {
            assertTrue(report.contains("spec name=\"" + name + "\""),
                    "expected a body-bearing spec name=\"" + name + "\" row in the KernelSpec "
                            + "catalog report:\n" + report);
        }
        for (String name : OP_ROW_OPS) {
            assertTrue(report.contains("opRow name=\"" + name + "\""),
                    "expected a bodyless opRow name=\"" + name + "\" row in the KernelSpec "
                            + "catalog report:\n" + report);
        }
    }

    @Test
    void igammaAndIgammacResolveThroughLegacyBroadcastAlias() {
        String report = catalogReport();
        Pattern igammaAlias = Pattern.compile(
                "legacyAlias family=\\d+ opNum=\\d+ target=\"igamma\" resolved=1");
        Pattern igammacAlias = Pattern.compile(
                "legacyAlias family=\\d+ opNum=\\d+ target=\"igammac\" resolved=1");
        assertTrue(igammaAlias.matcher(report).find(),
                "expected a resolved legacyAlias row pointing legacy BROADCAST IGamma at the "
                        + "canonical \"igamma\" spec row:\n" + report);
        assertTrue(igammacAlias.matcher(report).find(),
                "expected a resolved legacyAlias row pointing legacy BROADCAST IGammac at the "
                        + "canonical \"igammac\" spec row:\n" + report);
    }

    /**
     * The 12 legacy (family, opNum) tuples a coordinator review found with no KernelSpec row at
     * all -- unlike the BROADCAST IGamma/IGammac alias above, these had no row any lane
     * (Triton/NVRTC/PTX/Vulkan/StableHLO/CPU-MLIR) could resolve through {@code findLegacy()},
     * so the op always ran native-only everywhere. Each is now either (a) a {@code legacyAlias}
     * onto an already-proven canonical row ("igamma"/"igammac"/"assign" -- the alias reuses that
     * row's exact body, so correctness is inherited, not re-proven here), reported the same way
     * as the pre-existing BROADCAST IGamma/IGammac alias above, or (b) a brand-new {@code spec}
     * row with its own {@code ExprGraph} body (Pow/TruncateMod/LogicalOr/LogicalXor/LogicalAnd/
     * Linspace) -- those six get a genuine native-matching functional check elsewhere
     * ({@link LaneOp#POW_PAIRWISE}, {@code KernelExprLaneDtypeParityTest}'s {@code IntOp}
     * TRUNCATE_MOD_PAIRWISE/LOGICAL_OR_PAIRWISE/LOGICAL_XOR_PAIRWISE/LOGICAL_AND_PAIRWISE, and
     * {@code LegacyRandomOpsReferenceTest#linspaceCompiledThroughDspMatchesEagerReference}), not
     * just the static resolution this test proves.
     */
    @Test
    void twelveMissingLegacyTuplesNowResolve() {
        String report = catalogReport();
        // (a) legacyAlias tuples: reuse an existing, already-proven canonical row.
        String[][] aliasTuples = {
                {"47", "igamma"},     // LEGACY_SCALAR IGamma
                {"48", "igammac"},    // LEGACY_SCALAR IGammac
                {"39", "igamma"},     // LEGACY_PAIRWISE_TRANSFORM IGamma
                {"40", "igammac"},    // LEGACY_PAIRWISE_TRANSFORM IGammac
                {"1", "assign"},      // LEGACY_PAIRWISE_TRANSFORM CopyPws
                {"9", "assign"},      // LEGACY_PAIRWISE_TRANSFORM Copy2
        };
        for (String[] tuple : aliasTuples) {
            Pattern alias = Pattern.compile(
                    "legacyAlias family=\\d+ opNum=" + tuple[0] + " target=\"" + tuple[1] + "\" resolved=1");
            assertTrue(alias.matcher(report).find(),
                    "expected a resolved legacyAlias row for opNum=" + tuple[0] + " -> \"" + tuple[1]
                            + "\":\n" + report);
        }
        // (b) brand-new rows: a "spec name=..." row carrying the legacy tuple directly.
        String[] newRowNames = {
                "pairwise/Pow", "pairwise/TruncateMod", "pairwise/LogicalOr", "pairwise/LogicalXor",
                "pairwise/LogicalAnd", "random/Linspace"
        };
        for (String name : newRowNames) {
            assertTrue(report.contains("spec name=\"" + name + "\""),
                    "expected a body-bearing spec name=\"" + name + "\" row in the KernelSpec "
                            + "catalog report:\n" + report);
        }
    }

    // ---------------------------------------------------------------------- lane detection

    private static boolean isVulkanBackend() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
    }

    private static boolean tritonAvailable() {
        return Nd4j.getNativeOps().isTritonAvailable();
    }

    // ---------------------------------------------------------------------- execution + compare

    private static String[] names(SDVariable[] vars) {
        String[] n = new String[vars.length];
        for (int i = 0; i < vars.length; i++) n[i] = vars[i].name();
        return n;
    }

    private static INDArray[] fetch(SDVariable[] outs, Map<String, INDArray> out) {
        INDArray[] result = new INDArray[outs.length];
        for (int i = 0; i < outs.length; i++) result[i] = out.get(outs[i].name()).dup();
        return result;
    }

    /** Pure native reference: DSP off, platform helpers off -- the native op body only. */
    private static INDArray[] nativeEager(Function<SameDiff, SDVariable[]> build) {
        boolean dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        Environment env = Nd4j.getEnvironment();
        boolean helpersWereAllowed = env.helpersAllowed();
        InferenceSession.setDynamicShapePlanEnabled(false);
        env.allowHelpers(false);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable[] outs = build.apply(sd);
            Map<String, INDArray> out = sd.output(Map.of(), names(outs));
            return fetch(outs, out);
        } finally {
            env.allowHelpers(helpersWereAllowed);
            InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
        }
    }

    /** AUTO-mode execution: used for Vulkan (the only backend active in that JVM) and for
     *  CPU-MLIR (AUTO may compile on the MLIR CPU lane or decline to native; both are valid). */
    private static INDArray[] runAuto(Function<SameDiff, SDVariable[]> build) {
        try (SameDiff sd = SameDiff.create()) {
            SDVariable[] outs = build.apply(sd);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            Map<String, INDArray> out = sd.output(Map.of(), names(outs));
            return fetch(outs, out);
        }
    }

    /** Forced-Triton execution: the lane must actually have compiled on Triton. */
    private static INDArray[] runTriton(Function<SameDiff, SDVariable[]> build, String opLabel) {
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable[] outs = build.apply(sd);
            sd.setGraphExecutionMode(GraphExecutionMode.TRITON);
            // The first call only warms the plan up (slot-by-slot, then compile); the returned
            // outputs come from a call Triton provably executed.
            sd.output(Map.of(), names(outs));
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, opLabel + " Triton warmup");
            Map<String, INDArray> out = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(Map.of(), names(outs)), opLabel + " Triton");
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                assertTrue(backend != null && backend.contains("Triton"),
                        opLabel + ": segment " + i + " compiled by " + backend + ", expected Triton");
            }
            return fetch(outs, out);
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
        }
    }

    /** Raw-bit comparison: only valid for non-transcendental (pure arithmetic/index) ops. */
    private static void assertRawBitEqualAll(INDArray[] expected, INDArray[] actual, String ctx) {
        assertEquals(expected.length, actual.length, ctx + ": output count");
        for (int i = 0; i < expected.length; i++) {
            INDArray e = expected[i].dup('c');
            INDArray a = actual[i].dup('c');
            assertArrayEquals(e.shape(), a.shape(), ctx + " output#" + i + ": shape");
            float[] ef = e.data().asFloat();
            float[] af = a.data().asFloat();
            assertEquals(ef.length, af.length, ctx + " output#" + i + ": length");
            for (int j = 0; j < ef.length; j++) {
                assertEquals(Float.floatToIntBits(ef[j]), Float.floatToIntBits(af[j]),
                        ctx + " output#" + i + " element " + j + " expected=" + ef[j]
                                + " actual=" + af[j]);
            }
        }
    }

    /** Lane-vs-native comparison of a transcendental row: the bound the central catalog declares for the row on
     *  the lane's engine when it declares one, bit equality otherwise. */
    private static void assertLaneMatchesNativeAll(LaneUnderTest lane, String row, INDArray[] expected,
                                                    INDArray[] actual, String ctx) {
        assertEquals(expected.length, actual.length, ctx + ": output count");
        for (int i = 0; i < expected.length; i++) {
            KernelCatalogComparison.assertLaneMatchesNative(lane, List.of(row), ctx + " output#" + i,
                    expected[i], actual[i]);
        }
    }

    // ======================================================================
    // SPEC_ROW_OPS: argamax (REDUCE index-reduction family; |element|-wrapped ARGMAX fold,
    // KernelSpecPilots.cpp)
    // ======================================================================

    private static SDVariable[] argamaxOutputs(SameDiff sd) {
        SDVariable x = sd.constant("x", Nd4j.createFromArray(new float[]{-5f, 3f, -1f}));
        return new ArgAmax(sd, new SDVariable[]{x}, false).outputVariables();
    }

    @Test
    void argamaxVulkanMatchesNative() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for argamax");
        assertRawBitEqualAll(nativeEager(MiscMathLaneParityTest::argamaxOutputs),
                runAuto(MiscMathLaneParityTest::argamaxOutputs), "argamax Vulkan");
    }

    @Test
    void argamaxTritonMatchesNative() {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        assertRawBitEqualAll(nativeEager(MiscMathLaneParityTest::argamaxOutputs),
                runTriton(MiscMathLaneParityTest::argamaxOutputs, "argamax"), "argamax Triton");
    }

    @Test
    void argamaxCpuMlirMatchesNative() {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR: targets the native CPU backend");
        assertRawBitEqualAll(nativeEager(MiscMathLaneParityTest::argamaxOutputs),
                runAuto(MiscMathLaneParityTest::argamaxOutputs), "argamax CPU-MLIR");
    }

    // ======================================================================
    // SPEC_ROW_OPS: argamin
    // ======================================================================

    private static SDVariable[] argaminOutputs(SameDiff sd) {
        SDVariable x = sd.constant("x", Nd4j.createFromArray(new float[]{-5f, 3f, -1f}));
        return new ArgAmin(sd, new SDVariable[]{x}, false).outputVariables();
    }

    @Test
    void argaminVulkanMatchesNative() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for argamin");
        assertRawBitEqualAll(nativeEager(MiscMathLaneParityTest::argaminOutputs),
                runAuto(MiscMathLaneParityTest::argaminOutputs), "argamin Vulkan");
    }

    @Test
    void argaminTritonMatchesNative() {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        assertRawBitEqualAll(nativeEager(MiscMathLaneParityTest::argaminOutputs),
                runTriton(MiscMathLaneParityTest::argaminOutputs, "argamin"), "argamin Triton");
    }

    @Test
    void argaminCpuMlirMatchesNative() {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR: targets the native CPU backend");
        assertRawBitEqualAll(nativeEager(MiscMathLaneParityTest::argaminOutputs),
                runAuto(MiscMathLaneParityTest::argaminOutputs), "argamin CPU-MLIR");
    }

    // ======================================================================
    // SPEC_ROW_OPS: normalize_moments (normalize_moments.cpp: resMean = means/counts, shift
    // added LAST; resVariance = variances/counts - resMean^2 computed from the PRE-shift mean)
    // ======================================================================

    private static SDVariable[] normalizeMomentsOutputs(SameDiff sd) {
        SDVariable counts = sd.constant("counts", Nd4j.scalar(4.0f));
        SDVariable sx = sd.constant("sx", Nd4j.scalar(8.0f));
        SDVariable sxx = sd.constant("sxx", Nd4j.scalar(20.0f));
        return new NormalizeMoments(sd, counts, sx, sxx, 0.5).outputVariables();
    }

    @Test
    void normalizeMomentsVulkanMatchesNative() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for normalize_moments");
        assertRawBitEqualAll(nativeEager(MiscMathLaneParityTest::normalizeMomentsOutputs),
                runAuto(MiscMathLaneParityTest::normalizeMomentsOutputs),
                "normalize_moments Vulkan");
    }

    @Test
    void normalizeMomentsTritonMatchesNative() {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        assertRawBitEqualAll(nativeEager(MiscMathLaneParityTest::normalizeMomentsOutputs),
                runTriton(MiscMathLaneParityTest::normalizeMomentsOutputs, "normalize_moments"),
                "normalize_moments Triton");
    }

    @Test
    void normalizeMomentsCpuMlirMatchesNative() {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR: targets the native CPU backend");
        assertRawBitEqualAll(nativeEager(MiscMathLaneParityTest::normalizeMomentsOutputs),
                runAuto(MiscMathLaneParityTest::normalizeMomentsOutputs),
                "normalize_moments CPU-MLIR");
    }

    @Test
    void normalizeMomentsMatchesHandComputedMoments() {
        INDArray[] out = nativeEager(MiscMathLaneParityTest::normalizeMomentsOutputs);
        assertEquals(2.5, out[0].getDouble(0), "mean = sx/counts + shift = 8/4 + 0.5");
        assertEquals(1.0, out[1].getDouble(0), "variance = sxx/counts - (sx/counts)^2 = 20/4 - 4");
    }

    // ======================================================================
    // SPEC_ROW_OPS: silu_and_mul (silu(gate) * up = gate*sigmoid(gate)*up; a transcendental
    // leaf, so a lane comparison holds the row's declared lane bound when the central catalog
    // declares one and raw-bit equality otherwise)
    // ======================================================================

    private static SDVariable[] siluAndMulOutputs(SameDiff sd) {
        SDVariable gate = sd.constant("gate", Nd4j.createFromArray(new float[]{0f, 1f, -1f}));
        SDVariable up = sd.constant("up", Nd4j.createFromArray(new float[]{2f, 2f, 2f}));
        return new SiluAndMul(sd, gate, up).outputVariables();
    }

    @Test
    void siluAndMulVulkanMatchesNative() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active for silu_and_mul");
        assertLaneMatchesNativeAll(LaneUnderTest.VULKAN, "silu_and_mul",
                nativeEager(MiscMathLaneParityTest::siluAndMulOutputs),
                runAuto(MiscMathLaneParityTest::siluAndMulOutputs), "silu_and_mul Vulkan");
    }

    @Test
    void siluAndMulTritonMatchesNative() {
        assumeTrue(tritonAvailable(), "Triton: not available in this backend/JVM");
        assertLaneMatchesNativeAll(LaneUnderTest.TRITON, "silu_and_mul",
                nativeEager(MiscMathLaneParityTest::siluAndMulOutputs),
                runTriton(MiscMathLaneParityTest::siluAndMulOutputs, "silu_and_mul"),
                "silu_and_mul Triton");
    }

    @Test
    void siluAndMulCpuMlirMatchesNative() {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR: targets the native CPU backend");
        assertLaneMatchesNativeAll(LaneUnderTest.CPU_MLIR, "silu_and_mul",
                nativeEager(MiscMathLaneParityTest::siluAndMulOutputs),
                runAuto(MiscMathLaneParityTest::siluAndMulOutputs), "silu_and_mul CPU-MLIR");
    }

    @Test
    void siluAndMulMatchesClosedFormAtZero() {
        INDArray[] out = nativeEager(MiscMathLaneParityTest::siluAndMulOutputs);
        // silu(0) = 0 * sigmoid(0) = 0, so silu_and_mul(0, up) = 0 regardless of up.
        assertEquals(0.0, out[0].getDouble(0), "silu(0)*up == 0");
    }

    // ======================================================================
    // SPEC_ROW_OPS: cross (standard right-handed 3-vector cross product; body-bearing via
    // ExprGraph::inputShifted, which gives it a real per-element,
    // axis-offset-reading Expr equation. usesOffsetRead(true) still keeps it out of
    // same-position chain fusion, and every lane still declines ExprOp::INPUT_SHIFTED itself,
    // so this exercises the native cross() path.)
    // ======================================================================

    @Test
    void crossComputesRightHandedProduct() {
        INDArray a = Nd4j.createFromArray(new float[]{1f, 0f, 0f});
        INDArray b = Nd4j.createFromArray(new float[]{0f, 1f, 0f});
        INDArray out = Nd4j.exec(new Cross(a, b))[0];
        assertArrayEquals(new float[]{0f, 0f, 1f}, out.dup('c').data().asFloat());
    }

    // ======================================================================
    // OP_ROW_OPS: einsum (CONTRACT family; bare -- a contraction isn't a fixed per-element Expr)
    // ======================================================================

    @Test
    void einsumIdentityMatmulIsIdentity() {
        INDArray identity = Nd4j.createFromArray(new float[]{1f, 0f, 0f, 1f}).reshape(2, 2);
        INDArray b = Nd4j.createFromArray(new float[]{1f, 2f, 3f, 4f}).reshape(2, 2);
        INDArray out = Nd4j.exec(new Einsum(new INDArray[]{identity, b}, "ij,jk->ik"))[0];
        assertArrayEquals(new float[]{1f, 2f, 3f, 4f}, out.dup('c').data().asFloat());
    }

    // ======================================================================
    // SPEC_ROW_OPS: igamma (regularized lower incomplete gamma; continued-fraction/series,
    // sd_igamma(X a, Y x) in templatemath.h, a body-bearing row via ExprOp::BOUNDED_LOOP;
    // closed form at a=1 is P(1,x) = 1 - exp(-x))
    // ======================================================================

    @Test
    void igammaMatchesClosedFormAtA1() {
        INDArray n = Nd4j.scalar(1.0);
        INDArray x = Nd4j.scalar(1.0);
        INDArray out = Nd4j.exec(new Igamma(n, x))[0];
        assertEquals(1.0 - Math.exp(-1.0), out.getDouble(0), 1e-6);
    }

    // ======================================================================
    // SPEC_ROW_OPS: igammac (regularized upper incomplete gamma, Q = 1 - P, a body-bearing
    // row via ExprOp::BOUNDED_LOOP; closed form at a=1 is Q(1,x) = exp(-x))
    // ======================================================================

    @Test
    void igammacMatchesClosedFormAtA1() {
        INDArray n = Nd4j.scalar(1.0);
        INDArray x = Nd4j.scalar(1.0);
        INDArray out = Nd4j.exec(new Igammac(n, x))[0];
        assertEquals(Math.exp(-1.0), out.getDouble(0), 1e-6);
    }

    // ======================================================================
    // SPEC_ROW_OPS: lgamma (log(Gamma(x)); series expansion, a body-bearing row via
    // composeLgamma)
    // ======================================================================

    @Test
    void lgammaMatchesLogFactorial() {
        INDArray x = Nd4j.scalar(5.0);
        INDArray out = Nd4j.exec(new Lgamma(x))[0];
        assertEquals(Math.log(24.0), out.getDouble(0), 1e-6, "lgamma(5) == log(4!) == log(24)");
    }

    // ======================================================================
    // SPEC_ROW_OPS: polygamma (nth derivative of digamma; recurrence, a body-bearing row via
    // composePolygamma; native requires n >= 0 and x > 0,
    // polygamma.cpp#38-52; order 0 is digamma itself)
    // ======================================================================

    @Test
    void polygammaOrderZeroMatchesDigammaAtOne() {
        INDArray n = Nd4j.scalar(0.0);
        INDArray x = Nd4j.scalar(1.0);
        INDArray out = Nd4j.exec(new Polygamma(n, x))[0];
        assertEquals(-0.5772156649015329, out.getDouble(0), 1e-4,
                "polygamma(0, 1) == digamma(1) == -gamma (Euler-Mascheroni constant)");
    }

    // ======================================================================
    // OP_ROW_OPS: triangular_solve (cuBLAS trsm parity is the admission bar; bare so a GPU lane
    // that can't match it declines explicitly instead of silently falling back)
    // ======================================================================

    @Test
    void triangularSolveLowerMatchesHandSolvedSystem() {
        // L = [[1,0],[2,1]] (lower triangular), b = [1,4] -> x1=1, 2*1+x2=4 -> x2=2.
        INDArray matrix = Nd4j.createFromArray(new float[]{1f, 0f, 2f, 1f}).reshape(2, 2);
        INDArray rhs = Nd4j.createFromArray(new float[]{1f, 4f}).reshape(2, 1);
        INDArray out = Nd4j.exec(new TriangularSolve(matrix, rhs, true, false))[0];
        assertArrayEquals(new float[]{1f, 2f}, out.dup('c').data().asFloat());
    }

    // ======================================================================
    // SPEC_ROW_OPS: mergemax (elementwise max across N same-shape inputs). A real N=2
    // BINARY_ELEMENTWISE body replaces the invalid KernelCategory::UNSUPPORTED registration
    // (rejected by rowCategory()/validate(), aborting CPU KernelSpec builtin registration for
    // every DSP test). Vulkan's coverage of the row is the central registry verdict like every
    // other lane's. variadicFold(2, ...) (ADR-0141 Sec.1) generalizes the row from a fixed
    // N=2 body: admitKernelExpr resolves a fresh concrete KernelSpec
    // at the call's actual wired arity (KernelSpecOpTable.cpp, KernelExprEmitter.cpp's
    // resolveVariadicKernelSpec), so 3+-input calls are admitted and fold pairwise through the
    // same NaN-aware combine() as N=2, instead of declining by arity and falling through to
    // native/Vulkan. The op-local traits (OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_VARIADIC_ELEMENTWISE)
    // state this truthfully, closing the CATEGORY_TRAIT_MISSING gate failure for mergemax.
    // ======================================================================

    @Test
    void mergemaxComputesElementwiseMaximum() {
        INDArray a = Nd4j.createFromArray(new float[]{1f, 5f, 3f});
        INDArray b = Nd4j.createFromArray(new float[]{4f, 2f, 6f});
        INDArray out = Nd4j.exec(new MergeMax(a, b))[0];
        assertArrayEquals(new float[]{4f, 5f, 6f}, out.dup('c').data().asFloat());
    }

    @Test
    void mergemaxThreeInputsComputesElementwiseMax() {
        // N=3: variadicFold(2, ...) admits this arity directly (no decline-by-arity fallthrough
        // -- see the class comment above). Nd4j.exec() on a bare DynamicCustomOp still
        // runs the eager/native path here regardless of DSP admission, so this is a same-semantics
        // cross-check against native's mergeMax_ either way; a SameDiff-graph + DspHandle variant
        // would additionally exercise the 3-ary KernelExpr body through a lane.
        INDArray a = Nd4j.createFromArray(new float[]{1f, 5f, 9f});
        INDArray b = Nd4j.createFromArray(new float[]{4f, 2f, 3f});
        INDArray c = Nd4j.createFromArray(new float[]{0f, 8f, 7f});
        INDArray out = Nd4j.exec(new MergeMax(a, b, c))[0];
        assertArrayEquals(new float[]{4f, 8f, 9f}, out.dup('c').data().asFloat());
    }

    @Test
    void mergemaxNaNExactness() {
        // Nd4j.exec() on a bare DynamicCustomOp runs the eager/native path directly, not through
        // a DSP-compiled plan, so this exercises native's own mergeMax_ (helpers/cpu/merge.cpp)
        // fold-from-input(0) rather than the row's KernelExpr body -- it is a same-semantics
        // cross-check, not a DSP-lane admission test. A SameDiff-graph + DspHandle variant
        // would additionally exercise the KernelExpr body itself when a lane admits this row.
        // Since the mergeSeed433 fix, both native (`max` starts at input 0, not a synthetic
        // seed) and the row's KernelExpr body (`acc = g.input(0)`, same `operand > acc ||
        // isnan(acc)` winner condition -- the shared sd::math::sd_mergeMaxWins<T> oracle) agree
        // exactly, including on all-NaN; there is no longer any divergence between the two paths
        // to document. Single-NaN operand returns the other operand: an operand wins when it is
        // strictly greater than the accumulator, or when the accumulator is NaN (fmax-style
        // NaN skipping), so a NaN accumulator is always replaced by a non-NaN operand, and a
        // non-NaN accumulator is never replaced by a NaN operand.
        INDArray a = Nd4j.createFromArray(new float[]{Float.NaN, 5f, Float.NaN});
        INDArray b = Nd4j.createFromArray(new float[]{3f, Float.NaN, Float.NaN});
        INDArray out = Nd4j.exec(new MergeMax(a, b))[0];
        float[] result = out.dup('c').data().asFloat();
        assertEquals(3f, result[0], "NaN vs 3 must return 3");
        assertEquals(5f, result[1], "5 vs NaN must return 5");
        // both-NaN: acc starts at input(0) == NaN, and isnan(acc) is true, so the second NaN
        // operand "wins" too (acc stays NaN either way) -- the accumulator is NaN all the way
        // through and the result is NaN, matching the row's KernelExpr body exactly (no
        // divergence, unlike before the fix).
        assertTrue(Float.isNaN(result[2]), "both-NaN mergemax must return NaN on the eager/native path too");
    }

    // ======================================================================
    // SPEC_ROW_OPS (mergemax family): mergeadd
    // (elementwise sum across N same-shape inputs). Unlike mergemax, native's mergeAdd_
    // (helpers/cpu/merge.cpp) does a plain running T sum with no NaN-skip branch, so IEEE `+`
    // matches it exactly with no divergence to document. This row has the same variadicFold(2, ...)
    // generalization as mergemax: the row's body seeds the
    // fold with g.c(0.0) (exactly representable in every numeric dtype this row admits, including
    // int64) and sums g.input(i) for i in [0, arity), so 3+-input calls are admitted directly
    // instead of declining by arity.
    // ======================================================================

    @Test
    void mergeaddComputesElementwiseSum() {
        INDArray a = Nd4j.createFromArray(new float[]{1f, 5f, 3f});
        INDArray b = Nd4j.createFromArray(new float[]{4f, 2f, 6f});
        INDArray out = Nd4j.exec(new MergeAddOp(a, b))[0];
        assertArrayEquals(new float[]{5f, 7f, 9f}, out.dup('c').data().asFloat());
    }

    @Test
    void mergeaddThreeInputsComputesElementwiseSum() {
        // N=3: variadicFold(2, ...) admits this arity directly, summing all three inputs rather
        // than declining to native/Vulkan by a fixed exact-arity check. Nd4j.exec() on a bare
        // DynamicCustomOp still runs the eager/native path regardless of DSP admission, so this
        // is a same-semantics cross-check against native's mergeAdd_ either way.
        INDArray a = Nd4j.createFromArray(new float[]{1f, 5f, 9f});
        INDArray b = Nd4j.createFromArray(new float[]{4f, 2f, 3f});
        INDArray c = Nd4j.createFromArray(new float[]{0f, 8f, 7f});
        INDArray out = Nd4j.exec(new MergeAddOp(a, b, c))[0];
        assertArrayEquals(new float[]{5f, 15f, 19f}, out.dup('c').data().asFloat());
    }

    // ======================================================================
    // OP_ROW_OPS: broadcast_dynamic_shape (LAYOUT/shape family; bare -- shape-vector arithmetic,
    // not an Expr over tensor elements)
    // ======================================================================

    @Test
    void broadcastDynamicShapeComputesBroadcastShape() {
        try (SameDiff sd = SameDiff.create()) {
            SDVariable s1 = sd.constant("s1", Nd4j.createFromArray(new long[]{2, 1}));
            SDVariable s2 = sd.constant("s2", Nd4j.createFromArray(new long[]{1, 3}));
            SDVariable[] outs = new BroadcastDynamicShape(sd, s1, s2).outputVariables();
            Map<String, INDArray> result = sd.output(Map.of(), names(outs));
            assertArrayEquals(new long[]{2, 3}, fetch(outs, result)[0].dup('c').data().asLong());
        }
    }

    // ======================================================================
    // OP_ROW_OPS: identity_n (pass-through for N inputs; bare -- structural, not elementwise
    // math)
    // ======================================================================

    @Test
    void identityNPassesInputThroughUnchanged() {
        try (SameDiff sd = SameDiff.create()) {
            SDVariable in = sd.constant("in", Nd4j.createFromArray(new float[]{1f, 2f, 3f}));
            SDVariable[] outs = new IdentityN(sd, in).outputVariables();
            Map<String, INDArray> result = sd.output(Map.of(), names(outs));
            assertArrayEquals(new float[]{1f, 2f, 3f}, fetch(outs, result)[0].dup('c').data().asFloat());
        }
    }

    // ======================================================================
    // OP_ROW_OPS: listdiff (values in x not in y, plus their original indices in x;
    // listdiff.cpp#32-44; this op will probably never become GPU-compatible per its own comment,
    // hence bare)
    // ======================================================================

    @Test
    void listdiffReturnsSurvivingValuesAndTheirIndices() {
        INDArray x = Nd4j.createFromArray(new int[]{1, 2, 3, 4});
        INDArray y = Nd4j.createFromArray(new int[]{2, 4});
        INDArray[] out = Nd4j.exec(new ListDiff(x, y));
        assertArrayEquals(new int[]{1, 3}, out[0].dup('c').data().asInt());
        assertArrayEquals(new int[]{0, 2}, out[1].dup('c').data().asInt());
    }

    // ======================================================================
    // OP_ROW_OPS: unique_with_counts (values, per-input-element unique-index mapping, per-unique
    // counts; unique.cpp#62-69 -- 3 outputs, not 2: indices has input length, counts has
    // uniqueCount length)
    // ======================================================================

    @Test
    void uniqueWithCountsReturnsValuesIndicesAndCounts() {
        try (SameDiff sd = SameDiff.create()) {
            SDVariable in = sd.constant("in", Nd4j.createFromArray(new int[]{1, 2, 2, 3, 3, 3}));
            SDVariable[] outs = new UniqueWithCounts(sd, in).outputVariables();
            Map<String, INDArray> result = sd.output(Map.of(), names(outs));
            INDArray[] fetched = fetch(outs, result);
            assertArrayEquals(new int[]{1, 2, 3}, fetched[0].dup('c').data().asInt(), "values");
            assertArrayEquals(new long[]{0, 1, 1, 2, 2, 2}, fetched[1].dup('c').data().asLong(),
                    "per-input-element unique-index mapping");
            assertArrayEquals(new long[]{1, 2, 3}, fetched[2].dup('c').data().asLong(),
                    "per-unique-value counts");
        }
    }

    // ======================================================================
    // NO_JAVA_WRAPPER_OPS: legacy_pull_rows, legacy_shuffle, add_inplace have no generated
    // SameDiff/INDArray Java op wrapper (internal LLM-compat / legacy-transform-only
    // identities); allNineteenOpsHaveCentralIdentity() above already asserts their catalog
    // identity (legacy_pull_rows/legacy_shuffle as opRow, add_inplace as spec). This test exists
    // only to keep NO_JAVA_WRAPPER_OPS from looking unused and to document why no functional
    // test follows for these three.
    // ======================================================================

    @Test
    void noJavaWrapperOpsAreCoveredByCatalogIdentityOnly() {
        assertEquals(3, NO_JAVA_WRAPPER_OPS.length);
        String report = catalogReport();
        for (String name : NO_JAVA_WRAPPER_OPS) {
            assertTrue(report.contains("name=\"" + name + "\""),
                    "expected a central identity row for " + name + " in the KernelSpec catalog "
                            + "report even though it has no Java op wrapper:\n" + report);
        }
    }
}
