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

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Targeted regression coverage for the two
 * {@code CATEGORY_TRAIT_MISSING} KernelSpec catalog gate failures (einsum,
 * triangular_solve) and the "{@code OP_TRAIT_MATMUL} trait + 2 inputs implies the
 * matmul/mmul GEMM operand ABI" consumer bug that drift was masking.
 *
 * <h2>Category/trait decision (ADR-0141 Sec 1 -- "admission == build")</h2>
 * <ul>
 *   <li><b>einsum</b> is a genuine tensor contraction. It keeps
 *       {@code KernelCategory::MATMUL} in its {@code KernelSpecOpTable.cpp} row, and
 *       {@code einsum.cpp}'s own {@code addTraits()} states
 *       {@code OP_TRAIT_MATMUL} alongside
 *       {@code OP_TRAIT_FULLY_WRITING | OP_TRAIT_DATA_DEPENDENT}, so the row's claim is
 *       truthful per {@code KernelSpecConsistency.cpp}'s cross-check, which raises
 *       {@code CATEGORY_TRAIT_MISSING} whenever
 *       {@code (descriptorTraits & categoryBit) == 0}.</li>
 *   <li><b>triangular_solve</b> is NOT a contraction -- it is blocked back-substitution
 *       against a cuBLAS {@code trsm} reference, with no GEMM-style accumulation. Giving
 *       it {@code OP_TRAIT_MATMUL} to silence the same check would have been "picking a
 *       trait to dodge a predicate." Instead its row moved to a new, truthful
 *       {@code KernelCategory::LINEAR_SOLVE}, for which {@code kernelCategoryTrait()}
 *       returns 0 -- the same treatment {@code CONVOLUTION}/{@code ROPE}/{@code IDENTITY}/
 *       {@code SHAPE_MANIPULATION}/{@code FUSED_LLM}/{@code UNSUPPORTED} already get, which
 *       structurally skips the {@code CATEGORY_TRAIT_MISSING} check
 *       ({@code categoryBit != 0} guard) rather than satisfying it with an untruthful
 *       trait. {@code triangular_solve.cpp}'s own {@code addTraits()} is unchanged
 *       ({@code OP_TRAIT_FULLY_WRITING} only).</li>
 * </ul>
 *
 * <h2>Consumer-side contract this category/trait fix enforces</h2>
 * Both {@code NativeDynamicShapePlan_batchgemm.cu}'s {@code detectBatchedGemmGroups} and
 * {@code StableHloGraphLowering.cpp}'s
 * {@code validateStructuralForm()} must not treat "{@code OP_TRAIT_MATMUL} trait + exactly 2
 * inputs" as license to read {@code iArgs}/{@code tArgs} as the matmul/mmul two-operand
 * GEMM argument ABI ({@code iArgs[0..3]} = transA/transB/transZ/SERIAL_FMA,
 * {@code tArgs[0..1]} = alpha/beta); that ABI holds only for the {@code "matmul"} row.
 * {@code tensormmul} ({@code OP_TRAIT_MATMUL}, category {@code MATMUL}, exactly 2 inputs)
 * has a completely different {@code iArgs} layout
 * ({@code [dimensionsX.length, ...dimensionsX, dimensionsY.length, ...dimensionsY]}, see
 * {@code TensorMmul.java}), and einsum shares {@code OP_TRAIT_MATMUL} with exactly 2 inputs
 * too, so trait+arity alone cannot distinguish any of the three ops. Both sites gate on
 * {@code kernelspec::metaMatmulExpansion(slot) == MatmulExpansion::GEMM}, the row-derived,
 * name-independent predicate only the {@code "matmul"} row satisfies
 * ({@code {"matmul", MATMUL, 0, MatmulExpansion::GEMM}} vs
 * {@code {"tensormmul", MATMUL, 0}} / {@code {"einsum", ...}}, both of which default
 * {@code MatmulExpansion} to {@code NONE}).
 *
 * <p>{@link #tensorMmulSlotExcludedFromBatchedGemmGrouping()} below is the regression test
 * for the {@code NativeDynamicShapePlan_batchgemm.cu} fix specifically: it proves a
 * {@code tensormmul} slot sharing a plan with genuine {@code matmul} (via the {@code Mmul}
 * op) slots is never counted as a batched-GEMM grouping candidate.
 *
 * <h2>Per-backend contract decomposition</h2>
 * The deep per-backend contract decomposition (einsum's shared layout/MATMUL/REDUCTION
 * contract for Triton/NVRTC-PTX/CPU-MLIR/Vulkan; triangular_solve's blocked-TRSM contract;
 * Vulkan row-derived-contract wiring + hand-recipe deletion), the native ellipsis
 * broadcast-view resolver, and the general repeated-label diagonal/typed-accumulation fixes
 * in {@code einsum.cpp} live outside this file. The lane-parity assertions below
 * exercise those contract templates directly against the eager/native reference; they are
 * not re-derived in this file.
 * Vulkan's coverage of einsum/triangular_solve is the central registry verdict for their rows,
 * like every other lane's; the Vulkan case below is held to that verdict.
 */
@DisplayName("einsum/triangular_solve KernelSpec category fix + matmul-ABI consumer-predicate fix")
class EinsumTrsmLaneParityTest {

    private boolean previousHelpers;
    private boolean previousDsp;
    private int previousDiagMask;
    private int previousDiagLevel;

    @BeforeEach
    void setUp() {
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        DspDiagnostics.initialize();
        previousDiagMask = Nd4j.getNativeOps().dspDiagGetEnabledMask();
        previousDiagLevel = Nd4j.getNativeOps().dspDiagGetLevel();
    }

    @AfterEach
    void tearDown() {
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        // Let a restore failure propagate: a broken DSP diagnostics restore here must fail
        // this test, not leak stale categories/level into whichever class runs next.
        DspDiagnostics.setCategories(previousDiagMask);
        Nd4j.getNativeOps().dspDiagSetLevel(previousDiagLevel);
    }

    // ======================================================================
    // Catalog-level: the two CATEGORY_TRAIT_MISSING gate failures must be gone, and the
    // category each row carries must be the truthful one for that op.
    // ======================================================================

    @Test
    void catalogRowsReflectCorrectedCategories() {
        NativeOps nativeOps = Nd4j.getNativeOps();
        // The registration report: the catalog inventory (opRow lines) and the registration issues,
        // CATEGORY_TRAIT_MISSING among them.
        String report = nativeOps.kernelSpecCatalogRegistrationReport();

        // einsum keeps category MATMUL -- it is a genuine contraction, and
        // einsum.cpp's own addTraits() states OP_TRAIT_MATMUL, so this claim is truthful.
        Pattern einsumOpRow = Pattern.compile("opRow name=\"einsum\"[\\s\\S]{0,200}category=MATMUL");
        assertTrue(einsumOpRow.matcher(report).find(),
                "expected opRow name=\"einsum\" ... category=MATMUL in the KernelSpec catalog "
                        + "report (einsum is a genuine tensor contraction, ADR-0141 Sec 1):\n" + report);

        // triangular_solve moved OFF category MATMUL onto the new, truthful LINEAR_SOLVE --
        // it is blocked TRSM, not a contraction.
        Pattern trsmOpRow = Pattern.compile(
                "opRow name=\"triangular_solve\"[\\s\\S]{0,200}category=LINEAR_SOLVE");
        assertTrue(trsmOpRow.matcher(report).find(),
                "expected opRow name=\"triangular_solve\" ... category=LINEAR_SOLVE in the "
                        + "KernelSpec catalog report (triangular_solve is blocked TRSM, not a "
                        + "contraction -- it must not still claim category=MATMUL):\n" + report);

        // Directly target the exact issue-line text formatKernelSpecCatalogReport() emits
        // (KernelSpecConsistency.cpp: "  [" + kind + "] " + specName + ... ": " + detail + "\n")
        // for the specific issue kind this task fixed, rather than relying only on the
        // opRow/category checks above or the blanket issue-count assertion below.
        assertFalse(report.contains("[CATEGORY_TRAIT_MISSING] einsum"),
                "einsum must not report CATEGORY_TRAIT_MISSING because its own "
                        + "addTraits() states OP_TRAIT_MATMUL:\n" + report);
        assertFalse(report.contains("[CATEGORY_TRAIT_MISSING] triangular_solve"),
                "triangular_solve must not report CATEGORY_TRAIT_MISSING because its "
                        + "row category is LINEAR_SOLVE (kernelCategoryTrait == 0):\n" + report);

        // The registration issues this report lists (CATEGORY_TRAIT_MISSING among them), all of them.
        assertEquals(0, nativeOps.kernelSpecCatalogRegistrationIssueCount(), report);
    }

    // ======================================================================
    // einsum: dtype x arity matrix not already covered by MiscMathLaneParityTest's
    // einsumIdentityMatmulIsIdentity (2-operand, float only).
    // ======================================================================

    @Test
    void einsumTwoOperandContractionMatchesNativeInt32() {
        // einsum.cpp's DECLARE_TYPES admits {ALL_FLOATS, ALL_INTS}, and the KernelSpecOpTable.cpp
        // row's dtype mask is KDT_FLOAT_TYPES | KDT_INTEGER_TYPES -- this proves the admitted
        // integer lane actually executes correctly end to end, not just that the type-check
        // layer accepts it (helpers/impl/einsum.cpp has no per-dtype template instantiation to
        // silently gap, unlike the mergemax precedent in StructuralMiscLaneParityTest).
        INDArray identity = Nd4j.createFromArray(new int[]{1, 0, 0, 1}).reshape(2, 2);
        INDArray b = Nd4j.createFromArray(new int[]{1, 2, 3, 4}).reshape(2, 2);
        INDArray out = Nd4j.linalg().einsum(new INDArray[]{identity, b}, "ij,jk->ik");
        assertArrayEquals(new int[]{1, 2, 3, 4}, out.dup('c').data().asInt());
    }

    @Test
    void einsumSingleOperandDiagonalExtraction() {
        // 1-operand equations are a genuinely distinct native code path
        // (einsumSingleInput(), helpers/impl/einsum.cpp) from the 2-operand contraction the
        // existing einsumIdentityMatmulIsIdentity test exercises -- "ii->i" extracts the main
        // diagonal of a 3x3 matrix.
        INDArray m = Nd4j.createFromArray(new float[]{1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f}).reshape(3, 3);
        INDArray out = Nd4j.linalg().einsum(new INDArray[]{m}, "ii->i");
        assertArrayEquals(new float[]{1f, 5f, 9f}, out.dup('c').data().asFloat());
    }

    @Test
    void einsumThreeOperandChainContractionMatchesHandComputedProduct() {
        // 3+ operands take the N-input pairwise left-to-right reduction path
        // (helpers/impl/einsum.cpp's "N-input: pairwise left-to-right reduction" branch),
        // distinct from both the 1- and 2-operand paths above. "ij,jk,kl->il" is a plain matrix
        // chain product: A=I, B=2I, C=[[1,2],[3,4]] -> A@B@C == 2*C == [[2,4],[6,8]].
        INDArray a = Nd4j.createFromArray(new float[]{1f, 0f, 0f, 1f}).reshape(2, 2);
        INDArray b = Nd4j.createFromArray(new float[]{2f, 0f, 0f, 2f}).reshape(2, 2);
        INDArray c = Nd4j.createFromArray(new float[]{1f, 2f, 3f, 4f}).reshape(2, 2);
        INDArray out = Nd4j.linalg().einsum(new INDArray[]{a, b, c}, "ij,jk,kl->il");
        assertArrayEquals(new float[]{2f, 4f, 6f, 8f}, out.dup('c').data().asFloat());
    }

    // ======================================================================
    // Targeted native-contract regression coverage for helpers/impl/einsum.cpp behavior not
    // already exercised by the three tests above: ellipsis batch-label broadcast via
    // stride-0 views, repeated-label diagonal extraction generalized past rank 2, bit-exact
    // INT64/UINT64 typed accumulation, and a repeated label surviving the N-input pairwise
    // chain driver.
    // ======================================================================

    @Test
    void einsumEllipsisBatchBroadcastMatchesHandComputedProduct() {
        // An ellipsis batch label must broadcast size-1-vs-N across
        // operands via broadcastViewOverLeadingAxes's stride-0 view (helpers/impl/einsum.cpp),
        // using the numpy/ONNX broadcast rule (max extent, size-1 tolerant) -- not "whichever
        // operand was scanned last" sizing the batch label, which silently picked the wrong
        // size whenever one operand's ellipsis batch dim broadcasts against another's. A's
        // single batch slice must apply to each of B's 3 batch slices.
        INDArray a = Nd4j.createFromArray(new float[]{1f, 2f, 0f, 1f}).reshape(1, 2, 2);
        INDArray b = Nd4j.createFromArray(new float[]{
                1f, 2f, 3f, 4f,
                5f, 6f, 7f, 8f,
                9f, 10f, 11f, 12f
        }).reshape(3, 2, 2);
        INDArray out = Nd4j.linalg().einsum(new INDArray[]{a, b}, "...ij,...jk->...ik");
        assertArrayEquals(new long[]{3, 2, 2}, out.shape(),
                "batch label must broadcast to the larger operand's extent (3), not collapse "
                        + "to 1 or throw");
        assertArrayEquals(new float[]{
                7f, 10f, 3f, 4f,
                19f, 22f, 7f, 8f,
                31f, 34f, 11f, 12f
        }, out.dup('c').data().asFloat());
    }

    @Test
    void einsumRepeatedLabelInTwoOperandContractionGeneralizesPastRank2() {
        // takeIntraOperandDiagonal (helpers/impl/einsum.cpp) must
        // resolve a repeated label on a rank-3+ operand, not only the rank-2 "ii->i" trace
        // case einsumSingleOperandDiagonalExtraction above already covers. Axes 0 and 1 both
        // carry label 'i' on a (2,2,3) operand; the off-diagonal entries below are garbage
        // values a correct diagonal extraction must never read -- if einsumTwoInputs's
        // first-occurrence classification (std::string::find) ever reached this operand
        // unreduced, the garbage would leak into the contraction result below.
        INDArray a = Nd4j.createFromArray(new float[]{
                1f, 2f, 3f,         // i=0,i=0 (diagonal)
                100f, 100f, 100f,   // i=0,i=1 (off-diagonal garbage)
                200f, 200f, 200f,   // i=1,i=0 (off-diagonal garbage)
                4f, 5f, 6f          // i=1,i=1 (diagonal)
        }).reshape(2, 2, 3);
        INDArray b = Nd4j.createFromArray(new float[]{
                1f, 0f,
                0f, 1f,
                1f, 1f
        }).reshape(3, 2);
        INDArray out = Nd4j.linalg().einsum(new INDArray[]{a, b}, "iij,jk->ik");
        assertArrayEquals(new float[]{4f, 5f, 10f, 11f}, out.dup('c').data().asFloat(),
                "diagonal of A must be [[1,2,3],[4,5,6]] before contracting with B; any leaked "
                        + "off-diagonal garbage would produce a different result");
    }

    @Test
    void einsumRepeatedLabelSurvivesThreeOperandChain() {
        // A repeated label inside ONE operand of an N>=3 chain must
        // be resolved before classification at EVERY pairwise step the N-input left-to-right
        // reduction drives (helpers/impl/einsum.cpp's einsum() "N-input" branch calls
        // einsumTwoInputs repeatedly; einsumTwoInputs itself takes the diagonal of each
        // operand it is handed, every time). This carries the same repeated-label operand
        // from einsumRepeatedLabelInTwoOperandContractionGeneralizesPastRank2 above into a
        // third contraction step, rather than exercising the diagonal pre-pass only once in
        // isolation -- the defect this guards against is a repeated label reaching the first
        // pairwise step correctly but an intermediate/chain step re-deriving sizes wrong.
        INDArray a = Nd4j.createFromArray(new float[]{
                1f, 2f, 3f,
                100f, 100f, 100f,
                200f, 200f, 200f,
                4f, 5f, 6f
        }).reshape(2, 2, 3);
        INDArray b = Nd4j.createFromArray(new float[]{
                1f, 0f,
                0f, 1f,
                1f, 1f
        }).reshape(3, 2);
        INDArray c = Nd4j.createFromArray(new float[]{2f, 0f, 0f, 2f}).reshape(2, 2);
        INDArray out = Nd4j.linalg().einsum(new INDArray[]{a, b, c}, "iij,jk,kl->il");
        assertArrayEquals(new float[]{8f, 10f, 20f, 22f}, out.dup('c').data().asFloat());
    }

    @Test
    void einsumDiagonalExtractionIsExactForInt64AndUint64BeyondDoublePrecision() {
        // takeIntraOperandDiagonalTyped_<T> (helpers/impl/einsum.cpp)
        // must copy through the operand's OWN storage type, never round-trip through
        // `double`. Doubles only carry 53 bits of exact integer mantissa, so every value
        // below is an ODD integer whose magnitude exceeds 2^53 (9007199254740992) -- a
        // double round-trip would silently round each one to an adjacent even value.
        // Checked for both INT64 and UINT64 since the native dispatch is
        // BUILD_SINGLE_SELECTOR'd per dtype with no shared fallback path.
        long d0 = 9007199254740993L;       // 2^53 + 1
        long d1 = 9007199254740995L;       // 2^53 + 3
        long d2 = 4611686018427387905L;    // 2^62 + 1

        INDArray int64Matrix = Nd4j.createFromArray(new long[]{
                d0, 0L, 0L,
                0L, d1, 0L,
                0L, 0L, d2
        }).reshape(3, 3).castTo(DataType.INT64);
        INDArray int64Out = Nd4j.linalg().einsum(new INDArray[]{int64Matrix}, "ii->i");
        assertEquals(DataType.INT64, int64Out.dataType());
        assertEquals(d0, int64Out.getLong(0), "INT64 diagonal entry 0 must be bit-exact, not double-rounded");
        assertEquals(d1, int64Out.getLong(1), "INT64 diagonal entry 1 must be bit-exact, not double-rounded");
        assertEquals(d2, int64Out.getLong(2), "INT64 diagonal entry 2 must be bit-exact, not double-rounded");

        INDArray uint64Matrix = int64Matrix.castTo(DataType.UINT64);
        INDArray uint64Out = Nd4j.linalg().einsum(new INDArray[]{uint64Matrix}, "ii->i");
        assertEquals(DataType.UINT64, uint64Out.dataType());
        assertEquals(d0, uint64Out.getLong(0), "UINT64 diagonal entry 0 must be bit-exact, not double-rounded");
        assertEquals(d1, uint64Out.getLong(1), "UINT64 diagonal entry 1 must be bit-exact, not double-rounded");
        assertEquals(d2, uint64Out.getLong(2), "UINT64 diagonal entry 2 must be bit-exact, not double-rounded");
    }

    // ======================================================================
    // triangular_solve: lower/upper x adjoint/no-adjoint flag matrix (ALL_FLOATS dtype mask --
    // one float dtype exercising all 4 B_ARG(0)/B_ARG(1) combinations). The existing
    // triangularSolveLowerMatchesHandSolvedSystem test only covers lower=true, adjoint=false.
    // ======================================================================

    static Stream<Arguments> triangularSolveFlagMatrix() {
        return Stream.of(
                // lower,  adjoint, matrix (row-major 2x2),      rhs,            expected x
                Arguments.of(true, false, new float[]{2f, 0f, 1f, 1f}, new float[]{4f, 9f}, new float[]{2f, 7f}),
                Arguments.of(true, true, new float[]{2f, 0f, 1f, 1f}, new float[]{11f, 5f}, new float[]{3f, 5f}),
                Arguments.of(false, false, new float[]{2f, 1f, 0f, 1f}, new float[]{11f, 5f}, new float[]{3f, 5f}),
                Arguments.of(false, true, new float[]{2f, 1f, 0f, 1f}, new float[]{4f, 9f}, new float[]{2f, 7f}));
    }

    // triangularSolveDtypeFlagMatrix pairs every (lower, adjoint) case with every dtype
    // TriangularSolveContract's dtype gate admits (FLOAT/DOUBLE/HALF/BFLOAT16); Vulkan's
    // StructuredComputeToSpirv TRIANGULAR_SOLVE case shares the identical
    // classifyTriangularSolveDtype gate and emitTriangularSolveProgram instantiation every other
    // lane in this file uses, so it admits the same dtypes.
    @ParameterizedTest(name = "Vulkan row-contract dtype={0} lower={1} adjoint={2}")
    @MethodSource("triangularSolveDtypeFlagMatrix")
    void triangularSolveVulkanRowContractEagerAndReplay(DataType dtype, boolean lower, boolean adjoint,
            float[] matrixFlat, float[] rhsFlat, float[] expectedFlat) {
        LaneUnderTest.VULKAN.requireRunnable();
        try (INDArray matrix = Nd4j.createFromArray(matrixFlat).castTo(dtype).reshape(2, 2);
             INDArray rhs = Nd4j.createFromArray(rhsFlat).castTo(dtype).reshape(2, 1);
             SameDiff sd = SameDiff.create()) {
            try (INDArray eager = Nd4j.linalg().triangularSolve(matrix, rhs, lower, adjoint)) {
                assertArrayEquals(expectedFlat, eager.dup('c').data().asFloat());
            }
            SDVariable a = sd.placeHolder("a", dtype, 2, 2);
            SDVariable b = sd.placeHolder("b", dtype, 2, 1);
            sd.linalg().triangularSolve("out", a, b, lower, adjoint);
            sd.setOutputs("out");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> inputs = Map.of("a", matrix, "b", rhs);
            sd.outputSingle(inputs, "out");
            DspPlanCompilation.requireCompiled(sd.dsp(), "Vulkan LINEAR_SOLVE row-contract");
            INDArray first = DspPlanCompilation.executeUntilLaneExecuted(sd.dsp(),
                    () -> sd.outputSingle(inputs, "out"), "Vulkan LINEAR_SOLVE initial");
            assertArrayEquals(expectedFlat, first.dup('c').data().asFloat());
            rhs.addi(0.5);
            try (INDArray eagerChanged = Nd4j.linalg().triangularSolve(matrix, rhs, lower, adjoint)) {
                INDArray replay = DspPlanCompilation.executeUntilLaneExecuted(sd.dsp(),
                        () -> sd.outputSingle(inputs, "out"), "Vulkan LINEAR_SOLVE changed RHS");
                assertArrayEquals(eagerChanged.dup('c').data().asFloat(),
                        replay.dup('c').data().asFloat());
            }
        }
    }

    // triangularSolveNonExactLowPrecisionMatrix (defined further below, shared with the CPU-MLIR
    // and forced-CUDA-lane 6x6 coverage) reused here rather than duplicated: Vulkan's
    // StructuredComputeToSpirv TRIANGULAR_SOLVE case shares the identical classifyTriangularSolveDtype
    // gate every other lane in this file uses, so a HALF/BFLOAT16 decline on this row is a live
    // central-registry possibility, not merely a hypothetical -- assertCoverageContract below holds
    // the lane to that verdict (EMIT -> bit-exact in-lane check; DECLINE -> assert not compiled)
    // instead of a bare assumeTrue/skip.
    @ParameterizedTest(name = "Vulkan row-contract 6x6 nonExact dtype={0}")
    @MethodSource("triangularSolveNonExactLowPrecisionMatrix")
    @DisplayName("triangular_solve 6x6 non-exactly-representable HALF/BFLOAT16 operands on the "
            + "Vulkan row-contract path are held to the central registry's coverage verdict for the "
            + "row: an EMIT must be bit-exact against the plain native same-dtype oracle, a DECLINE "
            + "must be asserted, not silently skipped")
    void triangularSolveVulkanRowContractSixBySixNonExactLowPrecisionCoverageVerdict(DataType dtype,
            float[] matrixFlat, float[] rhsFlat) {
        LaneUnderTest lane = LaneUnderTest.VULKAN;
        lane.requireRunnable();

        DspDiagnostics.enableCategories(DspDiagnostics.COMPILE | DspDiagnostics.BACKEND);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
        DspDiagnostics.clear();

        final int n = 6;
        try (INDArray matrix = Nd4j.createFromArray(matrixFlat).castTo(dtype).reshape(n, n);
             INDArray rhs = Nd4j.createFromArray(rhsFlat).castTo(dtype).reshape(n, 1);
             SameDiff sd = SameDiff.create()) {
            boolean previousReferenceDsp = InferenceSession.isDynamicShapePlanEnabled();
            INDArray expected;
            try {
                InferenceSession.setDynamicShapePlanEnabled(false);
                expected = Nd4j.linalg().triangularSolve(matrix, rhs, true, false).dup();
            } finally {
                InferenceSession.setDynamicShapePlanEnabled(previousReferenceDsp);
            }
            assertEquals(dtype, expected.dataType(), "native oracle output dtype");

            SDVariable a = sd.placeHolder("a", dtype, n, n);
            SDVariable b = sd.placeHolder("b", dtype, n, 1);
            sd.linalg().triangularSolve("out", a, b, true, false);
            sd.setOutputs("out");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> inputs = Map.of("a", matrix, "b", rhs);
            String opName = sd.getVariableOutputOp("out").opName();
            String context = lane + ":triangular_solve:6x6,nonExact:" + dtype;
            // Pinned before the first, compiling call, by the verdict the contract holds the lane to.
            try (LaneUnderTest.LanePin pin = lane.pinForVerdict(sd, opName, dtype, context)) {
                try {
                    sd.outputSingle(inputs, "out");
                } catch (RuntimeException failure) {
                    throw pin.attributed(failure, null, context);
                }
                lane.assertCoverageContract(sd, opName, dtype, () -> sd.outputSingle(inputs, "out"),
                        actual -> assertBitExact(context, expected, actual), context);
            }
        }
    }

    @ParameterizedTest(name = "lower={0} adjoint={1}")
    @MethodSource("triangularSolveFlagMatrix")
    void triangularSolveFlagMatrix(boolean lower, boolean adjoint, float[] matrixFlat, float[] rhsFlat,
                                    float[] expected) {
        INDArray matrix = Nd4j.createFromArray(matrixFlat).reshape(2, 2);
        INDArray rhs = Nd4j.createFromArray(rhsFlat).reshape(2, 1);
        INDArray out = Nd4j.linalg().triangularSolve(matrix, rhs, lower, adjoint);
        assertArrayEquals(expected, out.dup('c').data().asFloat(),
                "lower=" + lower + " adjoint=" + adjoint + ": expected " + Arrays.toString(expected)
                        + " got " + out);
    }

    // ======================================================================
    // Regression: a tensormmul slot must never be grouped into batched-cuBLAS GEMM, even
    // though it shares OP_TRAIT_MATMUL and a 2-input arity with genuine matmul slots in the
    // same plan. detectBatchedGemmGroups (NativeDynamicShapePlan_batchgemm.cu, around line
    // 300) must gate eligibility on "kernelspec::metaMatmulExpansion(slot) !=
    // MatmulExpansion::GEMM || ...", which only the "matmul" row satisfies
    // ({"matmul", MATMUL, 0, MatmulExpansion::GEMM} vs {"tensormmul", MATMUL, 0}, the latter
    // defaulting MatmulExpansion to NONE). Gating instead on "!isMatmulOp(slot.ident.op) ||
    // slot.wiring.numInputs != 2 || ..." would admit tensormmul, since OP_TRAIT_MATMUL is set
    // on tensormmul.cpp's own addTraits(), category MATMUL, and the Java
    // TensorMmul/tensordot op always has exactly 2 inputs.
    //
    // A tensormmul slot admitted into this path would have its iArgs[0]/[1]
    // (dimensionsX.length / dimensionsX[0], NOT transposeA/transposeB) misread as the GEMM
    // transpose flags by extractMatmulDims -- this test's correctness assertion on the
    // tensormmul output is what would catch that corruption; the group/segment-count
    // assertions are what would catch it being silently swept into (or forming its own)
    // batched-GEMM group in the first place.
    // ======================================================================

    private static final int BRANCH_M = 4;
    private static final int BRANCH_K = 6;
    private static final int BRANCH_N = 5;
    private static final int EXECUTIONS = 8;

    @Test
    @DisplayName("tensormmul slot sharing a plan with 2 real matmul slots is excluded from "
            + "detectBatchedGemmGroups on CUDA")
    void tensorMmulSlotExcludedFromBatchedGemmGrouping() {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA,
                "batched-cuBLAS grouping is CUDA-only");

        long[] mmXShape = {BRANCH_M, BRANCH_K};
        long[] mmYShape = {BRANCH_K, BRANCH_N};
        long[] mmOutShape = {BRANCH_M, BRANCH_N};
        long[] tmmOperandShape = {BRANCH_M, BRANCH_K};
        long[] tmmOutShape = {BRANCH_M, BRANCH_M};

        InferenceSession.setDynamicShapePlanEnabled(true);
        DspDiagnostics.enableCategories(DspDiagnostics.EXECUTE);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
        DspDiagnostics.clear();

        try (SameDiff sd = SameDiff.create()) {
            SDVariable x0 = sd.placeHolder("x0", DataType.FLOAT, mmXShape);
            SDVariable y0 = sd.placeHolder("y0", DataType.FLOAT, mmYShape);
            SDVariable x1 = sd.placeHolder("x1", DataType.FLOAT, mmXShape);
            SDVariable y1 = sd.placeHolder("y1", DataType.FLOAT, mmYShape);
            SDVariable xt = sd.placeHolder("xt", DataType.FLOAT, tmmOperandShape);
            SDVariable yt = sd.placeHolder("yt", DataType.FLOAT, tmmOperandShape);

            sd.mmul("mm0", x0, y0);
            sd.mmul("mm1", x1, y1);
            sd.tensorMmul("tmm", xt, yt, new int[]{1}, new int[]{1});

            sd.setOutputs("mm0", "mm1", "tmm");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.CUDA_GRAPHS);

            Nd4j.getRandom().setSeed(246813579L);
            for (int iteration = 0; iteration < EXECUTIONS; iteration++) {
                Map<String, INDArray> inputs = new LinkedHashMap<>();
                INDArray x0Val = Nd4j.rand(DataType.FLOAT, mmXShape).subi(0.5);
                INDArray y0Val = Nd4j.rand(DataType.FLOAT, mmYShape).subi(0.5);
                INDArray x1Val = Nd4j.rand(DataType.FLOAT, mmXShape).subi(0.5);
                INDArray y1Val = Nd4j.rand(DataType.FLOAT, mmYShape).subi(0.5);
                INDArray xtVal = Nd4j.rand(DataType.FLOAT, tmmOperandShape).subi(0.5);
                INDArray ytVal = Nd4j.rand(DataType.FLOAT, tmmOperandShape).subi(0.5);
                inputs.put("x0", x0Val);
                inputs.put("y0", y0Val);
                inputs.put("x1", x1Val);
                inputs.put("y1", y1Val);
                inputs.put("xt", xtVal);
                inputs.put("yt", ytVal);

                Map<String, INDArray> actual = sd.output(inputs, "mm0", "mm1", "tmm");

                assertMatchesEagerMmul(actual.get("mm0"), x0Val, y0Val, mmOutShape, "mm0", iteration);
                assertMatchesEagerMmul(actual.get("mm1"), x1Val, y1Val, mmOutShape, "mm1", iteration);
                assertMatchesEagerTensorMmul(actual.get("tmm"), xtVal, ytVal, tmmOutShape, iteration);
            }

            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING,
                    "EinsumTrsmLaneParityTest.tensorMmulSlotExcludedFromBatchedGemmGrouping");

            String report = DspDiagnostics.getJsonReport();
            assertTensorMmulNeverCountedAsBatchedGemmCandidate(report);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * Asserts {@code detectBatchedGemmGroups} saw exactly 2 eligible segments (the two real
     * {@code matmul}-ABI {@code Mmul} slots) forming exactly 1 group of 2 members -- never 3
     * segments (which would mean the {@code tensormmul} slot was swept in as a candidate) and
     * never a second, 1-member group (which would mean it formed its own bogus group).
     */
    private static void assertTensorMmulNeverCountedAsBatchedGemmCandidate(String report) {
        assertTrue(report != null && !report.isEmpty(),
                "no DSP diagnostics report was captured -- EXECUTE category never fired. Is "
                        + "detectBatchedGemmGroups still reachable from this plan's native dispatch path?");

        // The "%d segments" field is segments_.size() -- the plan's own execution-segment
        // count (NativeDynamicShapePlan_batchgemm_common.cpp:444-449). That is a structural
        // fact of how the backend's lowering/fusion split (or didn't split) this 3-op graph
        // into segments, and legitimately differs across backends (CUDA_GRAPHS-mode Triton
        // fusion can merge mm0/mm1/tmm into fewer segments than CPU's slot-by-slot lowering
        // does), so it is never a safe backend-agnostic invariant to hardcode. The actual
        // per-backend invariant under test -- "the tensormmul slot never reaches the
        // eligibility gate that mm0/mm1 pass" -- is the "totalMatmuls" field on the same
        // line: it counts slots that passed metaMatmulExpansion(slot) == GEMM, numInputs==2,
        // controlFlowType==CF_NONE and !frozenConstantSlot() (same file, line 266), which
        // excludes tensormmul by construction regardless of how segments were split.
        Pattern foundPattern = Pattern.compile(
                "detectBatchedGemmGroups: found (\\d+) groups from (\\d+) segments \\(totalMatmuls=(\\d+)");
        Matcher foundMatcher = foundPattern.matcher(report);
        int lastGroups = -1;
        int lastTotalMatmuls = -1;
        boolean sawDetection = false;
        while (foundMatcher.find()) {
            sawDetection = true;
            lastGroups = Integer.parseInt(foundMatcher.group(1));
            lastTotalMatmuls = Integer.parseInt(foundMatcher.group(3));
        }
        assertTrue(sawDetection, "never saw a \"detectBatchedGemmGroups: found N groups\" diagnostic line. "
                + "Full report:\n" + report);
        assertEquals(2, lastTotalMatmuls,
                "detectBatchedGemmGroups must only ever see 2 eligible matmul candidates (the 2 real "
                        + "matmul-ABI slots mm0/mm1) -- 3 would mean the tensormmul slot was wrongly admitted "
                        + "as a batched-GEMM candidate by an \"OP_TRAIT_MATMUL + 2 inputs\" predicate instead of "
                        + "the row-derived metaMatmulExpansion(slot) == GEMM check. Found "
                        + lastTotalMatmuls + ". Full report:\n" + report);
        assertEquals(1, lastGroups,
                "expected exactly 1 batched-GEMM group (the 2 identical-signature matmul slots), found "
                        + lastGroups + ". Full report:\n" + report);

        Pattern groupLinePattern = Pattern.compile("batched GEMM group (\\d+): (\\d+) matmuls, slots");
        Matcher groupLineMatcher = groupLinePattern.matcher(report);
        List<Integer> memberCounts = new ArrayList<>();
        while (groupLineMatcher.find()) {
            memberCounts.add(Integer.parseInt(groupLineMatcher.group(2)));
        }
        assertEquals(1, memberCounts.size(),
                "expected exactly 1 \"batched GEMM group\" diagnostic line, found " + memberCounts.size()
                        + ". Full report:\n" + report);
        assertEquals(2, memberCounts.get(0),
                "expected the single batched-GEMM group to have exactly 2 members (the 2 real matmul "
                        + "slots, never the tensormmul slot), got " + memberCounts.get(0) + ". Full report:\n"
                        + report);
    }

    private static void assertMatchesEagerMmul(INDArray actual, INDArray x, INDArray y, long[] outShape,
                                                String branch, int iteration) {
        INDArray expected = Nd4j.base().mmul(x, y).dup();
        assertArrayEquals(expected.dup('c').data().asFloat(), actual.dup('c').data().asFloat(), 1e-5f,
                branch + " iteration " + iteration + ": DSP replay diverged from eager matmul reference");
    }

    private static void assertMatchesEagerTensorMmul(INDArray actual, INDArray xt, INDArray yt, long[] outShape,
                                                      int iteration) {
        INDArray expected = Nd4j.base().tensorMmul(xt, yt, new int[]{1}, new int[]{1}).dup();
        assertArrayEquals(outShape, actual.shape(),
                "tmm iteration " + iteration + ": shape diverged from eager tensormmul reference -- a sign "
                        + "the slot was misrouted through the GEMM-ABI batched path");
        assertArrayEquals(expected.dup('c').data().asFloat(), actual.dup('c').data().asFloat(),
                "tmm iteration " + iteration + ": DSP replay diverged from eager tensormmul reference -- a "
                        + "sign iArgs were misread as transA/transB by the GEMM-ABI path");
    }

    // ======================================================================
    // EinsumContract.h/.cpp + MatmulContract.cpp's
    // `row.einsumContraction` branch give einsum real admission+build (not merely a decline) on
    // CPU-MLIR/Triton/NVRTC-PTX for the narrow case EinsumContract::reducesToPlainGemm() models --
    // a 2-operand equation with no label repeated within either operand's own subscript and no
    // leftover output permute. TriangularSolveContract.h/.cpp gives triangular_solve's CPU-MLIR
    // row-only prefilter a real, specific decline reason in place of a generic category message.
    // These three tests prove, from the CPU-MLIR lane specifically (the only one of the three
    // lanes with a Java-visible, build-free-verifiable diagnostic line):
    //   1. the plain-GEMM case is actually built through the shared contract, not merely
    //      correct-by-coincidence via ordinary native dispatch;
    //   2. the N-operand chain case (already proven correct by
    //      einsumThreeOperandChainContractionMatchesHandComputedProduct above) is honestly NOT
    //      claimed by that same contract, since EinsumContract does not model chains as one GEMM;
    //   3. triangular_solve's row-only CPU-MLIR prefilter surfaces
    //      TriangularSolveContract's real, specific decline reason (the igammaSeries
    //      ExprLaneTable-coordination gap) instead of a generic "no lowering for category"
    //      message.
    //
    // NOT exercised here: Triton/NVRTC-PTX admission for the same plain-GEMM case (no
    // Java-visible, build-free diagnostic line names the op the way CpuMatmulProgram.cpp's "CPU
    // CONTRACT %s: shared program" line does -- TritonIRBuilder's buildOpTable() entry and
    // JitMatmulBindings.h's jitIsMatmulSlot/bindJitMatmul are covered by direct source
    // inspection instead), and the repeated-label-within-
    // one-operand hazard case (e.g. "ii,ij->j"): EinsumContract declines it
    // (hasRepeatedLabelHazard) specifically because native's own permute-construction
    // (helpers/impl/einsum.cpp's einsumTwoInputs, which sizes permA/permB by first-occurrence-only
    // std::string::find) silently builds a too-short permutation vector for it -- exercising that
    // exact equation end to end risks reproducing a native crash/corruption unrelated to the
    // einsum/triangular_solve category and contract fix, so it is deliberately not given a live
    // test here.
    // ======================================================================

    // ======================================================================
    // TriangularSolveContract admits, and
    // CpuTriangularSolveProgram.cpp gives triangular_solve a real CPU-MLIR build, so the three
    // tests below use the shared LaneUnderTest.CPU_MLIR pattern (
    // RanInLaneStrategy.AUTO_MODE_TAGGED_AUDIT) instead of matching a specific diagnostic-string
    // literal -- the same idiom JitNormContractLaneParityTest/DspMatmulBetaLaneCompositionTest use
    // for every other contract-backed lane in this suite. No decline assertion remains for either
    // row: einsum's plain-GEMM case positively proves an EMIT verdict on CPU-MLIR, the 3-operand
    // chain positively proves it is never compiled into a CPU-MLIR segment (SUPPLY/native instead,
    // since EinsumContract does not model chains as one GEMM), and triangular_solve positively
    // proves a build-and-bit-exact EMIT verdict.
    //
    // Triton/NVRTC-PTX admission+emission for both rows is wired -- see the forced-lane matrix
    // tests below. The plain-GEMM row below also gets a LaneUnderTest.VULKAN case, held to the
    // central registry's Vulkan coverage verdict for the einsum row
    // (LaneUnderTest#assertCoverageContract).
    // ======================================================================

    @Test
    @DisplayName("2-operand plain-GEMM einsum (\"ij,jk->ik\") is admitted and built through the "
            + "shared MatmulContract on the CPU-MLIR lane")
    void einsumTwoOperandPlainGemmAdmitsSharedMatmulContractOnCpuMlir() {
        LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        lane.requireRunnable();

        INDArray a = Nd4j.createFromArray(new float[]{1f, 2f, 3f, 4f, 5f, 6f}).reshape(2, 3);
        INDArray b = Nd4j.createFromArray(new float[]{7f, 8f, 9f, 10f, 11f, 12f}).reshape(3, 2);
        INDArray expected = Nd4j.linalg().einsum(new INDArray[]{a, b}, "ij,jk->ik");

        boolean previousLocalDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope ignored = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | lane.proofDiagnosticCategories())) {
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 3, 2);
            sd.linalg().einsum("out", new SDVariable[]{x, y}, "ij,jk->ik");
            sd.setOutputs("out");
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", a);
            inputs.put("y", b);
            String opName = sd.getVariableOutputOp("out").opName();
            String context = lane + ":einsum:ij,jk->ik";
            INDArray out = lane.executeInLane(sd, () -> sd.output(inputs, "out").get("out"), context);
            assertArrayEquals(expected.dup('c').data().asFloat(), out.dup('c').data().asFloat(),
                    "einsum \"ij,jk->ik\" DSP output diverged from the eager reference");

            DspHandle handle = sd.dsp();
            lane.assertEmittedInLane(handle, opName, DspDiagnostics.getJsonReport(), context);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousLocalDsp);
            restoreEnvironment.run();
        }
    }

    /**
     * The CPU-MLIR einsum row admits an ellipsis equation through the shared EinsumContract probe
     * (cpuEinsumRowReason), which cannot see the ellipsis's rank before shapes bind; the bound
     * build then broadcasts the batch extent 1 against 3. Admission is the build (ADR-0141), so
     * the slot must emit and match the per-batch product.
     */
    @Test
    @DisplayName("Ellipsis-broadcast einsum (\"...ij,...jk->...ik\", [1,2,2] x [3,2,2]) is admitted "
            + "through the shared EinsumContract probe and built on the CPU-MLIR lane")
    void einsumEllipsisBroadcastAdmitsSharedEinsumContractOnCpuMlir() {
        LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        lane.requireRunnable();

        DspDiagnostics.enableCategories(DspDiagnostics.COMPILE | DspDiagnostics.BACKEND);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
        DspDiagnostics.clear();

        INDArray a = Nd4j.createFromArray(new float[]{1f, 2f, 3f, 4f}).reshape(1, 2, 2);
        INDArray b = Nd4j.createFromArray(new float[]{5f, 6f, 7f, 8f, 9f, 10f, 11f, 12f, 13f, 14f, 15f, 16f})
                .reshape(3, 2, 2);
        INDArray expected = Nd4j.create(DataType.FLOAT, 3, 2, 2);
        for (int batch = 0; batch < 3; batch++) {
            expected.slice(batch).assign(a.slice(0).mmul(b.slice(batch)));
        }

        boolean previousLocalDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 2, 2);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 3, 2, 2);
            sd.linalg().einsum("out", new SDVariable[]{x, y}, "...ij,...jk->...ik");
            sd.setOutputs("out");
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", a);
            inputs.put("y", b);
            String opName = sd.getVariableOutputOp("out").opName();
            String context = lane + ":einsum:...ij,...jk->...ik";
            INDArray out = lane.executeInLane(sd, () -> sd.output(inputs, "out").get("out"), context);
            assertArrayEquals(new long[]{3, 2, 2}, out.shape(), context + " output shape");
            assertArrayEquals(expected.data().asFloat(), out.dup('c').data().asFloat(),
                    "einsum \"...ij,...jk->...ik\" DSP output diverged from the per-batch product");

            DspHandle handle = sd.dsp();
            lane.assertEmittedInLane(handle, opName, DspDiagnostics.getJsonReport(), context);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousLocalDsp);
            restoreEnvironment.run();
        }
    }

    @Test
    @DisplayName("2-operand plain-GEMM einsum (\"ij,jk->ik\") on the Vulkan lane is held to the "
            + "central registry's coverage verdict for the einsum row")
    void einsumTwoOperandPlainGemmAdmitsSharedEinsumContractOnVulkan() {
        LaneUnderTest lane = LaneUnderTest.VULKAN;
        lane.requireRunnable();

        INDArray a = Nd4j.createFromArray(new float[]{1f, 2f, 3f, 4f, 5f, 6f}).reshape(2, 3);
        INDArray b = Nd4j.createFromArray(new float[]{7f, 8f, 9f, 10f, 11f, 12f}).reshape(3, 2);
        INDArray expected = Nd4j.linalg().einsum(new INDArray[]{a, b}, "ij,jk->ik");

        boolean previousLocalDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope ignored = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | lane.proofDiagnosticCategories())) {
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 3, 2);
            sd.linalg().einsum("out", new SDVariable[]{x, y}, "ij,jk->ik");
            sd.setOutputs("out");
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", a);
            inputs.put("y", b);
            String opName = sd.getVariableOutputOp("out").opName();
            String context = lane + ":einsum:ij,jk->ik";
            // Pinned before the first, compiling call, by the verdict the contract holds the lane to.
            try (LaneUnderTest.LanePin pin = lane.pinForVerdict(sd, opName, DataType.FLOAT, context)) {
                for (int run = 0; run < 2; run++) {
                    INDArray out;
                    try {
                        out = sd.output(inputs, "out").get("out");
                    } catch (RuntimeException failure) {
                        throw pin.attributed(failure, null, context);
                    }
                    assertArrayEquals(expected.dup('c').data().asFloat(), out.dup('c').data().asFloat(),
                            "einsum \"ij,jk->ik\" DSP output diverged from the eager reference (run=" + run + ")");
                }
                lane.assertCoverageContract(sd, opName, DataType.FLOAT, () -> sd.output(inputs, "out").get("out"),
                        inLane -> assertArrayEquals(expected.dup('c').data().asFloat(), inLane.dup('c').data().asFloat(), "einsum \"ij,jk->ik\" in-lane output diverged from the eager reference"), context);
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousLocalDsp);
            restoreEnvironment.run();
        }
    }

    @Test
    @DisplayName("3-operand einsum chain (\"ij,jk,kl->il\") runs as the central einsum program's "
            + "pairwise stage chain (never the shared MatmulContract) and matches native exactly in-lane")
    void einsumThreeOperandChainNeverRoutesThroughSharedMatmulContract() {
        LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        lane.requireRunnable();

        DspDiagnostics.enableCategories(DspDiagnostics.COMPILE | DspDiagnostics.BACKEND);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
        DspDiagnostics.clear();

        INDArray a = Nd4j.createFromArray(new float[]{1f, 0f, 0f, 1f}).reshape(2, 2);
        INDArray b = Nd4j.createFromArray(new float[]{2f, 0f, 0f, 2f}).reshape(2, 2);
        INDArray c = Nd4j.createFromArray(new float[]{1f, 2f, 3f, 4f}).reshape(2, 2);

        boolean previousLocalDsp = InferenceSession.isDynamicShapePlanEnabled();
        LaneUnderTest.LanePin pin = null;
        Runnable restoreEnvironment = lane.applyEnvironment();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 2);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 2, 2);
            SDVariable z = sd.placeHolder("z", DataType.FLOAT, 2, 2);
            sd.linalg().einsum("out", new SDVariable[]{x, y, z}, "ij,jk,kl->il");
            sd.setOutputs("out");
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", a);
            inputs.put("y", b);
            inputs.put("z", c);
            String opName = sd.getVariableOutputOp("out").opName();
            String context = lane + ":einsum:ij,jk,kl->il";
            // Pinned before the first, compiling call, by the verdict the contract holds the lane to.
            pin = lane.pinForVerdict(sd, opName, DataType.FLOAT, context);
            INDArray out;
            try {
                out = sd.output(inputs, "out").get("out");
            } catch (RuntimeException failure) {
                throw pin.attributed(failure, null, context);
            }
            assertArrayEquals(new float[]{2f, 4f, 6f, 8f}, out.dup('c').data().asFloat());

            // The chain is the central einsum program's own multi-stage plan (one kernel stage per
            // native pairwise stage, the intermediate in plan scratch), never the shared
            // MatmulContract: the coverage verdict decides whether the lane compiles it, and an
            // admitted chain must reproduce the native stage order exactly.
            lane.assertCoverageContract(sd, opName, DataType.FLOAT, () -> sd.output(inputs, "out").get("out"),
                    inLane -> assertArrayEquals(new float[]{2f, 4f, 6f, 8f}, inLane.dup('c').data().asFloat(),
                            context + ": in-lane 3-operand chain diverged from the native result"), context);
        } finally {
            if (pin != null) pin.close();
            InferenceSession.setDynamicShapePlanEnabled(previousLocalDsp);
            restoreEnvironment.run();
        }
    }

    // ======================================================================
    // linalgContracts2 step D: EinsumContract (graph/kernelspec/EinsumContract.h)
    // classifies a 1-operand, twice-repeated-label equation as SINGLE_DIAGONAL
    // ("ii->i") or SINGLE_TRACE ("ii->"), and EinsumTemplates.h's own doc
    // ("Every admitted EinsumKind ... is covered by ONE direct per-label
    // gather/multiply/accumulate loop") states both are built by the SAME
    // emitEinsumTemplate instantiation as the plain-GEMM case above, not a
    // separate algorithm. CpuEinsumProgram.cpp's cpuEinsumAdmission confirms
    // this directly: its EinsumKind::TWO_OPERAND_CONTRACTION check (the
    // accumulator-dtype gate) is a narrowing `if`, not a prerequisite --
    // SINGLE_DIAGONAL/SINGLE_TRACE fall through the same float-only gate and
    // admit. These two tests are the DSP-path, bit-exact-vs-eager counterpart
    // to einsumSingleOperandDiagonalExtraction above (which only proves the
    // eager/native result, not that the CPU-MLIR lane builds and matches it).
    // ======================================================================

    @Test
    @DisplayName("1-operand diagonal einsum (\"ii->i\") is admitted and built through the shared "
            + "EinsumContract template on the CPU-MLIR lane, bit-exact against the eager reference")
    void einsumSingleOperandDiagonalAdmitsSharedTemplateOnCpuMlirBitExact() {
        LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        lane.requireRunnable();

        DspDiagnostics.enableCategories(DspDiagnostics.COMPILE | DspDiagnostics.BACKEND);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
        DspDiagnostics.clear();

        INDArray m = Nd4j.createFromArray(new float[]{1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f}).reshape(3, 3);
        INDArray expected = Nd4j.linalg().einsum(new INDArray[]{m}, "ii->i").dup();
        assertArrayEquals(new float[]{1f, 5f, 9f}, expected.dup('c').data().asFloat());

        boolean previousLocalDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 3);
            sd.linalg().einsum("out", new SDVariable[]{x}, "ii->i");
            sd.setOutputs("out");
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", m);
            String opName = sd.getVariableOutputOp("out").opName();
            String context = lane + ":einsum:ii->i";
            INDArray out = lane.executeInLane(sd, () -> sd.output(inputs, "out").get("out"), context);
            assertArrayEquals(expected.dup('c').data().asFloat(), out.dup('c').data().asFloat(),
                    "einsum \"ii->i\" DSP output diverged from the eager reference");

            DspHandle handle = sd.dsp();
            lane.assertEmittedInLane(handle, opName, DspDiagnostics.getJsonReport(), context);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousLocalDsp);
            restoreEnvironment.run();
        }
    }

    @Test
    @DisplayName("1-operand trace einsum (\"ii->\") is admitted and built through the shared "
            + "EinsumContract template on the CPU-MLIR lane, bit-exact against the eager reference")
    void einsumSingleOperandTraceAdmitsSharedTemplateOnCpuMlirBitExact() {
        LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        lane.requireRunnable();

        DspDiagnostics.enableCategories(DspDiagnostics.COMPILE | DspDiagnostics.BACKEND);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
        DspDiagnostics.clear();

        INDArray m = Nd4j.createFromArray(new float[]{1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f}).reshape(3, 3);
        INDArray expected = Nd4j.linalg().einsum(new INDArray[]{m}, "ii->").dup();
        assertArrayEquals(new float[]{15f}, expected.dup('c').data().asFloat());

        boolean previousLocalDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 3);
            sd.linalg().einsum("out", new SDVariable[]{x}, "ii->");
            sd.setOutputs("out");
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", m);
            String opName = sd.getVariableOutputOp("out").opName();
            String context = lane + ":einsum:ii->";
            INDArray out = lane.executeInLane(sd, () -> sd.output(inputs, "out").get("out"), context);
            assertArrayEquals(expected.dup('c').data().asFloat(), out.dup('c').data().asFloat(),
                    "einsum \"ii->\" DSP output diverged from the eager reference");

            DspHandle handle = sd.dsp();
            lane.assertEmittedInLane(handle, opName, DspDiagnostics.getJsonReport(), context);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousLocalDsp);
            restoreEnvironment.run();
        }
    }

    @Test
    @DisplayName("triangular_solve (lower, no adjoint) is admitted and built through the shared "
            + "TriangularSolveContract on the CPU-MLIR lane, bit-exact against the native reference")
    void triangularSolveCpuMlirBuildsThroughSharedContractBitExact() {
        LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        lane.requireRunnable();

        DspDiagnostics.enableCategories(DspDiagnostics.COMPILE | DspDiagnostics.BACKEND);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
        DspDiagnostics.clear();

        INDArray matrix = Nd4j.createFromArray(new float[]{2f, 0f, 1f, 1f}).reshape(2, 2);
        INDArray rhs = Nd4j.createFromArray(new float[]{4f, 9f}).reshape(2, 1);

        boolean previousReferenceDsp = InferenceSession.isDynamicShapePlanEnabled();
        INDArray expected;
        try {
            InferenceSession.setDynamicShapePlanEnabled(false);
            expected = Nd4j.linalg().triangularSolve(matrix, rhs, true, false).dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousReferenceDsp);
        }
        // Hand-computed sanity check on top of the native reference: forward substitution on
        // [[2,0],[1,1]] x = [4,9] gives x0 = 4/2 = 2, x1 = (9 - 1*2)/1 = 7.
        assertArrayEquals(new float[]{2f, 7f}, expected.dup('c').data().asFloat());

        boolean previousLocalDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable a = sd.placeHolder("a", DataType.FLOAT, 2, 2);
            SDVariable b = sd.placeHolder("b", DataType.FLOAT, 2, 1);
            sd.linalg().triangularSolve("out", a, b, true, false);
            sd.setOutputs("out");
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("a", matrix);
            inputs.put("b", rhs);
            String opName = sd.getVariableOutputOp("out").opName();
            String context = lane + ":triangular_solve:lower,noAdjoint";
            INDArray out = lane.executeInLane(sd, () -> sd.output(inputs, "out").get("out"), context);
            assertArrayEquals(expected.dup('c').data().asFloat(), out.dup('c').data().asFloat(),
                    "triangular_solve DSP output diverged from the native (DSP-disabled) reference");

            DspHandle handle = sd.dsp();
            lane.assertEmittedInLane(handle, opName, DspDiagnostics.getJsonReport(), context);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousLocalDsp);
            restoreEnvironment.run();
        }
    }

    // Pairs triangularSolveFlagMatrix()'s own 4 (lower, adjoint) cases with every dtype
    // TriangularSolveContract's dtype gate (classifyTriangularSolveDtype) admits -- FLOAT/DOUBLE
    // plus HALF/BFLOAT16, which compute in floatAccumulatorOf(storage, WIDEN_HALF_BF16),
    // carrying the running sum unrounded across the whole row and narrowing only once at
    // triangularSolveDivideGraph's storageRound store, the same as the plain native CPU/CUDA path.
    private static Stream<Arguments> triangularSolveDtypeFlagMatrix() {
        List<Arguments> out = new ArrayList<>();
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16}) {
            for (Arguments flagCase : triangularSolveFlagMatrix().toArray(Arguments[]::new)) {
                Object[] flagArgs = flagCase.get();
                out.add(Arguments.of(dtype, flagArgs[0], flagArgs[1], flagArgs[2], flagArgs[3], flagArgs[4]));
            }
        }
        return out.stream();
    }

    // linalgContracts2 step D: the single test above only proves lower=true/adjoint=false
    // through the shared contract on CPU-MLIR. This reuses triangularSolveDtypeFlagMatrix()'s
    // data (already proven correct at the eager level by that test and by
    // triangularSolveFlagMatrixMatchesNativeAtLowPrecision for HALF/BFLOAT16) to cover the
    // remaining 3 (lower, adjoint) combinations and every admitted dtype through the SAME
    // DSP/shared-contract path -- TriangularSolveContract.h decodes isLower/useAdjoint from the
    // row's own bArgs, and LinearSolveTemplates.h's emitTriangularSolveProgram branches on both
    // flags inside one template, so all 4 combinations must build through the identical
    // instantiation, not 4 separate algorithms.
    @ParameterizedTest(name = "dtype={0} lower={1} adjoint={2}")
    @MethodSource("triangularSolveDtypeFlagMatrix")
    @DisplayName("triangular_solve lower/adjoint flag matrix is admitted and built through the "
            + "shared TriangularSolveContract on the CPU-MLIR lane, bit-exact against the eager reference")
    void triangularSolveCpuMlirFlagMatrixBuildsThroughSharedContractBitExact(
            DataType dtype, boolean lower, boolean adjoint, float[] matrixFlat, float[] rhsFlat,
            float[] expectedFlat) {
        LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        lane.requireRunnable();

        DspDiagnostics.enableCategories(DspDiagnostics.COMPILE | DspDiagnostics.BACKEND);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
        DspDiagnostics.clear();

        INDArray matrix = Nd4j.createFromArray(matrixFlat).castTo(dtype).reshape(2, 2);
        INDArray rhs = Nd4j.createFromArray(rhsFlat).castTo(dtype).reshape(2, 1);
        INDArray expected = Nd4j.linalg().triangularSolve(matrix, rhs, lower, adjoint).dup();
        assertArrayEquals(expectedFlat, expected.dup('c').data().asFloat());

        boolean previousLocalDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable a = sd.placeHolder("a", dtype, 2, 2);
            SDVariable b = sd.placeHolder("b", dtype, 2, 1);
            sd.linalg().triangularSolve("out", a, b, lower, adjoint);
            sd.setOutputs("out");
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("a", matrix);
            inputs.put("b", rhs);
            String opName = sd.getVariableOutputOp("out").opName();
            String context = lane + ":triangular_solve:lower=" + lower + ",adjoint=" + adjoint + ":" + dtype;
            INDArray out = lane.executeInLane(sd, () -> sd.output(inputs, "out").get("out"), context);
            assertArrayEquals(expected.dup('c').data().asFloat(), out.dup('c').data().asFloat(),
                    "lower=" + lower + " adjoint=" + adjoint
                            + ": triangular_solve DSP output diverged from the eager reference");

            DspHandle handle = sd.dsp();
            lane.assertEmittedInLane(handle, opName, DspDiagnostics.getJsonReport(), context);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousLocalDsp);
            restoreEnvironment.run();
        }
    }

    // linalgContracts2 step D: LinearSolveTemplates.h's own batch walk (coordsOf(batchCoords,
    // row, col), "allTensorsAlongDimension({-2,-1})") is exercised by every call above only with
    // an implicit, rank-2 (no batch dim) shape. Two independent lower-triangular systems sharing
    // one leading batch dim proves the template's batch loop itself builds and executes
    // correctly on the CPU-MLIR lane, not just the row/col solve for a single system.
    @Test
    @DisplayName("triangular_solve batched (2 independent lower-triangular systems) is admitted and "
            + "built through the shared TriangularSolveContract on the CPU-MLIR lane, bit-exact "
            + "against the eager reference")
    void triangularSolveCpuMlirBatchBuildsThroughSharedContractBitExact() {
        LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        lane.requireRunnable();

        DspDiagnostics.enableCategories(DspDiagnostics.COMPILE | DspDiagnostics.BACKEND);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
        DspDiagnostics.clear();

        // Batch 0: [[2,0],[1,1]] x=[4,9] -> x0=4/2=2, x1=(9-1*2)/1=7.
        // Batch 1: [[3,0],[2,1]] x=[6,10] -> x0=6/3=2, x1=(10-2*2)/1=6.
        INDArray matrix = Nd4j.createFromArray(new float[]{2f, 0f, 1f, 1f, 3f, 0f, 2f, 1f}).reshape(2, 2, 2);
        INDArray rhs = Nd4j.createFromArray(new float[]{4f, 9f, 6f, 10f}).reshape(2, 2, 1);
        INDArray expected = Nd4j.linalg().triangularSolve(matrix, rhs, true, false).dup();
        assertArrayEquals(new float[]{2f, 7f, 2f, 6f}, expected.dup('c').data().asFloat());

        boolean previousLocalDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable a = sd.placeHolder("a", DataType.FLOAT, 2, 2, 2);
            SDVariable b = sd.placeHolder("b", DataType.FLOAT, 2, 2, 1);
            sd.linalg().triangularSolve("out", a, b, true, false);
            sd.setOutputs("out");
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("a", matrix);
            inputs.put("b", rhs);
            String opName = sd.getVariableOutputOp("out").opName();
            String context = lane + ":triangular_solve:batch=2,lower,noAdjoint";
            INDArray out = lane.executeInLane(sd, () -> sd.output(inputs, "out").get("out"), context);
            assertArrayEquals(expected.dup('c').data().asFloat(), out.dup('c').data().asFloat(),
                    "batched triangular_solve DSP output diverged from the eager reference");

            DspHandle handle = sd.dsp();
            lane.assertEmittedInLane(handle, opName, DspDiagnostics.getJsonReport(), context);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousLocalDsp);
            restoreEnvironment.run();
        }
    }

    // ======================================================================
    // triangular_solve: HALF/BFLOAT16 rounding-placement regression
    // (LinearSolveTemplates.h's triangularSolveStepGraph used to storageRound both the inner
    // product and the running sum at every row of the forward substitution, narrowing the carried
    // sum to HALF/BFLOAT16 mid-reduction instead of keeping it at
    // floatAccumulatorOf(storage, WIDEN_HALF_BF16) (FLOAT32) for the whole row, the way
    // helpers/cpu/triangular_solve.cpp's/helpers/cuda/triangular_solve.cu's
    // `AccT sum -= AccT(A) * AccT(x)` loop does, narrowing once at the final divide). Every other
    // HALF/BFLOAT16 case in this file (triangularSolveDtypeFlagMatrix/triangularSolveForcedCudaLaneMatrix,
    // both built on triangularSolveFlagMatrix()'s 2, 0, 1, 1, 4, 9, 11, 5, 3, 7) is exactly
    // representable in both formats and its deepest row needs only one inner step, so per-step
    // rounding and whole-row FP32 accumulation land on identical bits there -- the bug above is
    // invisible to every other test. This 6x6 lower-triangular system uses 0.1*k + 1/3 operands
    // (not exactly representable in either format) with a deepest row (r=5) needing 5 inner
    // steps, so the two rounding placements diverge: before the fix this failed; after the fix the
    // compiled CPU-MLIR lane is bit-exact against the plain native (DSP disabled) same-dtype
    // oracle, which accumulates in AccT and was already correct.
    // ======================================================================

    /** Builds the 6x6 lower-triangular {matrix, rhs} pair shared by every lane's non-exact,
     *  low-precision 6x6 coverage below (CPU-MLIR, forced-CUDA, Vulkan): 0.1*k + 1/3 operands,
     *  not exactly representable in HALF/BFLOAT16, whose deepest row (r=5) needs 5 inner
     *  forward-substitution steps -- defined exactly once so no lane duplicates the literal. */
    private static float[][] triangularSolveNonExactLowPrecisionSystem() {
        final int n = 6;
        float[] matrix = new float[n * n];
        float[] rhs = new float[n];
        for (int r = 0; r < n; r++) {
            for (int c = 0; c <= r; c++) {
                matrix[r * n + c] = 0.1f * (r + c + 1) + 1f / 3f;
            }
            rhs[r] = 0.1f * (r + 1) + 1f / 3f;
        }
        return new float[][]{matrix, rhs};
    }

    private static Stream<Arguments> triangularSolveNonExactLowPrecisionMatrix() {
        float[][] system = triangularSolveNonExactLowPrecisionSystem();
        List<Arguments> out = new ArrayList<>();
        for (DataType dtype : new DataType[]{DataType.HALF, DataType.BFLOAT16}) {
            out.add(Arguments.of(dtype, system[0].clone(), system[1].clone()));
        }
        return out.stream();
    }

    /** Crosses {@link #triangularSolveNonExactLowPrecisionMatrix} with the forced NVRTC/PTX/Triton
     *  lanes, the same way {@link #triangularSolveForcedCudaLaneMatrix} crosses
     *  {@link #triangularSolveFlagMatrix} -- the shared template every lane derives from must
     *  distinguish per-step storageRound from whole-row FP32 accumulation on the forced-CUDA
     *  lanes exactly as it does on CPU-MLIR, not only there. */
    private static Stream<Arguments> triangularSolveForcedCudaLaneNonExactLowPrecisionMatrix() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : new LaneUnderTest[]{LaneUnderTest.NVRTC, LaneUnderTest.PTX, LaneUnderTest.TRITON}) {
            for (Arguments dtypeCase : triangularSolveNonExactLowPrecisionMatrix().toArray(Arguments[]::new)) {
                Object[] dtypeArgs = dtypeCase.get();
                out.add(Arguments.of(lane, dtypeArgs[0], dtypeArgs[1], dtypeArgs[2]));
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "dtype={0}")
    @MethodSource("triangularSolveNonExactLowPrecisionMatrix")
    @DisplayName("triangular_solve 6x6 lower-triangular, non-exactly-representable HALF/BFLOAT16 operands "
            + "distinguish per-step storageRound from whole-row FP32 accumulation: the compiled CPU-MLIR "
            + "lane must be bit-exact against the plain native same-dtype oracle")
    void triangularSolveCpuMlirSixBySixNonExactLowPrecisionBitExact(DataType dtype, float[] matrixFlat,
                                                                      float[] rhsFlat) {
        LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        lane.requireRunnable();

        DspDiagnostics.enableCategories(DspDiagnostics.COMPILE | DspDiagnostics.BACKEND);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
        DspDiagnostics.clear();

        final int n = 6;
        INDArray matrix = Nd4j.createFromArray(matrixFlat).castTo(dtype).reshape(n, n);
        INDArray rhs = Nd4j.createFromArray(rhsFlat).castTo(dtype).reshape(n, 1);

        boolean previousReferenceDsp = InferenceSession.isDynamicShapePlanEnabled();
        INDArray expected;
        try {
            InferenceSession.setDynamicShapePlanEnabled(false);
            expected = Nd4j.linalg().triangularSolve(matrix, rhs, true, false).dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousReferenceDsp);
        }
        assertEquals(dtype, expected.dataType(), "native oracle output dtype");

        boolean previousLocalDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable a = sd.placeHolder("a", dtype, n, n);
            SDVariable b = sd.placeHolder("b", dtype, n, 1);
            sd.linalg().triangularSolve("out", a, b, true, false);
            sd.setOutputs("out");
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("a", matrix);
            inputs.put("b", rhs);
            String opName = sd.getVariableOutputOp("out").opName();
            String context = lane + ":triangular_solve:6x6,nonExact:" + dtype;
            INDArray out = lane.executeInLane(sd, () -> sd.output(inputs, "out").get("out"), context);
            assertBitExact(context, expected, out);

            DspHandle handle = sd.dsp();
            lane.assertEmittedInLane(handle, opName, DspDiagnostics.getJsonReport(), context);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousLocalDsp);
            restoreEnvironment.run();
        }
    }

    // ======================================================================
    // NVRTC/PTX
    // (JitGraphBackendCommon.cu's jitIsEinsumSlot/jitIsLinearSolveSlot branches, dispatching into
    // JitEinsumProgram.h/JitTriangularSolveProgram.h) and Triton (TritonIRBuilder.cpp's
    // isTritonMappable LINEAR_SOLVE branch plus its MATMUL/einsumContraction branch,
    // dispatching into TritonEinsumProgram.h/TritonTriangularSolveProgram.h via the
    // KernelSectionType::LINEAR_SOLVE section) reach real admission+emission for both rows
    // through the SAME kernelspec::emitEinsumTemplate/emitTriangularSolveTemplate every other
    // lane above instantiates.
    // Admission is forced purely via GraphExecutionMode (LaneUnderTest.NVRTC/PTX/TRITON, all
    // RanInLaneStrategy.FORCED_MODE_AUDIT), never a per-op name check, and proof reuses
    // LaneUnderTest.assertEmittedInLane -- the exact same per-op "wasCompiled":true audit-JSON
    // mechanism the CPU-MLIR tests above use, dispatched for FORCED_MODE_AUDIT lanes onto
    // assertCompiledInAnySegment (which additionally asserts the plan froze, replayed at least
    // once post-freeze, and no segment capture/replay failed) -- a strictly stronger proof than a
    // bare segmentCompiledBackend(i).contains(tag) substring check.
    //
    // einsum uses "ii->i" (1-operand diagonal extraction), not the 2-operand plain-GEMM case
    // above: EinsumContract::reducesToPlainGemm() routes a 2-operand GEMM-reducible row through
    // the shared emitOneMatmulGemm/jitIsMatmulSlot GEMM-then-general fallback on every lane,
    // while "ii->i" is the case EinsumContract never classifies as
    // GEMM-reducible, so it is the only equation that actually reaches
    // lowerTritonEinsum/jitGenerateEinsum's call sites on NVRTC/PTX/Triton.
    //
    // triangular_solve's dispatch on every one of these 3 lanes admits any valid row; this
    // reuses triangularSolveFlagMatrix()'s own 4 (lower,
    // adjoint) combinations, proven correct at the eager level by triangularSolveFlagMatrix above
    // and built through the shared contract on CPU-MLIR by
    // triangularSolveCpuMlirFlagMatrixBuildsThroughSharedContractBitExact -- the same data, same
    // shared template instantiation, driven through the 3 CUDA JIT lanes instead.
    //
    // Einsum's Triton/NVRTC-PTX probes (tritonProbeEinsum, jitProbeEinsum) admit FLOAT32/DOUBLE
    // only, so einsumForcedCudaLaneDtypeMatrix's dtype axis below is exactly those two -- every
    // native dtype the lane's own contract-derived gate admits, not merely every dtype native's
    // own (wider) DECLARE_TYPES mask supports; the integer lane for einsum is already proven on
    // CPU/native/CPU-MLIR by einsumTwoOperandContractionMatchesNativeInt32 and is correctly
    // declined, not silently skipped, by this same contract-derived gate on every CUDA JIT lane.
    //
    // triangular_solve's own TriangularSolveContract dtype gate (classifyTriangularSolveDtype,
    // TriangularSolveContract.cpp) is ALL_FLOATS, the same as native's own DECLARE_TYPES, so
    // triangularSolveForcedCudaLaneMatrix below sweeps FLOAT32/DOUBLE/HALF/BFLOAT16 -- HALF and
    // BFLOAT16 compute in floatAccumulatorOf(storage, WIDEN_HALF_BF16) == FLOAT32
    // (CarriedStageHooks.cpp's familyLaneTypes for FamilyTag<RowProgramKind::TRIANGULAR_SOLVE>),
    // carrying the running sum unrounded across the whole row and narrowing only once at
    // triangularSolveDivideGraph's storageRound store, exactly like the plain native CPU/CUDA
    // path below.
    // ======================================================================

    private static Stream<Arguments> einsumForcedCudaLaneDtypeMatrix() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : new LaneUnderTest[]{LaneUnderTest.NVRTC, LaneUnderTest.PTX, LaneUnderTest.TRITON}) {
            for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
                out.add(Arguments.of(lane, dtype));
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "lane={0} dtype={1}")
    @MethodSource("einsumForcedCudaLaneDtypeMatrix")
    @DisplayName("1-operand diagonal einsum (\"ii->i\") is admitted and built through the shared "
            + "EinsumContract template on the forced NVRTC/PTX/Triton lane, bit-exact against the "
            + "native reference")
    void einsumSingleOperandDiagonalMatchesNativeOnForcedCudaLane(LaneUnderTest lane, DataType dtype) {
        lane.requireRunnable();

        DspDiagnostics.enableCategories(DspDiagnostics.COMPILE | DspDiagnostics.BACKEND);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
        DspDiagnostics.clear();

        INDArray m = Nd4j.createFromArray(new float[]{1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f}).castTo(dtype).reshape(3, 3);
        INDArray expected = Nd4j.linalg().einsum(new INDArray[]{m}, "ii->i").dup();

        boolean previousLocalDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", dtype, 3, 3);
            sd.linalg().einsum("out", new SDVariable[]{x}, "ii->i");
            sd.setOutputs("out");
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", m.dup());
            String context = lane + ":einsum:ii->i:" + dtype;
            INDArray out = lane.executeInLane(sd, () -> sd.output(inputs, "out").get("out"), context);
            assertBitExact(context, expected, out);

            String opName = sd.getVariableOutputOp("out").opName();
            DspHandle handle = sd.dsp();
            lane.assertEmittedInLane(handle, opName, DspDiagnostics.getJsonReport(), context);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousLocalDsp);
            restoreEnvironment.run();
        }
    }

    private static Stream<Arguments> triangularSolveForcedCudaLaneMatrix() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : new LaneUnderTest[]{LaneUnderTest.NVRTC, LaneUnderTest.PTX, LaneUnderTest.TRITON}) {
            for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16}) {
                for (Arguments flagCase : triangularSolveFlagMatrix().toArray(Arguments[]::new)) {
                    Object[] flagArgs = flagCase.get();
                    out.add(Arguments.of(lane, dtype, flagArgs[0], flagArgs[1], flagArgs[2], flagArgs[3],
                            flagArgs[4]));
                }
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "lane={0} dtype={1} lower={2} adjoint={3}")
    @MethodSource("triangularSolveForcedCudaLaneMatrix")
    @DisplayName("triangular_solve lower/adjoint flag matrix is admitted and built through the "
            + "shared TriangularSolveContract on the forced NVRTC/PTX/Triton lane, bit-exact "
            + "against the native reference")
    void triangularSolveFlagMatrixMatchesNativeOnForcedCudaLane(LaneUnderTest lane, DataType dtype, boolean lower,
                                                                  boolean adjoint, float[] matrixFlat,
                                                                  float[] rhsFlat, float[] expectedFlat) {
        lane.requireRunnable();

        DspDiagnostics.enableCategories(DspDiagnostics.COMPILE | DspDiagnostics.BACKEND);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
        DspDiagnostics.clear();

        INDArray matrix = Nd4j.createFromArray(matrixFlat).castTo(dtype).reshape(2, 2);
        INDArray rhs = Nd4j.createFromArray(rhsFlat).castTo(dtype).reshape(2, 1);
        INDArray expected = Nd4j.linalg().triangularSolve(matrix, rhs, lower, adjoint).dup();

        boolean previousLocalDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable a = sd.placeHolder("a", dtype, 2, 2);
            SDVariable b = sd.placeHolder("b", dtype, 2, 1);
            sd.linalg().triangularSolve("out", a, b, lower, adjoint);
            sd.setOutputs("out");
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("a", matrix.dup());
            inputs.put("b", rhs.dup());
            String context = lane + ":triangular_solve:lower=" + lower + ",adjoint=" + adjoint + ":" + dtype;
            INDArray out = lane.executeInLane(sd, () -> sd.output(inputs, "out").get("out"), context);
            assertBitExact(context, expected, out);

            String opName = sd.getVariableOutputOp("out").opName();
            DspHandle handle = sd.dsp();
            lane.assertEmittedInLane(handle, opName, DspDiagnostics.getJsonReport(), context);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousLocalDsp);
            restoreEnvironment.run();
        }
    }

    @ParameterizedTest(name = "lane={0} dtype={1}")
    @MethodSource("triangularSolveForcedCudaLaneNonExactLowPrecisionMatrix")
    @DisplayName("triangular_solve 6x6 lower-triangular, non-exactly-representable HALF/BFLOAT16 "
            + "operands distinguish per-step storageRound from whole-row FP32 accumulation on the "
            + "forced NVRTC/PTX/Triton lane too: bit-exact against the plain native same-dtype oracle")
    void triangularSolveForcedCudaLaneSixBySixNonExactLowPrecisionBitExact(LaneUnderTest lane, DataType dtype,
                                                                             float[] matrixFlat, float[] rhsFlat) {
        lane.requireRunnable();

        DspDiagnostics.enableCategories(DspDiagnostics.COMPILE | DspDiagnostics.BACKEND);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
        DspDiagnostics.clear();

        final int n = 6;
        INDArray matrix = Nd4j.createFromArray(matrixFlat).castTo(dtype).reshape(n, n);
        INDArray rhs = Nd4j.createFromArray(rhsFlat).castTo(dtype).reshape(n, 1);

        boolean previousReferenceDsp = InferenceSession.isDynamicShapePlanEnabled();
        INDArray expected;
        try {
            InferenceSession.setDynamicShapePlanEnabled(false);
            expected = Nd4j.linalg().triangularSolve(matrix, rhs, true, false).dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousReferenceDsp);
        }
        assertEquals(dtype, expected.dataType(), "native oracle output dtype");

        boolean previousLocalDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable a = sd.placeHolder("a", dtype, n, n);
            SDVariable b = sd.placeHolder("b", dtype, n, 1);
            sd.linalg().triangularSolve("out", a, b, true, false);
            sd.setOutputs("out");
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("a", matrix);
            inputs.put("b", rhs);
            String opName = sd.getVariableOutputOp("out").opName();
            String context = lane + ":triangular_solve:6x6,nonExact:" + dtype;
            INDArray out = lane.executeInLane(sd, () -> sd.output(inputs, "out").get("out"), context);
            assertBitExact(context, expected, out);

            DspHandle handle = sd.dsp();
            lane.assertEmittedInLane(handle, opName, DspDiagnostics.getJsonReport(), context);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousLocalDsp);
            restoreEnvironment.run();
        }
    }

    /**
     * Strict bit-exact comparison (via {@code Double.doubleToLongBits}, so +/-0.0 and NaN
     * payloads are distinguished rather than merely compared for numeric equality), matching the
     * explicit "bit-exact" requirement for the forced-CUDA-lane matrices above.
     * Both cases exercised here (diagonal gather, and small integer-valued triangular systems)
     * involve no floating-point rounding at any step of either the native reference or the
     * shared template's own lowering, so an exact-bits comparison is the correct, not merely
     * convenient, check -- unlike the {@code 1e-4f}/{@code 1e-5f} tolerances used for the
     * hand-computed/eager comparisons elsewhere in this file.
     */
    private static void assertBitExact(String context, INDArray expected, INDArray actual) {
        INDArray e = expected.castTo(DataType.DOUBLE).dup('c');
        INDArray a = actual.castTo(DataType.DOUBLE).dup('c');
        assertEquals(e.length(), a.length(), context + ": length mismatch");
        double[] ed = e.data().asDouble();
        double[] ad = a.data().asDouble();
        for (int i = 0; i < ed.length; i++) {
            assertEquals(Double.doubleToLongBits(ed[i]), Double.doubleToLongBits(ad[i]),
                    context + ": element " + i + " expected=" + ed[i] + " actual=" + ad[i]
                            + " (bit-exact mismatch)");
        }
    }

    // ======================================================================
    // triangular_solve: native CPU/CUDA dispatch widening regression
    // (helpers/cpu/triangular_solve.cpp, helpers/cuda/triangular_solve.cu).
    // triangularSolveFunctor/adjointMatrix used to BUILD_SINGLE_SELECTOR over
    // SD_FLOAT_NATIVE (FLOAT32/DOUBLE/HALF), one dtype short of
    // DECLARE_TYPES(triangular_solve)'s own {ALL_FLOATS} descriptor, which also
    // admits BFLOAT16: a BFLOAT16 call fell through BUILD_SINGLE_SELECTOR with
    // no matching case. Both helpers now select over SD_FLOAT_TYPES (adds
    // BFLOAT16) and accumulate the forward/back-substitution running sum in
    // simdOps::AggregateType<T>::type (FLOAT for HALF/BFLOAT16 storage),
    // narrowing once at the final store. This is a plain eager/native check --
    // no DSP, no lane -- because the regression is in the artifact-native
    // helper dispatch itself. The compiled TriangularSolveContract path
    // (every CarriedStageHooks.h lane, including the forced NVRTC/PTX/Triton
    // lanes above) now admits HALF/BFLOAT16 too, with the matching
    // FLOAT32-accumulate/narrow-at-store contract
    // (triangularSolveForcedCudaLaneMatrix above).
    // ======================================================================

    private static Stream<Arguments> triangularSolveLowPrecisionMatrix() {
        List<Arguments> out = new ArrayList<>();
        for (DataType dtype : new DataType[]{DataType.HALF, DataType.BFLOAT16}) {
            for (Arguments flagCase : triangularSolveFlagMatrix().toArray(Arguments[]::new)) {
                Object[] flagArgs = flagCase.get();
                out.add(Arguments.of(dtype, flagArgs[0], flagArgs[1], flagArgs[2], flagArgs[3], flagArgs[4]));
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "dtype={0} lower={1} adjoint={2}")
    @MethodSource("triangularSolveLowPrecisionMatrix")
    @DisplayName("triangular_solve's native CPU/CUDA dispatch admits HALF and BFLOAT16 "
            + "(DECLARE_TYPES(triangular_solve)'s own {ALL_FLOATS} descriptor), bit-exact against "
            + "the same flag matrix's hand-computed reference")
    void triangularSolveFlagMatrixMatchesNativeAtLowPrecision(DataType dtype, boolean lower, boolean adjoint,
                                                                float[] matrixFlat, float[] rhsFlat,
                                                                float[] expectedFlat) {
        // triangularSolveFlagMatrix()'s own values (2, 0, 1, 4, 9, 11, 5, 3, 7) and every
        // intermediate forward/back-substitution product/quotient they produce are exactly
        // representable in both HALF (10-bit mantissa) and BFLOAT16 (7-bit mantissa), so the
        // low-precision run must reproduce expectedFlat exactly -- no tolerance needed. The
        // adjoint=true rows of triangularSolveFlagMatrix() exercise adjointMatrix's own
        // BUILD_SINGLE_SELECTOR at this dtype too (triangular_solve.cpp calls helpers::adjointMatrix
        // before the solve when useAdjoint is set).
        try (INDArray matrix = Nd4j.createFromArray(matrixFlat).castTo(dtype).reshape(2, 2);
             INDArray rhs = Nd4j.createFromArray(rhsFlat).castTo(dtype).reshape(2, 1);
             INDArray expected = Nd4j.createFromArray(expectedFlat).castTo(dtype).reshape(2, 1)) {
            INDArray actual = Nd4j.linalg().triangularSolve(matrix, rhs, lower, adjoint);
            try {
                String context = dtype + ":triangular_solve:lower=" + lower + ",adjoint=" + adjoint;
                assertEquals(dtype, actual.dataType(), context + ": output dtype");
                assertBitExact(context, expected, actual);
            } finally {
                actual.close();
            }
        }
    }
}
