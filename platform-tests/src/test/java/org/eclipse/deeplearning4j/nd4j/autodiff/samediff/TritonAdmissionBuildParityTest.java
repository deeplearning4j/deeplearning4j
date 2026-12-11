/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.api.ops.custom.TriangularSolve;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Im2colBp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.reduce3.EuclideanDistance;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ApplyAlibi;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FlashAttention;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0141 admission == build on the Triton lane. Admission and emission both read the one central
 * dispatch (RowDispatch) of each slot: the lane admits a slot exactly when it can translate every
 * primitive the dispatch composes, and the program it then builds is that same dispatch's.
 *
 * <p>Every case runs the graph through SameDiff with the DSP in forced TRITON mode and compares it with
 * the same graph run eagerly (DSP off), first call and post-freeze calls alike, then holds the op to its
 * verdict ({@link LaneUnderTest#assertCoverageVerdict}): an EMIT case proves the op compiled into a
 * Triton segment; a DECLINE case proves the plan froze and replayed with the op outside every Triton
 * kernel. Every in-contract case (triangular_solve, im2col_bp, FLOAT flash_attention, REDUCE3) takes
 * its verdict from the central coverage report rather than from this test, so it holds whether central
 * dispatch translates the row or leaves it native. A declined op is
 * followed by a mappable multiply, the
 * shape every production graph has: strict TRITON mode needs one Triton-mappable op per segment, and
 * the declined op then runs as a native ordered range inside it.</p>
 */
class TritonAdmissionBuildParityTest {
    private static final LaneUnderTest LANE = LaneUnderTest.TRITON;
    /** Calls after the plan seals; each must match eager. */
    private static final int POST_FREEZE_CALLS = 3;
    /** The coverage verdict {@link LaneUnderTest#assertCoverageVerdict} holds an out-of-contract op to. */
    private static final String DECLINE = "DECLINE";

    // ------------------------------------------------------------------
    // triangular_solve: held to the central coverage verdict for its row.
    // ------------------------------------------------------------------

    static Stream<Arguments> triangularSolveCases() {
        List<Arguments> cases = new ArrayList<>();
        for (DataType dtype : new DataType[] {DataType.FLOAT, DataType.DOUBLE}) {
            for (boolean lower : new boolean[] {true, false}) {
                for (boolean adjoint : new boolean[] {false, true}) {
                    for (boolean batched : new boolean[] {false, true}) {
                        cases.add(Arguments.of(dtype, lower, adjoint, batched));
                    }
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} lower={1} adjoint={2} batched={3}")
    @MethodSource("triangularSolveCases")
    void triangularSolveIsEmittedAndMatchesEager(DataType dtype, boolean lower, boolean adjoint, boolean batched) {
        long[] aShape = batched ? new long[] {2, 4, 4} : new long[] {4, 4};
        long[] bShape = batched ? new long[] {2, 4, 3} : new long[] {4, 3};
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("a", wellConditioned(dtype, aShape));
        feed.put("b", random(dtype, bShape, 11L));
        run("triangular_solve", LANE.coverageVerdict("triangular_solve", dtype), feed,
                sd -> new TriangularSolve(sd, sd.placeHolder("a", dtype, aShape), sd.placeHolder("b", dtype, bShape),
                        lower, adjoint).outputVariable(),
                "triangular_solve " + dtype + " lower=" + lower + " adjoint=" + adjoint + " batched=" + batched);
    }

    /** A HALF solve, held to the central coverage verdict for its row at HALF (the lane admits HALF on the CUDA
     *  artifact; where it declines, the call runs natively and must still match eager). */
    @ParameterizedTest(name = "adjoint={0}")
    @ValueSource(booleans = {false, true})
    void halfTriangularSolveIsHeldToItsVerdictAndMatchesEager(boolean adjoint) {
        long[] aShape = {2, 4, 4};
        long[] bShape = {2, 4, 3};
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("a", wellConditioned(DataType.HALF, aShape));
        feed.put("b", random(DataType.HALF, bShape, 13L));
        run("triangular_solve", LANE.coverageVerdict("triangular_solve", DataType.HALF), feed,
                sd -> new TriangularSolve(sd, sd.placeHolder("a", DataType.HALF, aShape),
                        sd.placeHolder("b", DataType.HALF, bShape), true, adjoint).outputVariable().mul(2.0),
                "triangular_solve HALF adjoint=" + adjoint);
    }

    // ------------------------------------------------------------------
    // im2col_bp: the COL2IM ConvolutionContract over a rank-4 image and rank-6 columns.
    // ------------------------------------------------------------------

    static Stream<Arguments> im2colBpCases() {
        return Stream.of(
                // image extent, stride, padding mode: 5x5 VALID stride 1 and 6x6 SAME stride 2 both give 3x3 columns.
                Arguments.of(5L, 1L, PaddingMode.VALID),
                Arguments.of(6L, 2L, PaddingMode.SAME));
    }

    @ParameterizedTest(name = "image={0} stride={1} {2}")
    @MethodSource("im2colBpCases")
    void im2colBpIsEmittedAndMatchesEager(long extent, long stride, PaddingMode mode) {
        long[] imageShape = {1, 2, extent, extent};
        long[] columnShape = {1, 2, 3, 3, 3, 3};
        Conv2DConfig config = Conv2DConfig.builder().kH(3).kW(3).sH(stride).sW(stride).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(mode).build();
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("image", random(DataType.FLOAT, imageShape, 17L));
        feed.put("columns", random(DataType.FLOAT, columnShape, 19L));
        run("im2col_bp", LANE.coverageVerdict("im2col_bp", DataType.FLOAT), feed,
                sd -> new Im2colBp(sd, sd.placeHolder("image", DataType.FLOAT, imageShape),
                        sd.placeHolder("columns", DataType.FLOAT, columnShape), config).outputVariable(),
                "im2col_bp image=" + extent + " stride=" + stride + " " + mode);
    }

    // ------------------------------------------------------------------
    // Attention: the central attention dispatch decides admission and emission alike.
    // ------------------------------------------------------------------

    private static final long[] ATTENTION_SHAPE = {1, 8, 4, 16};
    private static final long[] CPU_SINGLE_ROW_ATTENTION_SHAPE = {1, 1, 4, 16};

    /** BSHD FLOAT flash attention, held to the central coverage verdict for its row. */
    @Test
    void floatFlashAttentionIsEmittedAndMatchesEager() {
        // ATTENTION on a device lane folds in native's block-tree order (ADR-0141): bit equality, no tolerance.
        // On CPU, FlashAttentionHelper uses MmulHelper::matmul for multi-row queries; the host row kernel runs
        // single-row queries (seqLen == 1), which matches the central census sample.
        long[] shape = Nd4j.getEnvironment().isCPU() ? CPU_SINGLE_ROW_ATTENTION_SHAPE : ATTENTION_SHAPE;
        String verdict;
        if (Nd4j.getEnvironment().isCPU()) {
            try (SameDiff probe = SameDiff.create()) {
                SDVariable out = flashAttention(probe, DataType.FLOAT, shape);
                CustomOp op = (CustomOp) probe.getVariableOutputOp(out.name());
                KernelSpecContract.RowCall call = new KernelSpecContract.RowCall(
                        new DataType[]{DataType.FLOAT, DataType.FLOAT, DataType.FLOAT},
                        new long[][]{shape, shape, shape},
                        new long[3][],
                        op.tArgs() != null ? op.tArgs() : new double[0],
                        op.iArgs() != null ? op.iArgs() : new long[0],
                        new DataType[]{DataType.FLOAT});
                verdict = LANE.coverageOfCall("flash_attention", call).getVerdict();
            }
        } else {
            verdict = LANE.coverageVerdict("flash_attention", DataType.FLOAT);
        }
        run("flash_attention", verdict,
                attentionFeed(DataType.FLOAT, shape),
                sd -> flashAttention(sd, DataType.FLOAT, shape), "flash_attention FLOAT");
    }

    /** DOUBLE flash attention, held to the central coverage verdict for its row at DOUBLE. */
    @Test
    void doubleFlashAttentionIsHeldToItsVerdictAndMatchesEager() {
        run("flash_attention", LANE.coverageVerdict("flash_attention", DataType.DOUBLE), attentionFeed(DataType.DOUBLE),
                sd -> flashAttention(sd, DataType.DOUBLE).mul(2.0), "flash_attention DOUBLE");
    }

    /** apply_alibi FLOAT, held to the central coverage verdict for its row. */
    @Test
    void applyAlibiIsHeldToItsVerdictAndMatchesEager() {
        long[] scoresShape = {1, 4, 6, 6};
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("scores", random(DataType.FLOAT, scoresShape, 23L));
        run("apply_alibi", LANE.coverageVerdict("apply_alibi", DataType.FLOAT), feed,
                sd -> new ApplyAlibi(sd, sd.placeHolder("scores", DataType.FLOAT, scoresShape), 4).outputVariable()
                        .mul(2.0),
                "apply_alibi FLOAT");
    }

    // ------------------------------------------------------------------
    // REDUCE3: two coequal data streams. Central dispatch decides whether the
    // lane translates the row or leaves it native; output matches eager either way.
    // ------------------------------------------------------------------

    @Test
    void reduce3IsEmittedAndMatchesEager() {
        long[] shape = {4, 37};
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("x", random(DataType.FLOAT, shape, 29L));
        feed.put("y", random(DataType.FLOAT, shape, 31L));
        // The native identity the compile audit reports for reduce3/EuclideanDistance, held to the
        // central coverage verdict for that row.
        run("euclidean", LANE.coverageVerdict("reduce3/EuclideanDistance", DataType.FLOAT), feed,
                sd -> new EuclideanDistance(sd, sd.placeHolder("x", DataType.FLOAT, shape),
                        sd.placeHolder("y", DataType.FLOAT, shape), new long[] {1}).outputVariable(),
                "reduce3/EuclideanDistance FLOAT");
    }

    // ------------------------------------------------------------------
    // Harness.
    // ------------------------------------------------------------------

    /**
     * Runs {@code graph}'s output over {@code feed} eagerly, then with the DSP in forced TRITON mode, and
     * compares every DSP call with eager: bit for bit, or within the bound the central catalog declares for the
     * row on the Triton engine. Then holds {@code opName} to {@code verdict} (EMIT or DECLINE).
     */
    private static void run(String opName, String verdict, Map<String, INDArray> feed,
                            Function<SameDiff, SDVariable> graph, String context) {
        LANE.requireRunnable();
        assumeTrue(NativeOpsHolder.getInstance().getDeviceNativeOps().isTritonAvailable(),
                "Requires lane TRITON: the CUDA backend reports Triton unavailable");
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = () -> { };
        INDArray expected = null;
        try {
            InferenceSession.setDynamicShapePlanEnabled(false);
            try (SameDiff eager = SameDiff.create()) {
                String out = graph.apply(eager).name();
                expected = eager.output(feed, out).get(out).dup('c');
            }

            InferenceSession.setDynamicShapePlanEnabled(true);
            restoreEnvironment = LANE.applyEnvironment();
            try (SameDiff sd = SameDiff.create();
                 DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                         DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT)) {
                DspDiagnostics.clear();
                DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
                String out = graph.apply(sd).name();
                sd.setGraphExecutionMode(LANE.mode);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                for (int call = 0; call <= POST_FREEZE_CALLS; call++) {
                    INDArray actual = sd.output(feed, out).get(out);
                    KernelCatalogComparison.assertLaneMatchesNative(LANE, List.of(opName), context + " call " + call,
                            expected, actual);
                }
                DspHandle handle = sd.dsp();
                LANE.assertCoverageVerdict(handle, opName, verdict, null, new ArrayList<>(),
                        DspDiagnostics.getJsonReport(), context + " (verdict " + verdict + ")");
            }
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            if (expected != null) expected.close();
            feed.values().forEach(INDArray::close);
        }
    }

    private static SDVariable flashAttention(SameDiff sd, DataType dtype) {
        return flashAttention(sd, dtype, ATTENTION_SHAPE);
    }

    private static SDVariable flashAttention(SameDiff sd, DataType dtype, long[] shape) {
        SDVariable q = sd.placeHolder("q", dtype, shape);
        SDVariable k = sd.placeHolder("k", dtype, shape);
        SDVariable v = sd.placeHolder("v", dtype, shape);
        int heads = (int) shape[2];
        return new FlashAttention(sd, q, k, v, 0.25, true, heads, heads).outputVariable();
    }

    private static Map<String, INDArray> attentionFeed(DataType dtype) {
        return attentionFeed(dtype, ATTENTION_SHAPE);
    }

    private static Map<String, INDArray> attentionFeed(DataType dtype, long[] shape) {
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("q", random(dtype, shape, 3L));
        feed.put("k", random(dtype, shape, 5L));
        feed.put("v", random(dtype, shape, 7L));
        return feed;
    }

    private static INDArray random(DataType dtype, long[] shape, long seed) {
        Nd4j.getRandom().setSeed(seed);
        return inType(Nd4j.randn(DataType.DOUBLE, shape), dtype);
    }

    /** {@code values} in {@code dtype}; a converted copy replaces (and closes) the DOUBLE original. */
    private static INDArray inType(INDArray values, DataType dtype) {
        INDArray converted = values.castTo(dtype);
        if (converted != values) values.close();
        return converted;
    }

    /**
     * A matrix (batch) whose diagonal dominates both triangles, so every substitution divides by a
     * diagonal near the matrix size whichever triangle the solve reads.
     */
    private static INDArray wellConditioned(DataType dtype, long[] shape) {
        int rank = shape.length;
        long n = shape[rank - 1];
        long batches = rank == 3 ? shape[0] : 1;
        Nd4j.getRandom().setSeed(37L);
        INDArray values = Nd4j.randn(DataType.DOUBLE, shape).muli(0.25);
        for (long b = 0; b < batches; b++) {
            for (long i = 0; i < n; i++) {
                long[] at = rank == 3 ? new long[] {b, i, i} : new long[] {i, i};
                values.putScalar(at, values.getDouble(at) + n);
            }
        }
        return inType(values, dtype);
    }
}
