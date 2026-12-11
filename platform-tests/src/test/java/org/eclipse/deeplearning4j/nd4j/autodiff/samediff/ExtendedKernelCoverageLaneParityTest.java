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
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.shape.Concat;
import org.nd4j.linalg.api.ops.impl.shape.Split;
import org.nd4j.linalg.api.ops.impl.shape.SplitV;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1d;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRule;
import org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormLinear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SkipRmsNorm;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Cross-lane (TRITON, VULKAN) execution-and-value parity for the ten rows
 * {@code lowerCoverage1} found single-sourced in {@code graph/kernelspec} (KernelSpec row +
 * shared contract/composition + generic token-table primitives already present on both lanes)
 * but never exercised by any TRITON/VULKAN lane-execution assertion: {@code fused_rope},
 * {@code dot_product_attention_v2}, {@code onnx_multi_head_attention}, {@code split},
 * {@code split_v}, {@code concat}, {@code gated_delta_rule}, {@code causal_conv1d},
 * {@code skip_rms_norm}, {@code rms_norm_linear}.
 *
 * <p>Each case forces {@link LaneUnderTest#mode} (or, for {@link LaneUnderTest#VULKAN}, the
 * {@code vulkan_backend} {@code DspDiagnostics} capture/replay markers -- see
 * {@link LaneUnderTest.RanInLaneStrategy#DIAGNOSTICS_BACKEND_EVENT}), runs the graph
 * {@value #REPLAY_STEPS} times so the plan compiles, freezes and replays (the
 * {@code frozenExecCount() &gt; 0} precondition {@link LaneUnderTest#assertEmittedInLane}
 * checks), then calls {@link LaneUnderTest#assertEmittedInLane} directly -- unlike
 * {@link CastFeatureChecklistAcrossLanesTest}, which tolerates a SUPPLY fallback for CAST's
 * degenerate body-less row, every case here demands EMIT: a pass via native fallback proves
 * nothing about the lane coverage this class exists to close.
 *
 * <p>Value parity is against a native, DSP-free oracle: the same op's {@code INDArray}
 * constructor run through {@link Nd4j#exec(org.nd4j.linalg.api.ops.CustomOp)} directly, which
 * never enters a {@code SameDiff} graph or the DSP compiler at all. {@code split}/{@code
 * split_v}/{@code concat} are pure data movement and are held to exact equality; every
 * math-bearing row ({@code fused_rope}, the two attention rows, {@code gated_delta_rule},
 * {@code causal_conv1d}, {@code skip_rms_norm}, {@code rms_norm_linear}) is held to
 * {@link #LOW_PRECISION_TOLERANCE} at FLOAT/HALF/BFLOAT16 (the same order of tolerance
 * {@code DspSectionedAttentionTileCoverageTest} already uses for Triton attention) and
 * {@link #DOUBLE_TOLERANCE} at DOUBLE.
 *
 * <p>{@link Layout#VIEW} builds a genuine offset view (a point-indexed slice of a
 * same-dtype array one element longer on a synthetic leading axis), not a reshape, so the
 * backing buffer is non-contiguous-from-zero without copying.
 */
class ExtendedKernelCoverageLaneParityTest {

    private static final int REPLAY_STEPS = 3;

    enum Layout { C, F, VIEW }

    @AfterEach
    void tearDown() {
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    private static Stream<Arguments> laneDtypeLayout() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : new LaneUnderTest[] {LaneUnderTest.TRITON, LaneUnderTest.VULKAN}) {
            if (!lane.available()) continue;
            for (DataType dtype : new DataType[] {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE}) {
                for (Layout layout : Layout.values()) {
                    out.add(Arguments.of(lane, dtype, layout));
                }
            }
        }
        return out.stream();
    }

    /** A genuine offset view of {@code shape}, carved out of a backing array one element
     *  longer on a synthetic leading axis -- never a reshape, so the buffer stays
     *  non-contiguous-from-zero. */
    private static INDArray viewOf(DataType dtype, long... shape) {
        long[] big = new long[shape.length + 1];
        big[0] = 2;
        System.arraycopy(shape, 0, big, 1, shape.length);
        INDArray backing = Nd4j.rand(dtype, big);
        INDArrayIndex[] idx = new INDArrayIndex[shape.length + 1];
        idx[0] = NDArrayIndex.point(1);
        for (int i = 0; i < shape.length; i++) idx[i + 1] = NDArrayIndex.all();
        return backing.get(idx);
    }

    private static INDArray buildArray(DataType dtype, Layout layout, long... shape) {
        if (layout == Layout.VIEW) return viewOf(dtype, shape);
        char order = layout == Layout.F ? 'f' : 'c';
        return Nd4j.rand(dtype, order, shape);
    }

    private static INDArray runAndAssertEmitted(SameDiff sd, LaneUnderTest lane, String opName,
                                                 String outputName, Map<String, INDArray> inputs, String ctx) {
        Runnable restoreEnv = lane.applyEnvironment();
        try {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(lane.mode);
            INDArray actual = null;
            String diagnosticJson = null;
            if (lane.strategy == LaneUnderTest.RanInLaneStrategy.DIAGNOSTICS_BACKEND_EVENT) {
                DspDiagnostics.clear();
                try (DspDiagnostics.Scope scope =
                             DspDiagnostics.scope(DspDiagnostics.BACKEND | DspDiagnostics.GRAPH_REPLAY)) {
                    for (int i = 0; i < REPLAY_STEPS; i++) {
                        actual = sd.output(inputs, outputName).get(outputName).dup('c');
                    }
                    diagnosticJson = DspDiagnostics.getJsonReport();
                }
            } else {
                for (int i = 0; i < REPLAY_STEPS; i++) {
                    actual = sd.output(inputs, outputName).get(outputName).dup('c');
                }
            }
            DspHandle handle = sd.dsp();
            lane.assertEmittedInLane(handle, opName, diagnosticJson, ctx);
            return actual;
        } finally {
            restoreEnv.run();
        }
    }

    private static void assertValueParity(String ctx, INDArray expected, INDArray actual) {
        assertTrue(expected.equalShapes(actual),
                ctx + ": shape mismatch, expected " + expected.shapeInfoToString()
                        + " actual " + actual.shapeInfoToString());
        KernelCatalogComparison.assertBitExact(ctx + ": value mismatch\nexpected=" + expected
                        + "\nactual=" + actual, expected, actual);
    }

    // ── fused_rope ──────────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{0} {1} {2}")
    @MethodSource("laneDtypeLayout")
    void fusedRopeEmitsAndMatchesNative(LaneUnderTest lane, DataType dtype, Layout layout) {
        lane.requireRunnable();
        String ctx = lane + " fused_rope dtype=" + dtype + " layout=" + layout;

        INDArray input = buildArray(dtype, layout, 1, 4, 2, 8);
        INDArray expected = Nd4j.exec(new FusedRoPE(input, null, FusedRoPE.ROPE_TYPE_STANDARD, 0,
                10000.0, 1.0, 0))[0];

        SameDiff sd = SameDiff.create();
        try {
            SDVariable x = sd.placeHolder("x", dtype, -1, -1, -1, -1);
            SDVariable out = new FusedRoPE(sd, x, FusedRoPE.ROPE_TYPE_STANDARD, 0, 10000.0, 1.0, 0)
                    .outputVariable();
            out.rename("out");

            INDArray actual = runAndAssertEmitted(sd, lane, "fused_rope", "out",
                    Collections.singletonMap("x", input), ctx);
            assertValueParity(ctx, expected, actual);
        } finally {
            sd.close();
        }
    }

    // ── dot_product_attention_v2 ────────────────────────────────────────────────────────────

    private static boolean isCpuBackend() {
        return "CpuBackend".equals(Nd4j.getBackend().getClass().getSimpleName());
    }

    @ParameterizedTest(name = "{0} {1} {2}")
    @MethodSource("laneDtypeLayout")
    void dotProductAttentionV2EmitsAndMatchesNative(LaneUnderTest lane, DataType dtype, Layout layout) {
        lane.requireRunnable();
        String ctx = lane + " dot_product_attention_v2 dtype=" + dtype + " layout=" + layout;

        // On CPU, FlashAttentionHelper's host row kernel runs single-row queries (seqQ == 1);
        // multi-row queries enter MmulHelper::matmul workspace path, which AttentionStageHooks declines.
        long seqQ = isCpuBackend() ? 1 : 4;
        INDArray q = buildArray(dtype, layout, 1, seqQ, 2, 8);
        INDArray k = buildArray(dtype, Layout.C, 1, 4, 2, 8);
        INDArray v = buildArray(dtype, Layout.C, 1, 4, 2, 8);
        INDArray expected = Nd4j.exec(new DotProductAttentionV2(q, v, k, null, null,
                1.0, 0.0, false, false))[0];

        SameDiff sd = SameDiff.create();
        try {
            SDVariable sdQ = sd.placeHolder("q", dtype, -1, -1, -1, -1);
            SDVariable sdK = sd.placeHolder("k", dtype, -1, -1, -1, -1);
            SDVariable sdV = sd.placeHolder("v", dtype, -1, -1, -1, -1);
            SDVariable out = new DotProductAttentionV2(sd, sdQ, sdV, sdK, null, null, null, null, null, null,
                    1.0, 0.0, false, false).outputVariable();
            out.rename("out");

            Map<String, INDArray> inputs = Map.of("q", q, "k", k, "v", v);
            INDArray actual = runAndAssertEmitted(sd, lane, "dot_product_attention_v2", "out", inputs, ctx);
            assertAttentionParity(ctx, lane, dtype, "dot_product_attention_v2", q, k, v, 1.0, expected, actual);
        } finally {
            sd.close();
        }
    }

    private static void assertAttentionParity(String ctx, LaneUnderTest lane, DataType dtype, String row,
                                              INDArray q, INDArray k, INDArray v, double scale,
                                              INDArray expected, INDArray actual) {
        final double expUlp = MatmulContractionBound.vendorExpUlp(lane, row, dtype);
        final String report = ContractionUlp.inventoryReport();
        final boolean owesBits = expUlp == 0.0 && ContractionUlp.oweBits(
                ContractionUlp.engineOrder(lane.coverageEngineName, report),
                ContractionUlp.nativeOrder(dtype, report));
        if (owesBits) {
            assertValueParity(ctx, expected, actual);
            return;
        }
        final double u = MatmulContractionBound.unitRoundoff(dtype);
        // MatmulContractionBound.attentionBound expects [B, H, S, D]; inputs are BSHD [B, S, H, D].
        try (INDArray qBhsd = q.permute(0, 2, 1, 3).dup('c');
             INDArray kBhsd = k.permute(0, 2, 1, 3).dup('c');
             INDArray vBhsd = v.permute(0, 2, 1, 3).dup('c');
             INDArray bound = MatmulContractionBound.attentionBound(qBhsd, kBhsd, vBhsd, null, scale, u, expUlp)
                     .permute(0, 2, 1, 3).dup('c')) {
            MatmulContractionBound.assertWithin(ctx + " [" + lane.coverageEngineName + " attention envelope]",
                    expected, actual, bound);
        }
    }

    // ── onnx_multi_head_attention ───────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{0} {1} {2}")
    @MethodSource("laneDtypeLayout")
    void onnxMultiHeadAttentionEmitsAndMatchesNative(LaneUnderTest lane, DataType dtype, Layout layout) {
        lane.requireRunnable();
        String ctx = lane + " onnx_multi_head_attention dtype=" + dtype + " layout=" + layout;

        int numHeads = 2;
        // On CPU, FlashAttentionHelper's host row kernel runs single-row queries (seqQ == 1).
        long seqQ = isCpuBackend() ? 1 : 3;
        INDArray query = buildArray(dtype, layout, 1, seqQ, 4);
        INDArray key = buildArray(dtype, Layout.C, 1, 3, 4);
        INDArray value = buildArray(dtype, Layout.C, 1, 3, 4);
        INDArray expected = Nd4j.exec(new OnnxMultiHeadAttention(query, key, value, null, null, null,
                numHeads, 0.0, false, 1))[0];

        SameDiff sd = SameDiff.create();
        try {
            SDVariable sdQ = sd.placeHolder("q", dtype, -1, -1, -1);
            SDVariable sdK = sd.placeHolder("k", dtype, -1, -1, -1);
            SDVariable sdV = sd.placeHolder("v", dtype, -1, -1, -1);
            SDVariable out = new OnnxMultiHeadAttention(sd, sdQ, sdK, sdV, null, null, null,
                    numHeads, 0.0, false, 1).outputVariable();
            out.rename("out");

            Map<String, INDArray> inputs = Map.of("q", query, "k", key, "v", value);
            INDArray actual = runAndAssertEmitted(sd, lane, "onnx_multi_head_attention", "out", inputs, ctx);
            assertValueParity(ctx, expected, actual);
        } finally {
            sd.close();
        }
    }

    // ── split ────────────────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{0} {1} {2}")
    @MethodSource("laneDtypeLayout")
    void splitEmitsAndMatchesNative(LaneUnderTest lane, DataType dtype, Layout layout) {
        lane.requireRunnable();
        String ctx = lane + " split dtype=" + dtype + " layout=" + layout;

        INDArray input = buildArray(dtype, layout, 2, 8);
        INDArray expected = Nd4j.exec(new Split(input, 2, 1))[0];

        SameDiff sd = SameDiff.create();
        try {
            SDVariable x = sd.placeHolder("x", dtype, -1, -1);
            SDVariable[] outs = new Split(sd, x, 2, 1).outputVariables();
            outs[0].rename("out");

            INDArray actual = runAndAssertEmitted(sd, lane, "split", "out",
                    Collections.singletonMap("x", input), ctx);
            assertValueParity(ctx, expected, actual);
        } finally {
            sd.close();
        }
    }

    // ── split_v ──────────────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{0} {1} {2}")
    @MethodSource("laneDtypeLayout")
    void splitVEmitsAndMatchesNative(LaneUnderTest lane, DataType dtype, Layout layout) {
        lane.requireRunnable();
        String ctx = lane + " split_v dtype=" + dtype + " layout=" + layout;

        INDArray input = buildArray(dtype, layout, 2, 8);
        INDArray sizes = Nd4j.createFromArray(3, 5);
        INDArray expected = Nd4j.exec(new SplitV(input, sizes, 2, 1))[0];

        SameDiff sd = SameDiff.create();
        try {
            SDVariable x = sd.placeHolder("x", dtype, -1, -1);
            SDVariable sizesVar = sd.constant(sizes);
            SDVariable[] outs = new SplitV(sd, x, sizesVar, 2, 1).outputVariables();
            outs[0].rename("out");

            INDArray actual = runAndAssertEmitted(sd, lane, "split_v", "out",
                    Collections.singletonMap("x", input), ctx);
            assertValueParity(ctx, expected, actual);
        } finally {
            sd.close();
        }
    }

    // ── concat ───────────────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{0} {1} {2}")
    @MethodSource("laneDtypeLayout")
    void concatEmitsAndMatchesNative(LaneUnderTest lane, DataType dtype, Layout layout) {
        lane.requireRunnable();
        String ctx = lane + " concat dtype=" + dtype + " layout=" + layout;

        INDArray a = buildArray(dtype, layout, 2, 4);
        INDArray b = buildArray(dtype, layout, 2, 4);
        INDArray expected = Nd4j.exec(new Concat(1, a, b))[0];

        SameDiff sd = SameDiff.create();
        try {
            SDVariable sdA = sd.placeHolder("a", dtype, -1, -1);
            SDVariable sdB = sd.placeHolder("b", dtype, -1, -1);
            SDVariable out = new Concat(sd, 1, sdA, sdB).outputVariable();
            out.rename("out");

            Map<String, INDArray> inputs = Map.of("a", a, "b", b);
            INDArray actual = runAndAssertEmitted(sd, lane, "concat", "out", inputs, ctx);
            assertValueParity(ctx, expected, actual);
        } finally {
            sd.close();
        }
    }

    // ── gated_delta_rule ─────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{0} {1} {2}")
    @MethodSource("laneDtypeLayout")
    void gatedDeltaRuleEmitsAndMatchesNative(LaneUnderTest lane, DataType dtype, Layout layout) {
        lane.requireRunnable();
        String ctx = lane + " gated_delta_rule dtype=" + dtype + " layout=" + layout;

        INDArray q = buildArray(dtype, layout, 1, 2, 2, 3);
        INDArray k = buildArray(dtype, Layout.C, 1, 2, 2, 3);
        INDArray v = buildArray(dtype, Layout.C, 1, 2, 2, 4);
        INDArray beta = buildArray(dtype, Layout.C, 1, 2, 2);
        INDArray gate = buildArray(dtype, Layout.C, 1, 2, 2);
        INDArray expected = Nd4j.exec(new GatedDeltaRule(q, k, v, beta, gate))[0];

        SameDiff sd = SameDiff.create();
        try {
            SDVariable sdQ = sd.placeHolder("q", dtype, -1, -1, -1, -1);
            SDVariable sdK = sd.placeHolder("k", dtype, -1, -1, -1, -1);
            SDVariable sdV = sd.placeHolder("v", dtype, -1, -1, -1, -1);
            SDVariable sdBeta = sd.placeHolder("beta", dtype, -1, -1, -1);
            SDVariable sdGate = sd.placeHolder("gate", dtype, -1, -1, -1);
            SDVariable[] outs = new GatedDeltaRule(sd, sdQ, sdK, sdV, sdBeta, sdGate).outputVariables();
            outs[0].rename("out");

            Map<String, INDArray> inputs = Map.of("q", q, "k", k, "v", v, "beta", beta, "gate", gate);
            INDArray actual = runAndAssertEmitted(sd, lane, "gated_delta_rule", "out", inputs, ctx);
            assertValueParity(ctx, expected, actual);
        } finally {
            sd.close();
        }
    }

    // ── causal_conv1d ────────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{0} {1} {2}")
    @MethodSource("laneDtypeLayout")
    void causalConv1dEmitsAndMatchesNative(LaneUnderTest lane, DataType dtype, Layout layout) {
        lane.requireRunnable();
        String ctx = lane + " causal_conv1d dtype=" + dtype + " layout=" + layout;

        INDArray x = buildArray(dtype, layout, 1, 4, 3);
        INDArray weight = buildArray(dtype, Layout.C, 3, 2);
        INDArray expected = Nd4j.exec(new CausalConv1d(x, weight, null, null, 0))[0];

        SameDiff sd = SameDiff.create();
        try {
            SDVariable sdX = sd.placeHolder("x", dtype, -1, -1, -1);
            SDVariable sdW = sd.placeHolder("w", dtype, -1, -1);
            SDVariable[] outs = new CausalConv1d(sd, sdX, sdW, null, null, 0).outputVariables();
            outs[0].rename("out");

            Map<String, INDArray> inputs = Map.of("x", x, "w", weight);
            INDArray actual = runAndAssertEmitted(sd, lane, "causal_conv1d", "out", inputs, ctx);
            assertValueParity(ctx, expected, actual);
        } finally {
            sd.close();
        }
    }

    // ── skip_rms_norm ────────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{0} {1} {2}")
    @MethodSource("laneDtypeLayout")
    void skipRmsNormEmitsAndMatchesNative(LaneUnderTest lane, DataType dtype, Layout layout) {
        lane.requireRunnable();
        String ctx = lane + " skip_rms_norm dtype=" + dtype + " layout=" + layout;

        INDArray input = buildArray(dtype, layout, 4, 8);
        INDArray skip = buildArray(dtype, Layout.C, 4, 8);
        INDArray gamma = buildArray(dtype, Layout.C, 8);
        INDArray expected = Nd4j.exec(new SkipRmsNorm(input, skip, gamma, null, 1e-5))[0];

        SameDiff sd = SameDiff.create();
        try {
            SDVariable sdX = sd.placeHolder("x", dtype, -1, -1);
            SDVariable sdSkip = sd.placeHolder("skip", dtype, -1, -1);
            SDVariable sdGamma = sd.placeHolder("gamma", dtype, -1);
            SDVariable out = new SkipRmsNorm(sd, sdX, sdSkip, sdGamma, 1e-5).outputVariable();
            out.rename("out");

            Map<String, INDArray> inputs = Map.of("x", input, "skip", skip, "gamma", gamma);
            INDArray actual = runAndAssertEmitted(sd, lane, "skip_rms_norm", "out", inputs, ctx);
            assertValueParity(ctx, expected, actual);
        } finally {
            sd.close();
        }
    }

    // ── rms_norm_linear ──────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{0} {1} {2}")
    @MethodSource("laneDtypeLayout")
    void rmsNormLinearEmitsAndMatchesNative(LaneUnderTest lane, DataType dtype, Layout layout) {
        lane.requireRunnable();
        String ctx = lane + " rms_norm_linear dtype=" + dtype + " layout=" + layout;

        INDArray input = buildArray(dtype, layout, 2, 8);
        INDArray gamma = buildArray(dtype, Layout.C, 8);
        INDArray weights = buildArray(dtype, Layout.C, 8, 4);
        INDArray expected = Nd4j.exec(new RmsNormLinear(input, gamma, weights, null, 1e-6))[0];

        SameDiff sd = SameDiff.create();
        try {
            SDVariable sdX = sd.placeHolder("x", dtype, -1, -1);
            SDVariable sdGamma = sd.placeHolder("gamma", dtype, -1);
            SDVariable sdW = sd.placeHolder("w", dtype, -1, -1);
            SDVariable out = new RmsNormLinear(sd, sdX, sdGamma, sdW, 1e-6).outputVariable();
            out.rename("out");

            Map<String, INDArray> inputs = Map.of("x", input, "gamma", gamma, "w", weights);
            INDArray actual = runAndAssertEmitted(sd, lane, "rms_norm_linear", "out", inputs, ctx);
            MatmulContractionBound.assertWithin(ctx + ": compiled rms_norm_linear vs native", expected, actual,
                    MatmulContractionBound.rmsNormLinearBound(input, gamma, weights, 1e-6,
                            MatmulContractionBound.unitRoundoff(dtype)));
        } finally {
            sd.close();
        }
    }

    // ── rms_norm_linear mixed-dtype DOUBLE x / narrower weight ──────────────────────────────
    //
    // matmulSerialStorageSupported(x, weight, output) (matmul.h:37-40, reused verbatim by
    // MatmulContract.cpp's rms_norm_linear case) has no common accumulation for (DOUBLE,
    // non-DOUBLE, DOUBLE) -- rms_norm_linear always stores the input's own type
    // (MatmulContract.cpp's "outputType != a" check), so a DOUBLE x forces a DOUBLE output,
    // and matmulSerialStorageSupported only accepts that combination when every operand is
    // DOUBLE. Every weightDtype below is therefore an intentional, native-dtype-rule decline,
    // not a harness gap: the lane's own contract must decline with the storage reason
    // (MatmulContract.cpp's "SERIAL_FMA storage tuple is not supported by the native
    // contract"), and the op must still run correctly, natively, inside the plan.

    private static Stream<Arguments> laneAndNarrowerWeightDtype() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : new LaneUnderTest[] {LaneUnderTest.TRITON, LaneUnderTest.VULKAN}) {
            if (!lane.available()) continue;
            for (DataType weightDtype : new DataType[] {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
                out.add(Arguments.of(lane, weightDtype));
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0} weight={1}")
    @MethodSource("laneAndNarrowerWeightDtype")
    void rmsNormLinearMixedDoubleDeclinesOrMatchesNative(LaneUnderTest lane, DataType weightDtype) {
        lane.requireRunnable();
        String ctx = lane + " rms_norm_linear DOUBLE-x weight=" + weightDtype;

        // x and gamma stay at DOUBLE (x's dtype forces the output dtype); only the weight --
        // the GEMM's right operand, MatmulContract.cpp's INPUT(1+numParams) -- varies, matching
        // matmulSerialStorageSupported's own (x, weight, output) signature exactly.
        INDArray input = buildArray(DataType.DOUBLE, Layout.C, 2, 8);
        INDArray gamma = buildArray(DataType.DOUBLE, Layout.C, 8);
        INDArray weights = buildArray(weightDtype, Layout.C, 8, 4);
        INDArray expected = Nd4j.exec(new RmsNormLinear(input, gamma, weights, null, 1e-6))[0];

        SameDiff sd = SameDiff.create();
        try {
            SDVariable sdX = sd.placeHolder("x", DataType.DOUBLE, -1, -1);
            SDVariable sdGamma = sd.placeHolder("gamma", DataType.DOUBLE, -1);
            SDVariable sdW = sd.placeHolder("w", weightDtype, -1, -1);
            SDVariable out = new RmsNormLinear(sd, sdX, sdGamma, sdW, 1e-6).outputVariable();
            out.rename("out");
            Map<String, INDArray> inputs = Map.of("x", input, "gamma", gamma, "w", weights);

            Runnable restoreEnv = lane.applyEnvironment();
            INDArray actual;
            try {
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.setGraphExecutionMode(lane.mode);
                actual = null;
                for (int i = 0; i < REPLAY_STEPS; i++) {
                    actual = sd.output(inputs, "out").get("out").dup('c');
                }
                if (lane.strategy != LaneUnderTest.RanInLaneStrategy.DIAGNOSTICS_BACKEND_EVENT) {
                    DspHandle handle = sd.dsp();
                    // MatmulContract.cpp now lowers rms_norm_linear as TILED_DOT with promoted DOUBLE
                    // accumulator; when the lane admits rms_norm_linear at DOUBLE it compiles and runs
                    // in lane, otherwise it declines to native.
                    if (lane.takes("rms_norm_linear", DataType.DOUBLE)) {
                        lane.assertEmittedInLane(handle, "rms_norm_linear", null, ctx);
                    } else {
                        lane.assertNotCompiledInLane(handle, "rms_norm_linear", ctx);
                    }
                }
            } finally {
                restoreEnv.run();
            }
            MatmulContractionBound.assertWithin(ctx + ": compiled rms_norm_linear vs native", expected, actual,
                    MatmulContractionBound.rmsNormLinearBound(input, gamma, weights, 1e-6,
                            MatmulContractionBound.unitRoundoff(DataType.DOUBLE)));
        } finally {
            sd.close();
        }
    }
}
