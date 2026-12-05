/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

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
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGemmSwiglu;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedLayerNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LayerNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LogSoftMax;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormLinear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SkipRmsNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SoftMax;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * NVRTC/PTX parity for the normalization family (softmax, log_softmax, layer_norm with/without
 * bias, fused_layer_norm, rms_norm with/without gamma, skip_rms_norm 1- and 2-output) and the
 * contraction family (matmul plain/transposed/alpha-beta/batched/odd-tile/empty,
 * rms_norm_linear, fused_gemm_swiglu). Mirrors {@code JitStructuralLaneParityTest}'s pattern of
 * forcing the lane via {@code SameDiff.setGraphExecutionMode(...)} (NVRTC_JIT / PTX_JIT), checking
 * every call against native, then holding the op to the central registry's live coverage verdict
 * for its row ({@link LaneUnderTest#assertCoverageVerdict}): an EMIT row runs in the lane's
 * compiled body, a DECLINE row (for example a program whose REDUCE or CONTRACT the lane's tensor
 * table does not translate) runs native.
 *
 * <p>Unlike LAYOUT's pure data-movement/baked-constant kernels, NORM/CONTRACT involve a
 * floating-point reduction (softmax's max/sum, rms_norm's sum-of-squares, matmul's
 * K-contraction). A NORM row reproduces native's fold order, so its comparison against the native
 * reference is bit-exact (or within the row's own declared lane bound when the central catalog
 * declares one). A CONTRACT row (matmul, rms_norm_linear, fused_gemm_swiglu) is held to the
 * central {@link MatmulContractionBound}: a vendor dot's K order, which {@code MatmulContract.h}
 * leaves to the target for {@code TILED_DOT}, is the one declared special case.
 */
class JitNormContractLaneParityTest {

    enum ContractOp {
        SOFTMAX, LOG_SOFTMAX, LAYER_NORM, LAYER_NORM_NO_BIAS, FUSED_LAYER_NORM,
        RMS_NORM, RMS_NORM_NO_GAMMA, SKIP_RMS_NORM, SKIP_RMS_NORM_HIDDEN,
        SOFTMAX_WIDE, LAYER_NORM_WIDE, SKIP_RMS_NORM_HIDDEN_WIDE,
        MATMUL_PLAIN, MATMUL_TRANSPOSE_A, MATMUL_TRANSPOSE_B, MATMUL_ALPHA_BETA,
        MATMUL_BATCHED, MATMUL_ODD_SHAPE, MATMUL_EMPTY, RMS_NORM_LINEAR, FUSED_GEMM_SWIGLU
    }

    private static final double EPS = 1e-5;

    static Stream<Arguments> cases() {
        List<Arguments> result = new ArrayList<>();
        DataType[] types = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
        for (LaneUnderTest lane : new LaneUnderTest[]{LaneUnderTest.NVRTC, LaneUnderTest.PTX}) {
            for (DataType dtype : types) {
                for (ContractOp op : ContractOp.values()) {
                    result.add(Arguments.of(lane, dtype, op));
                }
            }
        }
        return result.stream();
    }

    private static INDArray operand(DataType dtype, long[] shape, long seed) {
        INDArray x = Nd4j.create(dtype, shape);
        long n = x.length();
        for (long i = 0; i < n; i++) {
            double v = ((i + seed) % 11) / 10.0 + 0.1;
            x.putScalar(i, v);
        }
        return x;
    }

    private static SameDiff buildGraph(DataType dtype, ContractOp op) {
        SameDiff sd = SameDiff.create();
        SDVariable out;
        SDVariable hidden = null;
        switch (op) {
            case SOFTMAX: {
                SDVariable x = sd.placeHolder("x", dtype, 4, 6);
                out = new SoftMax(sd, x, 1).outputVariable();
                break;
            }
            case LOG_SOFTMAX: {
                SDVariable x = sd.placeHolder("x", dtype, 4, 6);
                out = new LogSoftMax(sd, x, 1).outputVariable();
                break;
            }
            case LAYER_NORM: {
                SDVariable x = sd.placeHolder("x", dtype, 4, 6);
                SDVariable gain = sd.placeHolder("gain", dtype, 6);
                SDVariable bias = sd.placeHolder("bias", dtype, 6);
                out = new LayerNorm(sd, x, gain, bias, true, 1).outputVariable();
                break;
            }
            case LAYER_NORM_NO_BIAS: {
                SDVariable x = sd.placeHolder("x", dtype, 4, 6);
                SDVariable gain = sd.placeHolder("gain", dtype, 6);
                out = new LayerNorm(sd, x, gain, true, 1).outputVariable();
                break;
            }
            case FUSED_LAYER_NORM: {
                SDVariable x = sd.placeHolder("x", dtype, 4, 6);
                SDVariable gain = sd.placeHolder("gain", dtype, 6);
                SDVariable bias = sd.placeHolder("bias", dtype, 6);
                out = new FusedLayerNorm(sd, x, gain, bias, EPS).outputVariable();
                break;
            }
            case RMS_NORM: {
                SDVariable x = sd.placeHolder("x", dtype, 4, 6);
                SDVariable gamma = sd.placeHolder("gamma", dtype, 6);
                out = new RmsNorm(sd, x, gamma, EPS).outputVariable();
                break;
            }
            case RMS_NORM_NO_GAMMA: {
                SDVariable x = sd.placeHolder("x", dtype, 4, 6);
                out = new RmsNorm(sd, x, EPS).outputVariable();
                break;
            }
            case SKIP_RMS_NORM: {
                SDVariable x = sd.placeHolder("x", dtype, 4, 6);
                SDVariable skip = sd.placeHolder("skip", dtype, 4, 6);
                SDVariable gamma = sd.placeHolder("gamma", dtype, 6);
                SDVariable bias = sd.placeHolder("bias", dtype, 6);
                out = new SkipRmsNorm(sd, x, skip, gamma, bias, EPS).outputVariable();
                break;
            }
            case SKIP_RMS_NORM_HIDDEN: {
                SDVariable x = sd.placeHolder("x", dtype, 4, 6);
                SDVariable skip = sd.placeHolder("skip", dtype, 4, 6);
                SDVariable gamma = sd.placeHolder("gamma", dtype, 6);
                SDVariable bias = sd.placeHolder("bias", dtype, 6);
                SDVariable[] outs = new SkipRmsNorm(sd, x, skip, gamma, bias, EPS, 2).outputVariables();
                out = outs[0];
                hidden = outs[1];
                break;
            }
            case SOFTMAX_WIDE: {
                SDVariable x = sd.placeHolder("x", dtype, 3, 65);
                out = new SoftMax(sd, x, 1).outputVariable();
                break;
            }
            case LAYER_NORM_WIDE: {
                SDVariable x = sd.placeHolder("x", dtype, 3, 65);
                SDVariable gain = sd.placeHolder("gain", dtype, 65);
                SDVariable bias = sd.placeHolder("bias", dtype, 65);
                out = new LayerNorm(sd, x, gain, bias, true, 1).outputVariable();
                break;
            }
            case SKIP_RMS_NORM_HIDDEN_WIDE: {
                SDVariable x = sd.placeHolder("x", dtype, 3, 65);
                SDVariable skip = sd.placeHolder("skip", dtype, 3, 65);
                SDVariable gamma = sd.placeHolder("gamma", dtype, 65);
                SDVariable bias = sd.placeHolder("bias", dtype, 65);
                SDVariable[] outs = new SkipRmsNorm(sd, x, skip, gamma, bias, EPS, 2).outputVariables();
                out = outs[0];
                hidden = outs[1];
                break;
            }
            case MATMUL_PLAIN: {
                SDVariable a = sd.placeHolder("a", dtype, 4, 6);
                SDVariable b = sd.placeHolder("b", dtype, 6, 5);
                out = new Mmul(sd, a, b, 1.0, 0.0, false, false).outputVariable();
                break;
            }
            case MATMUL_TRANSPOSE_A: {
                SDVariable a = sd.placeHolder("a", dtype, 6, 4);
                SDVariable b = sd.placeHolder("b", dtype, 6, 5);
                out = new Mmul(sd, a, b, 1.0, 0.0, true, false).outputVariable();
                break;
            }
            case MATMUL_TRANSPOSE_B: {
                SDVariable a = sd.placeHolder("a", dtype, 4, 6);
                SDVariable b = sd.placeHolder("b", dtype, 5, 6);
                out = new Mmul(sd, a, b, 1.0, 0.0, false, true).outputVariable();
                break;
            }
            case MATMUL_ALPHA_BETA: {
                SDVariable a = sd.placeHolder("a", dtype, 4, 6);
                SDVariable b = sd.placeHolder("b", dtype, 6, 5);
                out = new Mmul(sd, a, b, 0.5, 0.25, false, false).outputVariable();
                break;
            }
            case MATMUL_BATCHED: {
                SDVariable a = sd.placeHolder("a", dtype, 3, 4, 6);
                SDVariable b = sd.placeHolder("b", dtype, 3, 6, 5);
                out = new Mmul(sd, a, b, 1.0, 0.0, false, false).outputVariable();
                break;
            }
            case MATMUL_ODD_SHAPE: {
                // Deliberately not a multiple of 16 on any axis, so no tile-aligned
                // specialization can serve it: the odd-tile edges must stay within tolerance
                // wherever the contraction runs.
                SDVariable a = sd.placeHolder("a", dtype, 5, 11);
                SDVariable b = sd.placeHolder("b", dtype, 11, 7);
                out = new Mmul(sd, a, b, 1.0, 0.0, false, false).outputVariable();
                break;
            }
            case MATMUL_EMPTY: {
                SDVariable a = sd.placeHolder("a", dtype, 0, 6);
                SDVariable b = sd.placeHolder("b", dtype, 6, 5);
                out = new Mmul(sd, a, b, 1.0, 0.0, false, false).outputVariable();
                break;
            }
            case RMS_NORM_LINEAR: {
                SDVariable x = sd.placeHolder("x", dtype, 4, 6);
                SDVariable gamma = sd.placeHolder("gamma", dtype, 6);
                SDVariable weights = sd.placeHolder("weights", dtype, 6, 5);
                out = new RmsNormLinear(sd, x, gamma, weights, EPS).outputVariable();
                break;
            }
            case FUSED_GEMM_SWIGLU: {
                SDVariable x = sd.placeHolder("x", dtype, 4, 6);
                SDVariable wGate = sd.placeHolder("wGate", dtype, 6, 5);
                SDVariable wUp = sd.placeHolder("wUp", dtype, 6, 5);
                out = new FusedGemmSwiglu(sd, x, wGate, wUp).outputVariable();
                break;
            }
            default:
                throw new IllegalStateException("Unhandled ContractOp " + op);
        }
        sd.updateVariableNameAndReference(out, "out");
        if (hidden != null) {
            sd.updateVariableNameAndReference(hidden, "hidden");
            sd.setOutputs("out", "hidden");
        } else {
            sd.setOutputs("out");
        }
        return sd;
    }

    private static Map<String, INDArray> feeds(DataType dtype, ContractOp op) {
        Map<String, INDArray> feed = new HashMap<>();
        switch (op) {
            case SOFTMAX:
            case LOG_SOFTMAX:
            case RMS_NORM_NO_GAMMA:
                feed.put("x", operand(dtype, new long[]{4, 6}, 1));
                break;
            case LAYER_NORM:
            case FUSED_LAYER_NORM:
                feed.put("x", operand(dtype, new long[]{4, 6}, 1));
                feed.put("gain", operand(dtype, new long[]{6}, 2));
                feed.put("bias", operand(dtype, new long[]{6}, 3));
                break;
            case LAYER_NORM_NO_BIAS:
                feed.put("x", operand(dtype, new long[]{4, 6}, 1));
                feed.put("gain", operand(dtype, new long[]{6}, 2));
                break;
            case RMS_NORM:
                feed.put("x", operand(dtype, new long[]{4, 6}, 1));
                feed.put("gamma", operand(dtype, new long[]{6}, 2));
                break;
            case SKIP_RMS_NORM:
            case SKIP_RMS_NORM_HIDDEN:
                feed.put("x", operand(dtype, new long[]{4, 6}, 1));
                feed.put("skip", operand(dtype, new long[]{4, 6}, 4));
                feed.put("gamma", operand(dtype, new long[]{6}, 2));
                feed.put("bias", operand(dtype, new long[]{6}, 3));
                break;
            case SOFTMAX_WIDE:
                feed.put("x", operand(dtype, new long[]{3, 65}, 1));
                break;
            case LAYER_NORM_WIDE:
                feed.put("x", operand(dtype, new long[]{3, 65}, 1));
                feed.put("gain", operand(dtype, new long[]{65}, 2));
                feed.put("bias", operand(dtype, new long[]{65}, 3));
                break;
            case SKIP_RMS_NORM_HIDDEN_WIDE:
                feed.put("x", operand(dtype, new long[]{3, 65}, 1));
                feed.put("skip", operand(dtype, new long[]{3, 65}, 4));
                feed.put("gamma", operand(dtype, new long[]{65}, 2));
                feed.put("bias", operand(dtype, new long[]{65}, 3));
                break;
            case MATMUL_PLAIN:
            case MATMUL_ALPHA_BETA:
                feed.put("a", operand(dtype, new long[]{4, 6}, 1));
                feed.put("b", operand(dtype, new long[]{6, 5}, 2));
                break;
            case MATMUL_TRANSPOSE_A:
                feed.put("a", operand(dtype, new long[]{6, 4}, 1));
                feed.put("b", operand(dtype, new long[]{6, 5}, 2));
                break;
            case MATMUL_TRANSPOSE_B:
                feed.put("a", operand(dtype, new long[]{4, 6}, 1));
                feed.put("b", operand(dtype, new long[]{5, 6}, 2));
                break;
            case MATMUL_BATCHED:
                feed.put("a", operand(dtype, new long[]{3, 4, 6}, 1));
                feed.put("b", operand(dtype, new long[]{3, 6, 5}, 2));
                break;
            case MATMUL_ODD_SHAPE:
                feed.put("a", operand(dtype, new long[]{5, 11}, 1));
                feed.put("b", operand(dtype, new long[]{11, 7}, 2));
                break;
            case MATMUL_EMPTY:
                feed.put("a", operand(dtype, new long[]{0, 6}, 1));
                feed.put("b", operand(dtype, new long[]{6, 5}, 2));
                break;
            case RMS_NORM_LINEAR:
                feed.put("x", operand(dtype, new long[]{4, 6}, 1));
                feed.put("gamma", operand(dtype, new long[]{6}, 2));
                feed.put("weights", operand(dtype, new long[]{6, 5}, 3));
                break;
            case FUSED_GEMM_SWIGLU:
                feed.put("x", operand(dtype, new long[]{4, 6}, 1));
                feed.put("wGate", operand(dtype, new long[]{6, 5}, 2));
                feed.put("wUp", operand(dtype, new long[]{6, 5}, 3));
                break;
            default:
                throw new IllegalStateException("Unhandled ContractOp " + op);
        }
        return feed;
    }

    private static boolean hasHidden(ContractOp op) {
        return op == ContractOp.SKIP_RMS_NORM_HIDDEN || op == ContractOp.SKIP_RMS_NORM_HIDDEN_WIDE;
    }

    /** Runs the graph eagerly (no DSP plan) as the native reference, and returns the real
     *  producing op's name read from the graph itself -- never a hand-guessed literal. */
    private static Object[] nativeReference(DataType dtype, ContractOp op) {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = buildGraph(dtype, op)) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            Map<String, INDArray> feed = feeds(dtype, op);
            Map<String, INDArray> outputs = hasHidden(op)
                    ? reference.output(feed, "out", "hidden")
                    : reference.output(feed, "out");
            INDArray expected = outputs.get("out").dup();
            INDArray expectedHidden = hasHidden(op) ? outputs.get("hidden").dup() : null;
            String opName = reference.getVariableOutputOp("out").opName();
            return new Object[]{expected, expectedHidden, opName};
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * {@code actual} against native's {@code expected} for {@code op}. A CONTRACT row is held to the
     * central {@link MatmulContractionBound} over the operands the graph was fed (a vendor dot's K order
     * is its declared special case); every other row is held to its own declared lane bound when the
     * catalog declares one and to bit equality otherwise.
     */
    private static void assertMatchesNative(LaneUnderTest lane, ContractOp op, DataType dtype, String opName,
                                            Map<String, INDArray> feed, INDArray expected, INDArray actual,
                                            String context) {
        assertEquals(expected.dataType(), actual.dataType(), context);
        assertArrayEquals(expected.shape(), actual.shape(), context);
        if (expected.isEmpty()) {
            assertTrue(actual.isEmpty(), context + ": expected empty output");
            return;
        }
        final double u = MatmulContractionBound.unitRoundoff(dtype);
        switch (op) {
            case MATMUL_PLAIN:
            case MATMUL_BATCHED:
            case MATMUL_ODD_SHAPE:
                MatmulContractionBound.assertWithin(context, expected, actual, MatmulContractionBound.tolerance(
                        feed.get("a"), feed.get("b"), false, false, false, 1.0, u));
                return;
            case MATMUL_TRANSPOSE_A:
                MatmulContractionBound.assertWithin(context, expected, actual, MatmulContractionBound.tolerance(
                        feed.get("a"), feed.get("b"), true, false, false, 1.0, u));
                return;
            case MATMUL_TRANSPOSE_B:
                MatmulContractionBound.assertWithin(context, expected, actual, MatmulContractionBound.tolerance(
                        feed.get("a"), feed.get("b"), false, true, false, 1.0, u));
                return;
            case MATMUL_ALPHA_BETA:
                // beta scales the output's prior content, which this graph leaves at zero.
                MatmulContractionBound.assertWithin(context, expected, actual, MatmulContractionBound.tolerance(
                        feed.get("a"), feed.get("b"), false, false, false, 0.5, u));
                return;
            case RMS_NORM_LINEAR:
                MatmulContractionBound.assertWithin(context, expected, actual,
                        MatmulContractionBound.rmsNormLinearBound(feed.get("x"), feed.get("gamma"),
                                feed.get("weights"), EPS, u));
                return;
            case FUSED_GEMM_SWIGLU:
                MatmulContractionBound.assertWithin(context, expected, actual,
                        MatmulContractionBound.swigluBound(feed.get("x"), feed.get("wGate"), feed.get("wUp"), u,
                                MatmulContractionBound.vendorExpUlp(lane, opName, dtype)));
                return;
            default:
                KernelCatalogComparison.assertLaneMatchesNative(lane, List.of(opName), context, expected, actual);
        }
    }

    @ParameterizedTest(name = "{0}-{2}-{1}")
    @MethodSource("cases")
    void jitNormContractLaneMatchesNative(LaneUnderTest lane, DataType dtype, ContractOp op) {
        lane.requireRunnable();
        Object[] reference = nativeReference(dtype, op);
        INDArray expected = (INDArray) reference[0];
        INDArray expectedHidden = (INDArray) reference[1];
        String opName = (String) reference[2];

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = buildGraph(dtype, op);
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> feed = feeds(dtype, op);
            Map<String, INDArray> outputs = hasHidden(op) ? sd.output(feed, "out", "hidden") : sd.output(feed, "out");
            INDArray actual = outputs.get("out");
            String context = lane + ":" + op + ":" + dtype;
            assertMatchesNative(lane, op, dtype, opName, feed, expected, actual, context);
            if (hasHidden(op)) {
                assertMatchesNative(lane, op, dtype, opName, feed, expectedHidden, outputs.get("hidden"),
                        context + ": hidden");
            }

            // Re-run BEFORE the lane-compilation audit: the plan only reaches
            // SHAPES_FROZEN/REPLAYING (frozenExecCount() > 0) after multiple
            // same-shape executions (NativeDynamicShapePlan.cpp's phaseResolve:
            // execCount<2 is WARMUP, never frozen), exactly like
            // NvrtcKernelExprLaneParityTest's own sibling check, which loops its
            // ITERATIONS=8 before ever reading frozenExecCount() -- never on the
            // first execution alone.
            for (int i = 0; i < 3; i++) {
                Map<String, INDArray> replayed = hasHidden(op) ? sd.output(feed, "out", "hidden") : sd.output(feed, "out");
                assertMatchesNative(lane, op, dtype, opName, feed, expected, replayed.get("out"),
                        context + ": replay iteration " + i);
                if (hasHidden(op)) {
                    assertMatchesNative(lane, op, dtype, opName, feed, expectedHidden, replayed.get("hidden"),
                            context + ": hidden replay iteration " + i);
                }
            }

            DspHandle handle = sd.dsp();
            // MATMUL_EMPTY's zero-sized output may be elided by DSP before slot
            // classification (the same way any other empty-output op is), so no per-op audit
            // entry exists to hold to a verdict for this one sub-case; correctness above is
            // still checked against native regardless.
            if (op != ContractOp.MATMUL_EMPTY) {
                String verdict = lane.coverageVerdict(opName, dtype);
                lane.assertCoverageVerdict(handle, opName, verdict, null, new ArrayList<>(),
                        DspDiagnostics.getJsonReport(), lane.coverageContext(context, opName, dtype, verdict));
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
