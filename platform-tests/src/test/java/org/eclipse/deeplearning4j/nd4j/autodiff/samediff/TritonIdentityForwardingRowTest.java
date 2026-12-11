/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastTo;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0141 M4/M5: an IDENTITY-category row (assign, identity, broadcast_to) forwards the
 * input named by {@code kernelspec::metaForwardedInput(row)} -- the INPUT ordinal its body
 * returns, or input 0 for a body-less row -- rather than a per-op-name ternary scattered
 * through the Triton IR builder. broadcast_to's un-forwarded second input is shape metadata,
 * not a per-lane operand, and must never be read as one by the pure-pointwise classifier,
 * the sectioned preloader's generic skip list, or either section epilogue (matmul,
 * normalization).
 *
 * <p>Each case fuses a mis-forward-prone chain -- {@code broadcast_to -> assign -> identity}
 * -- into a single Triton section: standalone, after a real (non-no-op) shape broadcast,
 * after a matmul, and after rms_norm. {@code assign}'s target operand (input 0, never
 * forwarded when the row is read correctly) is filled with a sentinel value so that
 * forwarding the wrong input produces a visibly wrong result instead of a coincidental
 * match. Every case asserts the Triton output keeps native's raw bits and that broadcast_to,
 * assign and identity each carry a real Triton-compiled audit entry in the fused section --
 * proof the slot came from the row, not a name branch that happens to still exist.</p>
 */
@Tag("dsp")
class TritonIdentityForwardingRowTest {
    private static final int ROWS = 4;
    private static final int COLS = 6;
    private static final int TRITON_STEPS = 6;
    private static final double SENTINEL = -999.0;

    enum ChainKind { POINTWISE_NOOP_BROADCAST, POINTWISE_REAL_BROADCAST, MATMUL_EPILOGUE, NORM_EPILOGUE }

    static Stream<Arguments> chains() {
        return Stream.of(ChainKind.values()).map(Arguments::of);
    }

    @ParameterizedTest
    @MethodSource("chains")
    void identityForwardingKeepsNativeRawBits(ChainKind kind) {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton graph compilation is not available");
        Map<String, INDArray> placeholders = placeholders(kind);
        Environment environment = Nd4j.getEnvironment();
        boolean helpersBefore = environment.helpersAllowed();
        boolean compileAllBefore = environment.tritonCompileAll();
        String includeTypesBefore = environment.tritonIncludeTypes();
        boolean sectionFusionBefore = environment.tritonSectionFusion();
        INDArray reference = null;
        try {
            environment.allowHelpers(false);
            try (SameDiff nativeGraph = graph(kind)) {
                nativeGraph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
                reference = nativeGraph.output(placeholders, "out").get("out").dup();
            }

            environment.setTritonCompileAll(true);
            environment.setTritonIncludeTypes("MATMUL,NORMALIZATION,REDUCTION,ELEMENTWISE,IDENTITY");
            environment.setTritonSectionFusion(true);
            try (SameDiff tritonGraph = graph(kind)) {
                tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    INDArray actual = tritonGraph.output(placeholders, "out").get("out");
                    assertRawBitsEqual(reference, actual, kind + " TRITON step " + step);
                }
                String context = kind + " TRITON identity-forwarding";
                DspPlanAssertions.assertOpPresentInPlan(tritonGraph, "broadcast_to", context);
                DspPlanAssertions.assertOpPresentInPlan(tritonGraph, "assign", context);
                DspPlanAssertions.assertOpPresentInPlan(tritonGraph, "identity", context);
                if (kind == ChainKind.MATMUL_EPILOGUE) {
                    DspPlanAssertions.assertOpPresentInPlan(tritonGraph, "matmul", context);
                }
                if (kind == ChainKind.NORM_EPILOGUE) {
                    DspPlanAssertions.assertOpPresentInPlan(tritonGraph, "rms_norm", context);
                }
                String expectedTritonBackend = Nd4j.getEnvironment().isCPU() ? "Triton CPU" : "Triton GPU";
                DspPlanAssertions.assertAllSegmentsCompiledWith(tritonGraph, expectedTritonBackend, context);
                DspPlanAssertions.assertPhaseReached(tritonGraph, PlanPhase.SHAPES_FROZEN,
                        context + " after " + TRITON_STEPS + " steps");
                DspPlanAssertions.assertNoPhaseContractViolations(tritonGraph, context);
            }
        } finally {
            environment.allowHelpers(helpersBefore);
            environment.setTritonCompileAll(compileAllBefore);
            environment.setTritonIncludeTypes(includeTypesBefore);
            environment.setTritonSectionFusion(sectionFusionBefore);
            if (reference != null) reference.close();
            for (INDArray array : placeholders.values()) array.close();
        }
    }

    /** Every mismatching element, so the pattern (lane, row, column) shows which projection is wrong. */
    private static void assertRawBitsEqual(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": output type");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": output shape");
        StringBuilder mismatches = new StringBuilder();
        int count = 0;
        for (int i = 0; i < expected.length(); i++) {
            long expectedBits = Double.doubleToRawLongBits(expected.getDouble(i));
            long actualBits = Double.doubleToRawLongBits(actual.getDouble(i));
            if (expectedBits != actualBits) {
                if (count < 12) {
                    mismatches.append(" [").append(i).append("] native=").append(expected.getDouble(i))
                            .append(" triton=").append(actual.getDouble(i));
                }
                count++;
            }
        }
        assertEquals(0, count, context + ": " + count + "/" + expected.length() + " elements differ:" + mismatches);
    }

    /** Deterministic, index-varying values -- never uniform, so a stride/broadcast bug cannot hide. */
    private static INDArray varied(long[] shape, double scale, double offset) {
        long length = 1;
        for (long d : shape) length *= d;
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) {
            values[i] = offset + scale * (((i * 7 + 3) % 11) - 5);
        }
        return Nd4j.createFromArray(values).castTo(DataType.FLOAT).reshape(shape);
    }

    private static INDArray sentinel(long[] shape) {
        long length = 1;
        for (long d : shape) length *= d;
        double[] values = new double[(int) length];
        java.util.Arrays.fill(values, SENTINEL);
        return Nd4j.createFromArray(values).castTo(DataType.FLOAT).reshape(shape);
    }

    private static Map<String, INDArray> placeholders(ChainKind kind) {
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        switch (kind) {
            case POINTWISE_NOOP_BROADCAST:
                placeholders.put("x", varied(new long[]{ROWS, COLS}, 0.125, 1.0));
                placeholders.put("bias", varied(new long[]{ROWS, COLS}, 0.25, -0.5));
                break;
            case POINTWISE_REAL_BROADCAST:
                placeholders.put("x", varied(new long[]{1, COLS}, 0.125, 1.0));
                placeholders.put("bias", varied(new long[]{ROWS, COLS}, 0.25, -0.5));
                break;
            case MATMUL_EPILOGUE:
                placeholders.put("a", varied(new long[]{ROWS, COLS}, 0.1, 0.5));
                placeholders.put("b", varied(new long[]{COLS, ROWS}, 0.1, -0.5));
                break;
            case NORM_EPILOGUE:
                placeholders.put("input", varied(new long[]{ROWS, COLS}, 0.2, 0.3));
                placeholders.put("gamma", varied(new long[]{COLS}, 0.05, 1.0));
                break;
            default:
                throw new IllegalArgumentException(kind.toString());
        }
        return placeholders;
    }

    /**
     * Builds {@code broadcast_to(producer) -> assign(sentinelTarget, <-) -> identity(-) [-> epilogue]}
     * so that forwarding broadcast_to's input 0 (not its shape vector) and assign's input 1 (not its
     * shape-authority target) through the Triton section is the only way to reproduce the native value.
     */
    private static SameDiff graph(ChainKind kind) {
        SameDiff sd = SameDiff.create();
        switch (kind) {
            case POINTWISE_NOOP_BROADCAST: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, ROWS, COLS);
                SDVariable bias = sd.placeHolder("bias", DataType.FLOAT, ROWS, COLS);
                SDVariable shape = sd.constant("shape", Nd4j.createFromArray(new long[]{ROWS, COLS}));
                SDVariable bc = new BroadcastTo(sd, x, shape).outputVariable();
                SDVariable target = sd.constant("target", sentinel(new long[]{ROWS, COLS}));
                SDVariable assigned = sd.assign("assigned", target, bc);
                SDVariable identity = sd.identity("identity", assigned);
                identity.add("out", bias);
                return sd;
            }
            case POINTWISE_REAL_BROADCAST: {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, COLS);
                SDVariable bias = sd.placeHolder("bias", DataType.FLOAT, ROWS, COLS);
                SDVariable shape = sd.constant("shape", Nd4j.createFromArray(new long[]{ROWS, COLS}));
                SDVariable bc = new BroadcastTo(sd, x, shape).outputVariable();
                SDVariable target = sd.constant("target", sentinel(new long[]{ROWS, COLS}));
                SDVariable assigned = sd.assign("assigned", target, bc);
                SDVariable identity = sd.identity("identity", assigned);
                identity.add("out", bias);
                return sd;
            }
            case MATMUL_EPILOGUE: {
                SDVariable a = sd.placeHolder("a", DataType.FLOAT, ROWS, COLS);
                SDVariable b = sd.placeHolder("b", DataType.FLOAT, COLS, ROWS);
                SDVariable mm = sd.mmul("mm", a, b);
                SDVariable shape = sd.constant("shape", Nd4j.createFromArray(new long[]{ROWS, ROWS}));
                SDVariable bc = new BroadcastTo(sd, mm, shape).outputVariable();
                SDVariable target = sd.constant("target", sentinel(new long[]{ROWS, ROWS}));
                SDVariable assigned = sd.assign("assigned", target, bc);
                sd.identity("out", assigned);
                return sd;
            }
            case NORM_EPILOGUE: {
                SDVariable input = sd.placeHolder("input", DataType.FLOAT, ROWS, COLS);
                SDVariable gamma = sd.placeHolder("gamma", DataType.FLOAT, COLS);
                SDVariable rms = sd.nn.rmsNorm("rms_norm", input, gamma, 1e-6);
                SDVariable shape = sd.constant("shape", Nd4j.createFromArray(new long[]{ROWS, COLS}));
                SDVariable bc = new BroadcastTo(sd, rms, shape).outputVariable();
                SDVariable target = sd.constant("target", sentinel(new long[]{ROWS, COLS}));
                SDVariable assigned = sd.assign("assigned", target, bc);
                sd.identity("out", assigned);
                return sd;
            }
            default:
                throw new IllegalArgumentException(kind.toString());
        }
    }
}
