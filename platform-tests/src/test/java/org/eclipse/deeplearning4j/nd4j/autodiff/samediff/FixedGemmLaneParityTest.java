/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The fixed-GEMM rows ({@code vlm_vision_projection}, {@code column_parallel_linear}, {@code row_parallel_linear})
 * are native {@code MmulHelper::mmul(A, B, C, 1, 0)}: the op reads no transpose, scaling or arithmetic argument, its
 * weight is one rank-2 {@code [K, N]} matrix, and every leading dimension of the input batches against it,
 * {@code [.., K] x [K, N] -> [.., N]} (a vector input gives a vector). Two properties hold on every lane the live
 * census says takes the row:
 * <ul>
 *   <li>each input rank the op accepts runs through the lane and matches native bit for bit: ranks 1, 2 and 3 for the
 *       parallel linears, ranks 2 and 3 for {@code vlm_vision_projection}, whose shape function requires an input of
 *       rank >= 2;</li>
 *   <li>integer and float arguments do not reach the lane's program: a generic matmul decodes iArgs 0..2 as the
 *       transposes of A, B and the output and tArgs 0..1 as alpha and beta, and the lane must compute the plain
 *       product native computes. The extra-argument forms use square operands, so a generic decoding is a valid
 *       product and a different one rather than a shape mismatch.</li>
 * </ul>
 * Every operand element is -2, -1, 1 or 2, so each product and partial sum is an integer of magnitude at most 32,
 * exact in every dtype under test: the lane's accumulation order cannot change a bit, and an exact cancellation is
 * always +0 (no product is a signed zero). The comparison is therefore bit-exact rather than bounded. A lane that does
 * not take the row at a dtype (a decline, a native supply or no census cell) runs the native op, which carries no lane
 * assertion, so the cases are the census's admitted cells and nothing else.
 */
class FixedGemmLaneParityTest {
    private static final List<String> ROWS =
            Arrays.asList("vlm_vision_projection", "column_parallel_linear", "row_parallel_linear");
    private static final List<DataType> DTYPES =
            Arrays.asList(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16);
    /** The decoding of an argument is independent of the dtype: one wide and one narrow float cover it. */
    private static final List<DataType> ARGUMENT_DTYPES = Arrays.asList(DataType.FLOAT, DataType.HALF);
    private static final int[] ELEMENT_VALUES = {-2, -1, 1, 2};

    /** The contraction depth: |sum| <= 4 * K = 32. */
    private static final long K = 8;
    /** Matrix rows and output width of the plain forms: unequal to K and to each other, so no axis can be exchanged. */
    private static final long PLAIN_ROWS = 4;
    private static final long PLAIN_WIDTH = 6;
    /** Rows and width of the extra-argument forms: M = K = N, so every transpose of an operand is a valid product. */
    private static final long SQUARE = K;

    /** Arguments no fixed-GEMM op reads as a matmul argument, each of which a generic matmul decodes. */
    private enum ExtraArguments {
        /**
         * A generic matmul's transposeA and transposeZ. The parallel linears read the same three values as tp size 1,
         * tp rank 0 and gather or reduce 1, their defaults; vlm_vision_projection reads no integer argument.
         */
        INTEGER(new long[] {1, 0, 1}, new double[0]),
        /** A generic matmul's alpha and beta; no fixed-GEMM op reads a float argument. */
        FLOATING(new long[0], new double[] {2.0, 0.5}),
        BOTH(new long[] {1, 0, 1}, new double[] {2.0, 0.5});

        final long[] iArgs;
        final double[] tArgs;

        ExtraArguments(long[] iArgs, double[] tArgs) {
            this.iArgs = iArgs;
            this.tArgs = tArgs;
        }
    }

    /** One proof of a case; it may throw whatever the lane execution throws. */
    interface Proof {
        void run() throws Exception;
    }

    /** vlm_vision_projection's shape function requires an input of rank >= 2; the parallel linears take a vector. */
    private static int[] ranksOf(String row) {
        return row.equals("vlm_vision_projection") ? new int[] {2, 3} : new int[] {1, 2, 3};
    }

    static Stream<Arguments> rankFormCases() {
        return BaseNd4jTestWithBackends.configs().flatMap(backend -> {
            String backendName = backend.get()[0].getClass().getSimpleName();
            List<Arguments> cases = new ArrayList<>();
            for (LaneUnderTest lane : LaneUnderTest.values())
                for (String row : ROWS)
                    for (DataType dtype : DTYPES) {
                        if (!lane.takes(row, dtype)) continue;
                        for (int rank : ranksOf(row)) {
                            String label = lane + "/" + row + "/" + dtype + "/rank=" + rank + "/" + backendName;
                            cases.add(Arguments.of(label, laneProof(lane, row, dtype, rank, PLAIN_ROWS, PLAIN_WIDTH,
                                    new long[0], new double[0], label)));
                        }
                    }
            return orAbsentNotice(cases, backendName, "the rank forms of " + ROWS);
        });
    }

    static Stream<Arguments> extraArgumentCases() {
        return BaseNd4jTestWithBackends.configs().flatMap(backend -> {
            String backendName = backend.get()[0].getClass().getSimpleName();
            List<Arguments> cases = new ArrayList<>();
            for (LaneUnderTest lane : LaneUnderTest.values())
                for (String row : ROWS)
                    for (DataType dtype : ARGUMENT_DTYPES) {
                        if (!lane.takes(row, dtype)) continue;
                        for (int rank : ranksOf(row))
                            for (ExtraArguments extra : ExtraArguments.values()) {
                                String label = lane + "/" + row + "/" + dtype + "/rank=" + rank + "/" + extra + "/"
                                        + backendName;
                                cases.add(Arguments.of(label, laneProof(lane, row, dtype, rank, SQUARE, SQUARE,
                                        extra.iArgs, extra.tArgs, label)));
                            }
                    }
            return orAbsentNotice(cases, backendName, "the extra-argument forms of " + ROWS);
        });
    }

    /** JUnit rejects an empty source as a configuration error, so an artifact whose census admits no cell reports one skip. */
    private static Stream<Arguments> orAbsentNotice(List<Arguments> cases, String backendName, String what) {
        if (!cases.isEmpty()) return cases.stream();
        Proof absent = () -> assumeTrue(false, backendName + ": this artifact's census admits no lane for " + what);
        return Stream.of(Arguments.of("lanes-absent/" + backendName, absent));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("rankFormCases")
    void rankFormsMatchNative(String label, Proof proof) throws Exception {
        proof.run();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("extraArgumentCases")
    void extraArgumentsDoNotChangeTheLaneResult(String label, Proof proof) throws Exception {
        proof.run();
    }

    /** {@code row} on {@code lane} for an input of {@code rank}, held to native with the given extra arguments. */
    private static Proof laneProof(LaneUnderTest lane, String row, DataType dtype, int rank, long rows, long width,
                                   long[] iArgs, double[] tArgs, String context) {
        return () -> {
            lane.requireRunnable();
            INDArray x = exactValues(dtype, 1, inputShape(rank, rows));
            INDArray w = exactValues(dtype, 2, K, width);
            INDArray[] inputs = {x, w};
            long[] outputShape = x.shape().clone();
            outputShape[outputShape.length - 1] = width;
            INDArray expected = nativeResult(row, inputs, new long[0], new double[0], outputShape);
            if (iArgs.length > 0 || tArgs.length > 0) {
                // The op reads none of them as a matmul argument: native computes the same product with and without.
                KernelCatalogComparison.assertBitExact(context + ": native changed with an extra argument", expected,
                        nativeResult(row, inputs, iArgs, tArgs, outputShape));
            }
            assertLaneMatchesNative(lane, row, inputs, iArgs, tArgs, expected, context);
        };
    }

    /** A vector, a matrix of {@code rows} rows and a batch of two such matrices. */
    private static long[] inputShape(int rank, long rows) {
        switch (rank) {
            case 1:
                return new long[] {K};
            case 2:
                return new long[] {rows, K};
            case 3:
                return new long[] {2, rows, K};
            default:
                throw new IllegalArgumentException("rank " + rank);
        }
    }

    /** Deterministic elements of {@link #ELEMENT_VALUES}, a different pattern for each seed, stored in {@code dtype}. */
    private static INDArray exactValues(DataType dtype, int seed, long... shape) {
        long length = 1;
        for (long extent : shape) length *= extent;
        double[] values = new double[(int) length];
        long state = 0x2545F4914F6CDD1DL * (seed + 1);
        for (int i = 0; i < values.length; i++) {
            state = state * 6364136223846793005L + 1442695040888963407L;
            values[i] = ELEMENT_VALUES[(int) ((state >>> 33) & 3)];
        }
        return Nd4j.createFromArray(values).reshape('c', shape).castTo(dtype);
    }

    /** The native op with helpers off, the oracle of the lane parity harness, run with the given arguments. */
    private static INDArray nativeResult(String row, INDArray[] inputs, long[] iArgs, double[] tArgs,
                                         long[] outputShape) throws Exception {
        INDArray result = Nd4j.create(inputs[0].dataType(), outputShape);
        DynamicCustomOp op = DynamicCustomOp.builder(row).addInputs(inputs).build();
        op.addIArgument(iArgs);
        op.addTArgument(tArgs);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(inputs);
            ctx.setOutputArrays(result);
            ctx.setIArguments(iArgs);
            ctx.setTArguments(tArgs);
            Nd4j.exec(op, ctx);
        }
        return result;
    }

    /** The row forced into {@code lane}, bit-equal to {@code expected}, and proven to have been emitted there. */
    private static void assertLaneMatchesNative(LaneUnderTest lane, String row, INDArray[] inputs, long[] iArgs,
                                                double[] tArgs, INDArray expected, String context) throws Exception {
        DataType dtype = inputs[0].dataType();
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        int previousLevel = Nd4j.getNativeOps().dspDiagGetLevel();
        Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create(); DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                        | DspDiagnostics.FUSION | DspDiagnostics.GRAPH_REPLAY)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(Math.max(previousLevel, DspDiagnostics.LEVEL_DETAILED));
            SDVariable[] variables = new SDVariable[inputs.length];
            Map<String, INDArray> feeds = new LinkedHashMap<>();
            for (int i = 0; i < inputs.length; i++) {
                variables[i] = sd.placeHolder("in" + i, inputs[i].dataType(), inputs[i].shape());
                feeds.put(variables[i].name(), inputs[i]);
            }
            DynamicCustomOp graphOp = new DynamicCustomOp(row, sd, variables, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return Collections.singletonList(dtype);
                }
            };
            graphOp.addIArgument(iArgs);
            graphOp.addTArgument(tArgs);
            String output = graphOp.outputVariable().name();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            INDArray actual = lane.executeInLane(sd, () -> sd.output(feeds, output).get(output), context);
            KernelCatalogComparison.assertBitExact(context + ": native/lane values differ", expected, actual);
            lane.assertEmittedInLane(sd.dsp(), row, DspDiagnostics.getJsonReport(), context);
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
