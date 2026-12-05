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
import org.nd4j.common.util.ArrayUtil;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.IntFunction;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Lane parity for the {@code SHAPE_MAPPED_ELEMENTWISE} rows other than crelu/crelu_bp ({@link CreluLaneParityTest}):
 * {@code matrix_diag} and {@code matrix_set_diag} (KernelSpecOpTable.cpp: a selection on {@code outputCoord(-2) ==
 * outputCoord(-1)}; matrix_diag's diagonal placed {@code PER_ROW}, matrix_set_diag's read through
 * {@code INPUT_LAST_AXIS_AT} at {@code (batch..., min(c, K - 1))} for every M and N) and {@code sinusoidal_position_encoding} (sin half, cos half,
 * base 10000, the position read at the output row). Each case runs the op natively with the platform helpers off and
 * through the lane as a single-op DSP graph, and compares every output bit for bit.
 *
 * <p>Every lane of {@link LaneUnderTest} and every dtype the rows' signatures cover is a case: the selection rows'
 * floating (NATIVE_FLOAT) and integer/bool (INTEGRAL) signatures, and sinusoidal's float signature plus its integer
 * positions -> FLOAT signature. A lane the artifact does not build skips naming why; a built lane whose census does not
 * take the row at the dtype skips with the census cause printed; a built lane that takes it and then declines the call
 * fails ({@code assertEmittedInLane}).
 *
 * <p>Operands come contiguous, {@code PERMUTED} (the last two axes swapped over a stored transpose) and {@code STRIDED}
 * (a step-2 slice of axis 0): both native helpers address every operand through its own strides
 * (helpers/cpu/matrixSetDiag.cpp, helpers/cuda/matrixSetDiag.cu INDEX2COORDS/COORDS2INDEX; sinusoidal casts its
 * positions logically). Views are fed as placeholders, never through {@code sd.var}: {@code SameDiff.var} compacts a
 * view into a C-contiguous copy, which would make the layout case vacuous; each non-contiguous case asserts its operand
 * is not C-contiguous before it runs.
 */
class ShapeMappedElementwiseLaneParityTest {
    private static final DataType[] FLOATS = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
    private static final DataType[] INTEGERS = {DataType.BYTE, DataType.SHORT, DataType.INT, DataType.LONG,
            DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64};

    /** How an operand is laid out in memory; every layout carries the same logical shape. */
    enum Layout { CONTIGUOUS, PERMUTED, STRIDED }

    /** matrix_diag / matrix_set_diag: KDT_FLOAT_TYPES, then KDT_INTEGER_TYPES | KDT_BOOL. */
    private static List<DataType> selectionTypes() {
        final List<DataType> types = new ArrayList<>(Arrays.asList(FLOATS));
        types.addAll(Arrays.asList(INTEGERS));
        types.add(DataType.BOOL);
        return types;
    }

    /** sinusoidal_position_encoding: float positions keep their type, integer positions write FLOAT. */
    private static List<DataType> positionTypes() {
        final List<DataType> types = new ArrayList<>(Arrays.asList(FLOATS));
        types.addAll(Arrays.asList(INTEGERS));
        return types;
    }

    // ---- values and operands ---------------------------------------------------------------------------------------

    /**
     * Deterministic selection values. Float storage carries both signs, -0.0, NaN and both infinities (a selection
     * moves bits, so every one of them must arrive unchanged); integer storage carries 1..11 (representable in every
     * integer type, never the off-diagonal zero); BOOL carries 0..10, so both truth values occur.
     */
    private static double[] selectionValues(int length, DataType dtype, int seed) {
        final double[] out = new double[length];
        for (int i = 0; i < length; ++i) {
            final int k = i + seed;
            if (dtype.isFPType()) {
                double v = ((k * 7) % 11 - 5) * 0.5;
                if (k % 7 == 3) v = -0.0;
                if (k % 11 == 5)
                    v = k % 2 == 0 ? Double.NaN : (k % 3 == 0 ? Double.POSITIVE_INFINITY : Double.NEGATIVE_INFINITY);
                out[i] = v;
            } else if (dtype == DataType.BOOL) {
                out[i] = (k * 7) % 11;
            } else {
                out[i] = (k * 7) % 11 + 1;
            }
        }
        return out;
    }

    /** Positions: fractional and negative for float storage, non-negative multiples of 3 for integer storage. */
    private static double[] positionValues(int length, DataType dtype) {
        final double[] out = new double[length];
        for (int i = 0; i < length; ++i) out[i] = dtype.isFPType() ? i * 1.5 - 2.0 : i * 3;
        return out;
    }

    private static INDArray tensor(double[] values, DataType type, long... shape) {
        return Nd4j.createFromArray(values).castTo(type).reshape(shape);
    }

    private static long length(long[] shape) {
        long n = 1;
        for (long extent : shape) n *= extent;
        return n;
    }

    /** An operand of logical {@code shape} in {@code layout}; {@code values} fills its backing array. */
    private static INDArray operand(IntFunction<double[]> values, DataType dtype, Layout layout, long... shape) {
        final int rank = shape.length;
        switch (layout) {
            case CONTIGUOUS:
                return tensor(values.apply((int) length(shape)), dtype, shape);
            case PERMUTED: {
                if (rank < 2) throw new IllegalArgumentException("PERMUTED needs rank >= 2, got " + rank);
                final long[] stored = shape.clone();
                stored[rank - 2] = shape[rank - 1];
                stored[rank - 1] = shape[rank - 2];
                final long[] axes = new long[rank];
                for (int a = 0; a < rank; ++a) axes[a] = a;
                axes[rank - 2] = rank - 1;
                axes[rank - 1] = rank - 2;
                return tensor(values.apply((int) length(shape)), dtype, stored).permute(axes);
            }
            case STRIDED: {
                final long[] wide = shape.clone();
                wide[0] *= 2;
                final INDArrayIndex[] index = new INDArrayIndex[rank];
                index[0] = NDArrayIndex.interval(0L, 2L, wide[0]);
                for (int a = 1; a < rank; ++a) index[a] = NDArrayIndex.all();
                return tensor(values.apply((int) length(wide)), dtype, wide).get(index);
            }
            default:
                throw new IllegalStateException("unhandled layout " + layout);
        }
    }

    /** A non-contiguous layout must really reach the op non-contiguous, else the case proves nothing about strides. */
    private static void requireLayout(INDArray x, Layout layout, String context) {
        if (layout == Layout.CONTIGUOUS) return;
        assertFalse(Arrays.equals(x.stride(), ArrayUtil.calcStrides(x.shape())),
                context + ": the " + layout + " operand has C-contiguous strides " + Arrays.toString(x.stride()));
    }

    // ---- cases -------------------------------------------------------------------------------------------------------

    static Stream<Arguments> matrixDiagCases() {
        final long[][] shapes = {{4}, {3, 4}, {2, 3, 4}};
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType dtype : selectionTypes())
                for (long[] shape : shapes)
                    for (Layout layout : Layout.values()) {
                        if (layout == Layout.PERMUTED && shape.length < 2) continue;
                        cases.add(Arguments.of(lane, dtype, shape, layout));
                    }
        return cases.stream();
    }

    static Stream<Arguments> matrixSetDiagCases() {
        // M < N ({3,4}, {2,3,4}), M == N ({4,4}) and M > N ({4,3}, {2,4,3}): the diagonal holds min(M, N) values.
        final long[][] shapes = {{3, 4}, {2, 3, 4}, {4, 4}, {4, 3}, {2, 4, 3}};
        final Layout[][] layouts = {{Layout.CONTIGUOUS, Layout.CONTIGUOUS}, {Layout.PERMUTED, Layout.CONTIGUOUS},
                {Layout.CONTIGUOUS, Layout.STRIDED}, {Layout.PERMUTED, Layout.STRIDED}};
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType dtype : selectionTypes())
                for (long[] shape : shapes)
                    for (Layout[] pair : layouts) cases.add(Arguments.of(lane, dtype, shape, pair[0], pair[1]));
        return cases.stream();
    }

    static Stream<Arguments> sinusoidalCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType dtype : positionTypes())
                for (Layout layout : new Layout[] {Layout.CONTIGUOUS, Layout.STRIDED})
                    // An even width and an odd one, whose last column is native's zero tail.
                    for (long dim : new long[] {8, 7}) cases.add(Arguments.of(lane, dtype, layout, dim));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/matrix_diag/{1}/{2}/{3}")
    @MethodSource("matrixDiagCases")
    void matrixDiagMatchesNativeBitForBit(LaneUnderTest lane, DataType dtype, long[] shape, Layout layout) {
        final String row = "matrix_diag";
        final String context = lane + "/" + row + "/" + dtype + "/" + Arrays.toString(shape) + "/" + layout;
        assumeLaneTakes(lane, row, dtype);
        final INDArray diagonal = operand(n -> selectionValues(n, dtype, 0), dtype, layout, shape);
        requireLayout(diagonal, layout, context);
        assertLaneMatchesNative(lane, row, new INDArray[] {diagonal}, new long[0], context);
    }

    @ParameterizedTest(name = "{0}/matrix_set_diag/{1}/{2}/{3}+{4}")
    @MethodSource("matrixSetDiagCases")
    void matrixSetDiagMatchesNativeBitForBit(LaneUnderTest lane, DataType dtype, long[] shape, Layout inputLayout,
                                             Layout diagonalLayout) {
        final String row = "matrix_set_diag";
        final String context = lane + "/" + row + "/" + dtype + "/" + Arrays.toString(shape) + "/" + inputLayout
                + "+" + diagonalLayout;
        assumeLaneTakes(lane, row, dtype);
        final int rank = shape.length;
        final long[] diagonalShape = Arrays.copyOf(shape, rank - 1);
        diagonalShape[rank - 2] = Math.min(shape[rank - 2], shape[rank - 1]);
        final INDArray input = operand(n -> selectionValues(n, dtype, 0), dtype, inputLayout, shape);
        final INDArray diagonal = operand(n -> selectionValues(n, dtype, 3), dtype, diagonalLayout, diagonalShape);
        requireLayout(input, inputLayout, context + " input");
        requireLayout(diagonal, diagonalLayout, context + " diagonal");
        assertLaneMatchesNative(lane, row, new INDArray[] {input, diagonal}, new long[0], context);
    }

    /** A diagonal whose last extent is not min(M, N), one short and one long, at both signatures (FLOAT, INT). */
    static Stream<Arguments> matrixSetDiagRejectCases() {
        final long[][][] calls = {{{3, 4}, {2}}, {{3, 4}, {4}}, {{4, 3}, {2}}, {{4, 3}, {4}}, {{2, 4, 3}, {2, 4}}};
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType dtype : new DataType[] {DataType.FLOAT, DataType.INT})
                for (long[][] call : calls) cases.add(Arguments.of(lane, dtype, call[0], call[1]));
        return cases.stream();
    }

    /**
     * A diagonal native rejects (matrixSetDiag.cpp:49-52: its last extent must be min(M, N)) fails closed on every
     * built lane: the row's extent rule declines the call, so the lane computes nothing (a short diagonal would
     * otherwise be gathered past its end, a long one silently truncated) and native raises its own error.
     */
    @ParameterizedTest(name = "{0}/matrix_set_diag reject/{1}/{2}+{3}")
    @MethodSource("matrixSetDiagRejectCases")
    void matrixSetDiagWrongDiagonalExtentFailsClosed(LaneUnderTest lane, DataType dtype, long[] shape,
                                                     long[] diagonalShape) {
        final String row = "matrix_set_diag";
        final String context = lane + "/" + row + " reject/" + dtype + "/" + Arrays.toString(shape) + "+"
                + Arrays.toString(diagonalShape);
        requireLaneBuilt(lane);
        final INDArray input = operand(n -> selectionValues(n, dtype, 0), dtype, Layout.CONTIGUOUS, shape);
        final INDArray diagonal = operand(n -> selectionValues(n, dtype, 3), dtype, Layout.CONTIGUOUS, diagonalShape);
        final INDArray[] inputs = {input, diagonal};
        assertThrows(RuntimeException.class, () -> nativeOutputs(row, inputs, new long[0]),
                context + ": native must reject a diagonal whose last extent is not min(M, N)");

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            final SDVariable[] variables = new SDVariable[inputs.length];
            final Map<String, INDArray> feeds = new LinkedHashMap<>();
            for (int i = 0; i < inputs.length; i++) {
                variables[i] = sd.placeHolder("in" + i, inputs[i].dataType(), inputs[i].shape());
                feeds.put(variables[i].name(), inputs[i]);
            }
            final List<DataType> outputTypes = List.of(dtype);
            final DynamicCustomOp graphOp = new DynamicCustomOp(row, sd, variables, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return outputTypes;
                }

                @Override
                public int getNumOutputs() {
                    return outputTypes.size();
                }
            };
            final String name = graphOp.outputVariables()[0].name();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            assertThrows(RuntimeException.class, () -> sd.output(feeds, name),
                    context + ": the lane must decline the call and native raise, never produce an output");
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @ParameterizedTest(name = "{0}/sinusoidal_position_encoding/{1}/{2}/dim={3}")
    @MethodSource("sinusoidalCases")
    void sinusoidalPositionEncodingMatchesNativeBitForBit(LaneUnderTest lane, DataType dtype, Layout layout,
                                                          long dim) {
        final String row = "sinusoidal_position_encoding";
        final String context = lane + "/" + row + "/" + dtype + "/" + layout + "/dim=" + dim;
        assumeLaneTakes(lane, row, dtype);
        final INDArray positions = operand(n -> positionValues(n, dtype), dtype, layout, 5);
        requireLayout(positions, layout, context);
        assertLaneMatchesNative(lane, row, new INDArray[] {positions}, new long[] {dim}, context);
    }

    // ---- native reference and the lane run -------------------------------------------------------------------------

    /** Skips, naming the lane, when the active artifact does not build {@code lane} as an executable lane. */
    private static void requireLaneBuilt(LaneUnderTest lane) {
        lane.requireRunnable();
        final String refusal = lane.executionRefusal();
        assumeTrue(refusal == null, "lane not built: " + refusal);
    }

    private static void assumeLaneTakes(LaneUnderTest lane, String row, DataType dtype) {
        requireLaneBuilt(lane);
        assumeTrue(lane.takes(row, dtype),
                lane + " does not take " + row + " at " + dtype + ": " + lane.coverageCause(row, dtype));
    }

    /** The op run natively with the platform helpers off (the generic implementation the rows' programs reproduce). */
    private static INDArray[] nativeOutputs(String row, INDArray[] inputs, long[] iArgs) {
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            final DynamicCustomOp op = DynamicCustomOp.builder(row).addInputs(inputs).addIntegerArguments(iArgs).build();
            final INDArray[] outputs = Nd4j.exec(op);
            final INDArray[] copies = new INDArray[outputs.length];
            for (int i = 0; i < outputs.length; ++i) copies[i] = outputs[i].dup();
            return copies;
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
    }

    /**
     * Runs {@code row} natively and through {@code lane} as a single-op DSP graph over placeholder operands (so a view
     * keeps its strides), and compares every output bit for bit. The lane must have compiled the op: a decline of this
     * call is a defect named by {@code assertEmittedInLane}.
     */
    private static void assertLaneMatchesNative(LaneUnderTest lane, String row, INDArray[] inputs, long[] iArgs,
                                                String context) {
        final INDArray[] expected = nativeOutputs(row, inputs, iArgs);
        final List<DataType> outputTypes = new ArrayList<>();
        for (INDArray output : expected) outputTypes.add(output.dataType());

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final int previousLevel = Nd4j.getNativeOps().dspDiagGetLevel();
        final Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create(); DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                        | DspDiagnostics.FUSION | DspDiagnostics.GRAPH_REPLAY)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(Math.max(previousLevel, DspDiagnostics.LEVEL_DETAILED));
            final SDVariable[] variables = new SDVariable[inputs.length];
            final Map<String, INDArray> feeds = new LinkedHashMap<>();
            for (int i = 0; i < inputs.length; i++) {
                variables[i] = sd.placeHolder("in" + i, inputs[i].dataType(), inputs[i].shape());
                feeds.put(variables[i].name(), inputs[i]);
            }
            final DynamicCustomOp graphOp = new DynamicCustomOp(row, sd, variables, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return outputTypes;
                }

                @Override
                public int getNumOutputs() {
                    return outputTypes.size();
                }
            };
            if (iArgs.length > 0) graphOp.addIArgument(iArgs);
            final SDVariable[] outputs = graphOp.outputVariables();
            final String[] names = new String[outputs.length];
            for (int i = 0; i < outputs.length; ++i) names[i] = outputs[i].name();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            final Supplier<Map<String, INDArray>> run = () -> {
                final Map<String, INDArray> produced = sd.output(feeds, names);
                final Map<String, INDArray> copies = new LinkedHashMap<>();
                for (String name : names) copies.put(name, produced.get(name).dup());
                return copies;
            };
            final Map<String, INDArray> actual = lane.executeInLane(sd, run, context);
            for (int i = 0; i < names.length; ++i)
                KernelCatalogComparison.assertBitExact(context + " output " + i, expected[i], actual.get(names[i]));
            lane.assertEmittedInLane(sd.dsp(), row, DspDiagnostics.getJsonReport(), context);
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
