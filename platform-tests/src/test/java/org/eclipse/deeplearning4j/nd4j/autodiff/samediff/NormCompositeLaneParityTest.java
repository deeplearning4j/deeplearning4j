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
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Lane parity for {@code norm} through its rank-free composites ({@code kNorm*Graph}, RowGraph.cpp; coordinator
 * RULING C): each case runs norm natively with the platform helpers off and through the lane as a single-op DSP graph,
 * and compares the result bit for bit; the lane must emit the composite. The cases drive every graph through
 * selection by native's own mode decode, (int)T_ARG(0) (generic/reduce/norm.cpp): modes 0 to 5, a negative mode (the
 * p-norm default), fractional modes (2.7 is Norm1, -0.5 is Frobenius), mode 1 on both sides of its matrix split, a
 * whole rank-2 input, axes from the iArgs and from a constant input 1 -- each over diagonal and off-diagonal float
 * (x, z) pairs, a DOUBLE x into FLOAT, HALF and BFLOAT16, and an integer x. NormMax of a DOUBLE x into HALF/BFLOAT16
 * also runs over values whose one rounding into z differs from rounding through FLOAT32 first
 * ({@link #normMaxOfDoubleRoundsOnceIntoItsOutput}). Every lane runs: a lane the active artifact does not build skips
 * ({@link #requireLaneBuilt}), and a cell the lane's census does not admit skips with the census cause. Mode 0 outside
 * its matrix domain, and a mode that is NaN, infinite or past int's range, decline on every lane and raise native's
 * own error.
 */
class NormCompositeLaneParityTest {
    private static final String OP = "norm";
    private static final String FROBENIUS_DOMAIN = "Norm: Frobenius is defined for 2D matrices or TADS only";
    private static final String MODE_RANGE = "Norm: the mode T_ARG(0) must be a number inside int's range";
    /** (x, z): two diagonal pairs, both off-diagonal float pairs of them, a DOUBLE x into FLOAT/HALF/BFLOAT16, an integer x. */
    private static final DataType[][] TYPE_PAIRS = {
            {DataType.FLOAT, DataType.FLOAT}, {DataType.HALF, DataType.HALF}, {DataType.HALF, DataType.FLOAT},
            {DataType.FLOAT, DataType.HALF}, {DataType.DOUBLE, DataType.FLOAT}, {DataType.DOUBLE, DataType.HALF},
            {DataType.DOUBLE, DataType.BFLOAT16}, {DataType.INT32, DataType.FLOAT}};

    /** One norm call: its floating-point arguments, the input shape, and its axes and where they come from. */
    static final class NormCase {
        final String label;
        final double[] tArgs;
        final long[] shape;
        final long[] axes;
        final boolean axesInput;

        NormCase(String label, double[] tArgs, long[] shape, long[] axes, boolean axesInput) {
            this.label = label;
            this.tArgs = tArgs;
            this.shape = shape;
            this.axes = axes;
            this.axesInput = axesInput;
        }

        @Override
        public String toString() {
            return label;
        }
    }

    private static List<NormCase> normCases() {
        final long[] r2 = {4, 8};
        final long[] r3 = {2, 3, 4};
        final long[] none = {};
        final List<NormCase> cases = new ArrayList<>();
        cases.add(new NormCase("mode 0/whole rank 2", new double[] {0}, r2, none, false));
        cases.add(new NormCase("mode -0.5 (Frobenius)/whole rank 2", new double[] {-0.5}, r2, none, false));
        cases.add(new NormCase("mode 0/axes {0,2}", new double[] {0}, r3, new long[] {0, 2}, false));
        cases.add(new NormCase("mode 1 (Frobenius)/axes {0,2}", new double[] {1}, r3, new long[] {0, 2}, false));
        cases.add(new NormCase("mode 1 (Norm2)/axis -1", new double[] {1}, r3, new long[] {-1}, false));
        cases.add(new NormCase("mode 2/axis 0", new double[] {2}, r2, new long[] {0}, false));
        cases.add(new NormCase("mode 2.7 (Norm1)/axis 1", new double[] {2.7}, r2, new long[] {1}, false));
        cases.add(new NormCase("mode 3/axis 1", new double[] {3}, r3, new long[] {1}, false));
        cases.add(new NormCase("mode 4/axis 1", new double[] {4}, r3, new long[] {1}, false));
        cases.add(new NormCase("mode 5 p 3/axis 1", new double[] {5, 3}, r2, new long[] {1}, false));
        cases.add(new NormCase("mode -1 p 2.5/whole rank 2", new double[] {-1, 2.5}, r2, none, false));
        cases.add(new NormCase("mode 0/axes input {0,2}", new double[] {0}, r3, new long[] {0, 2}, true));
        cases.add(new NormCase("mode 1 (Norm2)/axes input {-1}", new double[] {1}, r3, new long[] {-1}, true));
        cases.add(new NormCase("mode 2/axes input {0}", new double[] {2}, r2, new long[] {0}, true));
        cases.add(new NormCase("mode 3/axes input {1}", new double[] {3}, r2, new long[] {1}, true));
        cases.add(new NormCase("mode 4/axes input {1}", new double[] {4}, r3, new long[] {1}, true));
        cases.add(new NormCase("mode 5 p 3/axes input {0}", new double[] {5, 3}, r2, new long[] {0}, true));
        return cases;
    }

    static Stream<Arguments> cases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (NormCase c : normCases())
                for (DataType[] pair : TYPE_PAIRS) cases.add(Arguments.of(lane, c, pair[0], pair[1]));
        return cases.stream();
    }

    static Stream<LaneUnderTest> lanes() {
        return Stream.of(LaneUnderTest.values());
    }

    static Stream<Arguments> normMaxRoundingCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType zType : new DataType[] {DataType.HALF, DataType.BFLOAT16})
                for (boolean axesInput : new boolean[] {false, true}) cases.add(Arguments.of(lane, zType, axesInput));
        return cases.stream();
    }

    static Stream<Arguments> invalidModes() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (double mode : new double[] {Double.NaN, Double.POSITIVE_INFINITY, 3.0e9})
                cases.add(Arguments.of(lane, mode));
        return cases.stream();
    }

    /** Skips, naming the lane and backend, when the active artifact does not build {@code lane} as an executable lane. */
    private static void requireLaneBuilt(LaneUnderTest lane) {
        lane.requireRunnable();
        final String refusal = lane.executionRefusal();
        assumeTrue(refusal == null, "lane not built: " + refusal);
    }

    @ParameterizedTest(name = "{0}/{1}/x {2}/z {3}")
    @MethodSource("cases")
    void normMatchesNativeBitForBit(LaneUnderTest lane, NormCase c, DataType xType, DataType zType) {
        requireLaneBuilt(lane);
        final KernelSpecContract.RowCall call = rowCall(c, xType, zType);
        assumeTrue(lane.takesCall(OP, xType, zType, call), lane + " does not take " + OP + " at " + xType + " -> "
                + zType + ": " + lane.callCause(OP, xType, zType, call));
        final IsMaxCompositeRecipeTest.Pattern pattern = IsMaxCompositeRecipeTest.isFloat(xType)
                ? IsMaxCompositeRecipeTest.Pattern.NAN : IsMaxCompositeRecipeTest.Pattern.TIES;
        final INDArray x = IsMaxCompositeRecipeTest.input(
                IsMaxCompositeRecipeTest.values((int) IsMaxCompositeRecipeTest.length(c.shape), pattern), xType, c.shape,
                IsMaxCompositeRecipeTest.Layout.C);
        final String context = lane + "/" + c + "/x " + xType + "/z " + zType;
        final INDArray expected = nativeNorm(x, c, zType);
        final INDArray actual = run(lane, x, c, zType, context, true);
        KernelCatalogComparison.assertBitExact(context, expected, actual);
    }

    /**
     * NormMax of a DOUBLE x into a HALF or BFLOAT16 z converts each element straight to z, one rounding (ops.h
     * positionalNormMaxValue, sd_abs&lt;Z, Z&gt;(static_cast&lt;Z&gt;(x))). Row 0 holds a value just above a HALF midpoint
     * and row 1 one just above a BFLOAT16 midpoint: rounded once they go up, rounded through FLOAT32 first they land on
     * the midpoint and tie to even, onto the row's 1.0. Rows 2 to 4 hold a NaN, a negative infinity and 70000, past
     * HALF's range. Native's value is checked to round once, then the lane must match it bit for bit.
     */
    @ParameterizedTest(name = "{0}/mode 4/x DOUBLE/z {1}/axes input {2}")
    @MethodSource("normMaxRoundingCases")
    void normMaxOfDoubleRoundsOnceIntoItsOutput(LaneUnderTest lane, DataType zType, boolean axesInput) {
        requireLaneBuilt(lane);
        final NormCase c = new NormCase("mode 4/axis 1 of the rounding rows", new double[] {4}, new long[] {5, 4},
                new long[] {1}, axesInput);
        final KernelSpecContract.RowCall call = rowCall(c, DataType.DOUBLE, zType);
        assumeTrue(lane.takesCall(OP, DataType.DOUBLE, zType, call), lane + " does not take " + OP + " at DOUBLE -> "
                + zType + ": " + lane.callCause(OP, DataType.DOUBLE, zType, call));
        final double halfMidpointAbove = 1.0 + Math.scalb(1.0, -11) + Math.scalb(1.0, -40);
        final double bfloat16MidpointAbove = 1.0 + Math.scalb(1.0, -8) + Math.scalb(1.0, -40);
        final INDArray x = Nd4j.createFromArray(new double[][] {
                {0.5, -halfMidpointAbove, 0.25, 1.0},
                {-bfloat16MidpointAbove, 1.0, 0.75, -0.5},
                {1.0, Double.NaN, 2.0, -3.0},
                {Double.NEGATIVE_INFINITY, 1.0, 5.0, 0.0},
                {70000.0, 1.0, -2.0, 3.0}});
        final String context = lane + "/" + c + "/x DOUBLE/z " + zType + (axesInput ? "/axes input" : "/iArgs");
        final INDArray expected = nativeNorm(x, c, zType);
        final int roundedRow = zType == DataType.HALF ? 0 : 1;
        final double roundedOnce = 1.0 + Math.scalb(1.0, zType == DataType.HALF ? -10 : -7);
        assertEquals(roundedOnce, expected.getDouble(roundedRow),
                context + "/native: row " + roundedRow + " must round once into " + zType);
        final INDArray actual = run(lane, x, c, zType, context, true);
        KernelCatalogComparison.assertBitExact(context, expected, actual);
    }

    @ParameterizedTest(name = "{0}/mode 0 outside its matrix domain")
    @MethodSource("lanes")
    void frobeniusOutsideItsDomainRaisesNativesError(LaneUnderTest lane) {
        requireLaneBuilt(lane);
        final NormCase c = new NormCase("mode 0/axis 1 of rank 3", new double[] {0}, new long[] {2, 3, 4},
                new long[] {1}, false);
        assertNativeAndLaneRaise(lane, c, FROBENIUS_DOMAIN);
    }

    @ParameterizedTest(name = "{0}/mode {1}")
    @MethodSource("invalidModes")
    void invalidModeRaisesNativesError(LaneUnderTest lane, double mode) {
        requireLaneBuilt(lane);
        final NormCase c = new NormCase("mode " + mode + " p 2/axis 1", new double[] {mode, 2}, new long[] {2, 3, 4},
                new long[] {1}, false);
        assertNativeAndLaneRaise(lane, c, MODE_RANGE);
    }

    /** Native raises {@code message}; so does the lane, whose composite declines the call to native. */
    private static void assertNativeAndLaneRaise(LaneUnderTest lane, NormCase c, String message) {
        final INDArray x = IsMaxCompositeRecipeTest.input(IsMaxCompositeRecipeTest.values(
                (int) IsMaxCompositeRecipeTest.length(c.shape), IsMaxCompositeRecipeTest.Pattern.NAN), DataType.FLOAT,
                c.shape, IsMaxCompositeRecipeTest.Layout.C);
        final String context = lane + "/" + c;
        assertRaises(context + "/native", message, assertThrows(Throwable.class, () -> nativeNorm(x, c, DataType.FLOAT)));
        assertRaises(context, message,
                assertThrows(Throwable.class, () -> run(lane, x, c, DataType.FLOAT, context, false)));
    }

    private static void assertRaises(String context, String message, Throwable error) {
        for (Throwable t = error; t != null; t = t.getCause())
            if (t.getMessage() != null && t.getMessage().contains(message)) return;
        fail(context + ": expected native's \"" + message + "\", got " + error);
    }

    /**
     * {@code c}'s call as {@link #run} builds the plan's slot ({@link KernelSpecContract.RowCall}): x, plus the axes
     * tensor when the call reads its axes from input 1 (a graph constant, INT64 as {@code Nd4j.createFromArray(long[])}
     * makes it); the mode tArgs; the axes iArgs otherwise; z through the dtype dArg. The lane's verdict on the call is
     * the census cell of the graph the dispatcher selects for it.
     */
    static KernelSpecContract.RowCall rowCall(NormCase c, DataType xType, DataType zType) {
        final DataType[] outputs = {zType};
        if (c.axesInput)
            return new KernelSpecContract.RowCall(new DataType[] {xType, DataType.LONG},
                    new long[][] {c.shape, {c.axes.length}}, new long[][] {null, c.axes}, c.tArgs, new long[0], outputs);
        return new KernelSpecContract.RowCall(new DataType[] {xType}, new long[][] {c.shape}, new long[][] {null},
                c.tArgs, c.axes, outputs);
    }

    /** The reduced shape, keepDims false (DeclarableReductionOp::calculateOutputShape): empty axes are every axis. */
    static long[] outputShape(long[] shape, long[] axes) {
        if (axes.length == 0) return new long[0];
        final boolean[] reduced = new boolean[shape.length];
        for (long axis : axes) reduced[(int) (axis < 0 ? axis + shape.length : axis)] = true;
        final List<Long> kept = new ArrayList<>();
        for (int i = 0; i < shape.length; ++i)
            if (!reduced[i]) kept.add(shape[i]);
        final long[] out = new long[kept.size()];
        for (int i = 0; i < out.length; ++i) out[i] = kept.get(i);
        return out;
    }

    private static Double[] boxed(double[] values) {
        final Double[] out = new Double[values.length];
        for (int i = 0; i < values.length; ++i) out[i] = values[i];
        return out;
    }

    /**
     * Native norm with the platform helpers off, into a caller-provided output of {@code zType}, requested through the
     * op's dtype dArg as the graph call in {@link #run} requests it.
     */
    static INDArray nativeNorm(INDArray x, NormCase c, DataType zType) {
        final long[] outShape = outputShape(c.shape, c.axes);
        final INDArray out = outShape.length == 0 ? Nd4j.scalar(zType, 0.0) : Nd4j.create(zType, outShape);
        final DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(OP)
                .addOutputs(out)
                .addFloatingPointArguments(boxed(c.tArgs));
        if (c.axesInput) {
            builder.addInputs(x, Nd4j.createFromArray(c.axes));
        } else {
            builder.addInputs(x);
            if (c.axes.length > 0) builder.addIntegerArguments(c.axes);
        }
        final DynamicCustomOp op = builder.build();
        op.addDArgument(zType);
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            Nd4j.exec(op);
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
        return out;
    }

    /** One single-op DSP graph through {@code lane}; {@code requireEmission} asserts the lane compiled the op. */
    private static INDArray run(LaneUnderTest lane, INDArray input, NormCase c, DataType zType, String context,
                                boolean requireEmission) {
        final List<DataType> outputTypes = Collections.singletonList(zType);
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final int previousLevel = Nd4j.getNativeOps().dspDiagGetLevel();
        final Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create(); DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                        | DspDiagnostics.FUSION | DspDiagnostics.GRAPH_REPLAY)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(Math.max(previousLevel, DspDiagnostics.LEVEL_DETAILED));
            final Map<String, INDArray> feeds = new LinkedHashMap<>();
            final SDVariable x = sd.placeHolder("x", input.dataType(), input.shape());
            feeds.put(x.name(), input);
            // The axes tensor is a constant: the composite reads its values at description time (valuesOfInput).
            final SDVariable[] args = c.axesInput
                    ? new SDVariable[] {x, sd.constant("axes", Nd4j.createFromArray(c.axes))}
                    : new SDVariable[] {x};
            final DynamicCustomOp graphOp = new DynamicCustomOp(OP, sd, args, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return outputTypes;
                }

                @Override
                public int getNumOutputs() {
                    return 1;
                }
            };
            // zType reaches the plan through the dtype dArg (native's shape function reads it on both branches);
            // the calculateOutputDataTypes override above only declares the SameDiff variable's type and never
            // reaches the plan. Added before outputVariables() creates that variable.
            graphOp.addDArgument(zType);
            graphOp.addTArgument(c.tArgs);
            if (!c.axesInput && c.axes.length > 0) graphOp.addIArgument(c.axes);
            final String name = graphOp.outputVariables()[0].name();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            final Supplier<INDArray> call = () -> sd.output(feeds, name).get(name).dup();
            final INDArray actual = lane.executeInLane(sd, call, context);
            if (requireEmission) lane.assertEmittedInLane(sd.dsp(), OP, DspDiagnostics.getJsonReport(), context);
            return actual;
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
