/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Test;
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
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Lane parity for {@code crelu} and {@code crelu_bp} at every input rank the ops accept, over every float storage
 * (KernelSpecRowsM2.cpp: category {@code SHAPE_MAPPED_ELEMENTWISE}, whose body reads its operands through
 * {@code INPUT_LAST_AXIS_AT} at a coordinate computed from the output's own last coordinate and last extent, which the
 * central dispatcher resolves into an {@code INPUT_GATHER} over the operand's own axes). Each case runs the op natively
 * with the platform helpers off and through the lane as a single-op DSP graph, and compares every output bit for bit
 * (a NaN equals a NaN, a signed zero differs from its opposite): the rows reproduce native's relu of {@code x} and of
 * {@code -x} side by side, and native's two-halved gradient, exactly.
 *
 * <p>The operands carry negative and positive values, both signed zeros, a NaN in {@code x} (relu passes a NaN through,
 * and its derivative gate is false for it), and infinities, so the select order of the rectification and the signed
 * zero of the negated half are all exercised.
 *
 * <p>Every lane of {@link LaneUnderTest} is a case. A lane the active artifact does not build skips naming why
 * ({@link #requireLaneBuilt}); a built lane whose coverage census does not take the row at the dtype skips with the
 * census cause printed; a built lane that takes it and then declines the call fails ({@code assertEmittedInLane}).
 */
class CreluLaneParityTest {
    private static final DataType[] FLOATS = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
    /** Input shapes of rank 1, 2 and 3; the last axis is the one the op doubles. */
    private static final long[][] SHAPES = {{5}, {3, 5}, {2, 3, 4}};
    /** Every integer and bool storage crelu's body is described for (KernelSpecRowsM2.cpp's integral signature). */
    private static final DataType[] INTEGRALS = {DataType.BYTE, DataType.SHORT, DataType.INT, DataType.LONG,
            DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64, DataType.BOOL};
    /** Shapes of {@link #integralValues}'s eight values, rank 1 and rank 2. */
    private static final long[][] INTEGRAL_SHAPES = {{8}, {2, 4}};

    /**
     * Eight values of {@code type}: its minimum (whose negation wraps to itself in a signed type), its maximum, both
     * neighbours of zero and zero, so each class of the body's proof is reached. Every value fits a long, which casts
     * to the type exactly.
     */
    private static long[] integralValues(DataType type) {
        switch (type) {
            case BYTE: return new long[] {-128, -127, -2, -1, 0, 1, 100, 127};
            case SHORT: return new long[] {-32768, -32767, -300, -1, 0, 1, 300, 32767};
            case INT: return new long[] {Integer.MIN_VALUE, Integer.MIN_VALUE + 1, -70000, -1, 0, 1, 70000,
                    Integer.MAX_VALUE};
            case LONG: return new long[] {Long.MIN_VALUE, Long.MIN_VALUE + 1, -5_000_000_000L, -1, 0, 1,
                    5_000_000_000L, Long.MAX_VALUE};
            case UBYTE: return new long[] {0, 1, 2, 127, 128, 200, 254, 255};
            case UINT16: return new long[] {0, 1, 255, 256, 32767, 32768, 40000, 65535};
            case UINT32: return new long[] {0, 1, 65535, 65536, 2147483647L, 2147483648L, 3000000000L, 4294967295L};
            case UINT64: return new long[] {0, 1, 2, 4294967295L, 4294967296L, 1L << 62, Long.MAX_VALUE - 1,
                    Long.MAX_VALUE};
            case BOOL: return new long[] {0, 1, 1, 0, 0, 1, 0, 1};
            default: throw new IllegalArgumentException("not an integral storage: " + type);
        }
    }

    /** Deterministic values: a spread of both signs, with every 7th element -0.0 and every 11th a NaN or infinity. */
    private static double[] values(int length, boolean allowNaN) {
        final double[] out = new double[length];
        for (int i = 0; i < length; ++i) {
            double v = ((i * 7) % 11 - 5) * 0.5;
            if (i % 7 == 3) v = -0.0;
            if (i % 11 == 5) v = allowNaN ? Double.NaN : (i % 2 == 0 ? Double.POSITIVE_INFINITY : Double.NEGATIVE_INFINITY);
            out[i] = v;
        }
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

    private static long[] doubledLast(long[] shape) {
        final long[] doubled = shape.clone();
        doubled[doubled.length - 1] *= 2;
        return doubled;
    }

    static Stream<Arguments> forwardCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType dtype : FLOATS)
                for (long[] shape : SHAPES) cases.add(Arguments.of(lane, dtype, shape));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/crelu/{1}/{2}")
    @MethodSource("forwardCases")
    void creluMatchesNativeBitForBit(LaneUnderTest lane, DataType dtype, long[] shape) {
        assumeLaneTakes(lane, "crelu", dtype);
        final INDArray x = tensor(values((int) length(shape), true), dtype, shape);
        assertLaneMatchesNative(lane, "crelu", new INDArray[] {x},
                lane + "/crelu/" + dtype + "/" + Arrays.toString(shape));
    }

    static Stream<Arguments> integralCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType dtype : INTEGRALS)
                for (long[] shape : INTEGRAL_SHAPES) cases.add(Arguments.of(lane, dtype, shape));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/crelu/{1}/{2}")
    @MethodSource("integralCases")
    void creluIntegralMatchesNativeBitForBit(LaneUnderTest lane, DataType dtype, long[] shape) {
        assumeLaneTakes(lane, "crelu", dtype);
        final INDArray x = Nd4j.createFromArray(integralValues(dtype)).castTo(dtype).reshape(shape);
        assertLaneMatchesNative(lane, "crelu", new INDArray[] {x},
                lane + "/crelu/" + dtype + "/" + Arrays.toString(shape));
    }

    /**
     * Native's own crelu at the values the body's proof turns on, so the lane rows above compare against the stated
     * values: a signed minimum negates to itself and rectifies to 0 (INT8 -128, INT16 -32768, INT32 and INT64
     * minimum), and a never-negative type's second half is all zeros (UINT8 200, UINT32, BOOL).
     */
    @Test
    void creluNativeValuesAtTheWrappingAndNeverNegativeEdges() {
        assertNativeCrelu(DataType.BYTE, new long[] {-128, -1, 0, 127}, new long[] {0, 0, 0, 127, 0, 1, 0, 0});
        assertNativeCrelu(DataType.SHORT, new long[] {-32768, -2, 0, 5}, new long[] {0, 0, 0, 5, 0, 2, 0, 0});
        assertNativeCrelu(DataType.INT, new long[] {Integer.MIN_VALUE, -1, 0, 1},
                new long[] {0, 0, 0, 1, 0, 1, 0, 0});
        assertNativeCrelu(DataType.LONG, new long[] {Long.MIN_VALUE, -1, 0, 1}, new long[] {0, 0, 0, 1, 0, 1, 0, 0});
        assertNativeCrelu(DataType.UBYTE, new long[] {0, 1, 200, 255}, new long[] {0, 1, 200, 255, 0, 0, 0, 0});
        assertNativeCrelu(DataType.UINT32, new long[] {0, 1, 3000000000L, 4294967295L},
                new long[] {0, 1, 3000000000L, 4294967295L, 0, 0, 0, 0});
        assertNativeCrelu(DataType.BOOL, new long[] {1, 0}, new long[] {1, 0, 0, 0});
    }

    private static void assertNativeCrelu(DataType type, long[] x, long[] expected) {
        final INDArray[] outputs = nativeOutputs("crelu", new INDArray[] {Nd4j.createFromArray(x).castTo(type)});
        assertEquals(Nd4j.createFromArray(expected).castTo(type), outputs[0],
                "native crelu at " + type + " " + Arrays.toString(x));
    }

    @ParameterizedTest(name = "{0}/crelu_bp/{1}/{2}")
    @MethodSource("forwardCases")
    void creluBpMatchesNativeBitForBit(LaneUnderTest lane, DataType dtype, long[] shape) {
        assumeLaneTakes(lane, "crelu_bp", dtype);
        final INDArray x = tensor(values((int) length(shape), true), dtype, shape);
        final long[] gradientShape = doubledLast(shape);
        final INDArray gradient = tensor(values((int) length(gradientShape), false), dtype, gradientShape);
        assertLaneMatchesNative(lane, "crelu_bp", new INDArray[] {x, gradient},
                lane + "/crelu_bp/" + dtype + "/" + Arrays.toString(shape));
    }

    // ---- native reference and the lane run -----------------------------------------------------------------------

    /** The op run natively with the platform helpers off (the generic implementation the rows' programs reproduce). */
    private static INDArray[] nativeOutputs(String row, INDArray[] inputs) {
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            final DynamicCustomOp op = DynamicCustomOp.builder(row).addInputs(inputs).build();
            final INDArray[] outputs = Nd4j.exec(op);
            final INDArray[] copies = new INDArray[outputs.length];
            for (int i = 0; i < outputs.length; ++i) copies[i] = outputs[i].dup();
            return copies;
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
    }

    /**
     * Skips, naming the lane, when the active artifact does not build {@code lane} as an executable lane. Skip-only on
     * purpose: {@code requireRunnable()} FAILS a lane in its own backend batch, and ARM_ACL / ANDROID_NNAPI declare
     * nd4j-native as theirs, so over every lane it would fail them on an x86 nd4j-native batch.
     */
    private static void requireLaneBuilt(LaneUnderTest lane) {
        assumeTrue(lane.available(), "lane not built: " + lane.assumptionMessage());
        final String refusal = lane.executionRefusal();
        assumeTrue(refusal == null, "lane not built: " + refusal);
    }

    private static void assumeLaneTakes(LaneUnderTest lane, String row, DataType dtype) {
        requireLaneBuilt(lane);
        assumeTrue(lane.takes(row, dtype),
                lane + " does not take " + row + " at " + dtype + ": " + lane.coverageCause(row, dtype));
    }

    /**
     * Runs {@code row} natively and through {@code lane} as a single-op DSP graph over placeholder operands, and
     * compares every output bit for bit. The lane must have compiled the op: a decline of this call is a defect named
     * by {@code assertEmittedInLane}.
     */
    private static void assertLaneMatchesNative(LaneUnderTest lane, String row, INDArray[] inputs, String context) {
        final INDArray[] expected = nativeOutputs(row, inputs);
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
