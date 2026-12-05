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
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * A dense recurrence storing FLOAT8 / FLOAT8_E5M2 outputs on a whole-space lane.
 *
 * <p>The tensorized carried region (CarriedStageHooks.h TensorizedRegion) starts every output as a whole literal fill
 * of the output's own storage type (fullOutput, a storage-only binding: carried::fullOutputTypes), then scatters each
 * live step's narrowed value into it. MLX holds an FP8 value as its UINT8 code, so the fill is the code of 0.0: 0x00,
 * which is +0 in E4M3 and in E5M2. Before the fix MLX refused the binding (FLOAT8 named as a compute type), an
 * EMISSION_DEFECT on every dense recurrence at both FP8 types.
 *
 * <p>dynamic_rnn with a maxTimeStep shorter than the sequence leaves the dead steps of {@code h} as that fill (native:
 * no calculation for time >= maxTimeStep, the output pre-zeroed). The lane matches native bit for bit, and every dead
 * step reads +0.0f raw bits once widened to FLOAT: the FP8 code 0x00, the one code that widens to +0.
 */
class DenseRecurrenceFp8FillLaneParityTest {
    private static final List<LaneUnderTest> LANES = Arrays.asList(LaneUnderTest.MLX);
    private static final DataType[] FP8_TYPES = {DataType.FLOAT8, DataType.FLOAT8_E5M2};
    private static final String ROW = "dynamic_rnn";
    private static final int BATCH = 2;
    private static final int TIME = 4;
    private static final int IN = 3;
    private static final int UNITS = 4;
    /** Per batch row: steps at or past this run no calculation and keep the fill. */
    private static final int[] MAX_TIME_STEP = {2, 3};

    static Stream<Arguments> cases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (DataType type : FP8_TYPES) cases.add(Arguments.of(lane, type));
        return cases.stream();
    }

    /** k/16 for k in -5..5: exact in E4M3 (3 mantissa bits) and E5M2 (2), so the FP8 inputs carry these values. */
    private static INDArray values(DataType type, long... shape) {
        int length = 1;
        for (long d : shape) length *= (int) d;
        final double[] data = new double[length];
        for (int i = 0; i < length; i++) data[i] = (((i * 7) % 11) - 5) / 16.0;
        return Nd4j.createFromArray(data).reshape(shape).castTo(type);
    }

    private static INDArray[] inputs(DataType type) {
        return new INDArray[] {values(type, BATCH, TIME, IN), values(type, IN, UNITS), values(type, UNITS, UNITS),
                values(type, 2 * UNITS), Nd4j.createFromArray(MAX_TIME_STEP)};
    }

    /** Native dynamic_rnn (timeMajor 0) with the platform helpers off: output 0, h [BATCH, TIME, UNITS]. */
    private static INDArray nativeH(INDArray[] in, DataType type) {
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            final INDArray h = Nd4j.create(type, BATCH, TIME, UNITS);
            final INDArray hFinal = Nd4j.create(type, BATCH, UNITS);
            Nd4j.exec(DynamicCustomOp.builder(ROW).addInputs(in).addOutputs(h, hFinal).build());
            return h;
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
    }

    @ParameterizedTest(name = "{0}/dynamic_rnn/{1}")
    @MethodSource("cases")
    void deadStepsHoldTheFillAndMatchNative(LaneUnderTest lane, DataType type) {
        assertNotEquals("EMISSION_DEFECT", lane.coverageVerdict(ROW, type),
                lane + " " + ROW + " " + type + ": " + lane.coverageCause(ROW, type));
        lane.requireRunnable();
        assertTrue(lane.takes(ROW, type), lane + " does not take " + ROW + " at " + type + ": "
                + lane.coverageCause(ROW, type));
        final INDArray[] in = inputs(type);
        final String context = lane + "/" + ROW + "/" + type;
        final INDArray expected = nativeH(in, type);

        final List<DataType> outputTypes = Arrays.asList(type, type);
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
            final SDVariable[] vars = new SDVariable[in.length];
            for (int i = 0; i < in.length; i++) {
                vars[i] = sd.placeHolder("in" + i, in[i].dataType(), in[i].shape());
                feeds.put(vars[i].name(), in[i]);
            }
            final DynamicCustomOp graphOp = new DynamicCustomOp(ROW, sd, vars, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return outputTypes;
                }

                @Override
                public int getNumOutputs() {
                    return 2;
                }
            };
            final String name = graphOp.outputVariables()[0].name();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            final Supplier<INDArray> run = () -> sd.output(feeds, name).get(name).dup();
            final INDArray actual = lane.executeInLane(sd, run, context);
            assertEquals(type, actual.dataType(), context);
            KernelCatalogComparison.assertBitExact(context, expected, actual);
            lane.assertEmittedInLane(sd.dsp(), ROW, DspDiagnostics.getJsonReport(), context);

            // The fill itself: a dead step's element is the FP8 code 0x00, +0 (raw bits 0 once widened to FLOAT).
            final INDArray widened = actual.castTo(DataType.FLOAT);
            int deadSteps = 0;
            for (int b = 0; b < BATCH; b++)
                for (int t = MAX_TIME_STEP[b]; t < TIME; t++)
                    for (int u = 0; u < UNITS; u++) {
                        final float v = widened.getFloat(b, t, u);
                        assertEquals(0, Float.floatToRawIntBits(v), context + ": dead step [" + b + "," + t + "," + u
                                + "] holds " + v + " (0x" + Integer.toHexString(Float.floatToRawIntBits(v))
                                + "), not the +0 fill");
                        deadSteps++;
                    }
            assertTrue(deadSteps > 0, context + ": the case has no dead step");
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
