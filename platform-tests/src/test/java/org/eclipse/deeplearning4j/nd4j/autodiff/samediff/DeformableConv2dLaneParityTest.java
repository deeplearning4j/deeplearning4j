/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.DeformableConv2dCases.Call;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.DeformableConv2dCases.Geometry;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.DeformableConv2dCases.Optional;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.DeformableConv2dCases.Witness;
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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Lane parity for deformable_conv2d's SPATIAL_TRANSFORM program (SpatialTransformStageHooks.h's deformableConv2dGraph:
 * native's serial kh, kw, ic fold as a BOUNDED_LOOP whose body gathers the offsets, the input's bilinear corners, the
 * mask and the weights; the position native's double one -- DOUBLE-scoped for DOUBLE storage, the exact FLOAT/INT64
 * emulation of it for every other storage type (deformablePositionsEmulated) -- every index in INT64, the fold in
 * native's AccT with no contraction).
 * Every lane of {@link LaneUnderTest} at FLOAT, DOUBLE, HALF and BFLOAT16 runs the op as a single-op DSP graph and must
 * match native bit for bit:
 * <ul>
 *   <li>both geometries ({@link DeformableConv2dCases#GEOMETRIES}: grouped with two offset groups and padding; strided,
 *       dilated with three offset groups), NCHW and NHWC, no bias, bias and mask, and a mask behind an empty bias;</li>
 *   <li>every operand as a strided view (fed as placeholders, never {@code sd.var}, which would compact it);</li>
 *   <li>the witnesses ({@link Witness}): I = 6 / offset -2^-60 with H = 6 and an infinite corner, I = 5 / offset
 *       1 - ulp, the exact-sum control, the contraction witness (a contracting lane ends at the product's rounding
 *       error where native ends at +0), and the emulation's own witnesses: an offset of 2^-60 double rounds away,
 *       ties to even both ways, a NaN offset, and infinite and 2^42-scale offsets (the clamp).</li>
 * </ul>
 * A lane the artifact does not build skips naming why; a built lane whose census does not take the row at the dtype
 * skips with the census cause (a lane without fp64 declines DOUBLE storage, whose positions stay DOUBLE, with a typed
 * reason, and takes every other storage type through the emulated form); a built lane
 * that takes it and then declines the call fails ({@code assertEmittedInLane}), naming its frame.
 */
class DeformableConv2dLaneParityTest {
    private static final String ROW = "deformable_conv2d";

    static Stream<Arguments> generalCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType dtype : DeformableConv2dCases.FLOATS)
                for (Geometry geometry : DeformableConv2dCases.GEOMETRIES)
                    for (Optional optional : new Optional[] {Optional.NONE, Optional.BIAS_AND_MASK, Optional.MASK_ONLY}) {
                        cases.add(Arguments.of(lane, dtype, geometry.layout(true), optional, false));
                        cases.add(Arguments.of(lane, dtype, geometry.layout(false), optional, false));
                        cases.add(Arguments.of(lane, dtype, geometry.layout(true), optional, true));
                    }
        return cases.stream();
    }

    static Stream<Arguments> witnessCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType dtype : DeformableConv2dCases.FLOATS)
                for (Witness witness : Witness.values()) cases.add(Arguments.of(lane, dtype, witness));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/deformable_conv2d/{1}/{2}/{3}/strided={4}")
    @MethodSource("generalCases")
    void deformableConv2dMatchesNativeBitForBit(LaneUnderTest lane, DataType dtype, Geometry geometry,
                                                Optional optional, boolean strided) {
        final Call call = DeformableConv2dCases.call(geometry, dtype, optional, strided);
        final String context = lane + "/" + ROW + "/" + call;
        assumeLaneTakes(lane, dtype);
        assertLaneMatchesNative(lane, call, context);
    }

    @ParameterizedTest(name = "{0}/deformable_conv2d witness/{1}/{2}")
    @MethodSource("witnessCases")
    void deformableConv2dWitnessMatchesNativeBitForBit(LaneUnderTest lane, DataType dtype, Witness witness) {
        final Call call = DeformableConv2dCases.witness(witness, dtype);
        final String context = lane + "/" + ROW + " witness/" + call;
        assumeLaneTakes(lane, dtype);
        assertLaneMatchesNative(lane, call, context);
    }

    // ---- the lane run ------------------------------------------------------------------------------------------

    private static void requireLaneBuilt(LaneUnderTest lane) {
        lane.requireRunnable();
        final String refusal = lane.executionRefusal();
        assumeTrue(refusal == null, "lane not built: " + refusal);
    }

    private static void assumeLaneTakes(LaneUnderTest lane, DataType dtype) {
        requireLaneBuilt(lane);
        assumeTrue(lane.takes(ROW, dtype), lane + " does not take " + ROW + " at " + dtype + ": "
                + lane.coverageCause(ROW, dtype));
    }

    /**
     * Runs the call natively and through {@code lane} as a single-op DSP graph, and compares every output bit for bit.
     * Every operand is a placeholder (a view keeps its strides) except an empty bias, a constant as the Java op holds
     * it. The lane must have compiled the op: a decline of this call is a defect named by {@code assertEmittedInLane}.
     */
    private static void assertLaneMatchesNative(LaneUnderTest lane, Call call, String context) {
        final INDArray expected = DeformableConv2dCases.nativeOutput(call);
        final INDArray[] inputs = call.inputs();
        final List<DataType> outputTypes = List.of(expected.dataType());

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
                if (inputs[i].isEmpty()) {
                    variables[i] = sd.constant("in" + i, inputs[i]);
                } else {
                    variables[i] = sd.placeHolder("in" + i, inputs[i].dataType(), inputs[i].shape());
                    feeds.put(variables[i].name(), inputs[i]);
                }
            }
            final DynamicCustomOp graphOp = new DynamicCustomOp(ROW, sd, variables, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return outputTypes;
                }

                @Override
                public int getNumOutputs() {
                    return 1;
                }
            };
            graphOp.addIArgument(call.geometry.iArgs());
            final String name = graphOp.outputVariables()[0].name();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            final Supplier<Map<String, INDArray>> run = () -> {
                final Map<String, INDArray> produced = sd.output(feeds, name);
                final Map<String, INDArray> copies = new LinkedHashMap<>();
                copies.put(name, produced.get(name).dup());
                return copies;
            };
            final Map<String, INDArray> actual = lane.executeInLane(sd, run, context);
            KernelCatalogComparison.assertBitExact(context, expected, actual.get(name));
            lane.assertEmittedInLane(sd.dsp(), ROW, DspDiagnostics.getJsonReport(), context);
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
