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

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The raw {@code isSameMode} iArg value 2 on the two {@code _tf} rows, reached only with raw iArgs
 * (DeConv3DConfig carries a boolean). Native's own decode differs between them, and the central contract states
 * each row's own rule as a row-declared fact, never an op-name check:
 * <ul>
 *   <li>{@code deconv3d_tf} is the row-declared boolean ({@code KernelSpec::convolutionSameModeIsBool}): its
 *       native op tests {@code if (isSameMode) calcPadding3D(...)} (deconv3d_tf.cpp:158), so any nonzero value is
 *       SAME and only its shape helper calcOutSizePool3D takes the causal branch at 2. The lane parity case at
 *       value 2 is itself the discriminator: a contract that read 2 as CAUSAL computed the left-only padding,
 *       native computes the centered SAME padding, and the bits differ at kernel 3, stride 2.</li>
 *   <li>{@code deconv2d_tf} is three-way: its native op forwards isSameMode to {@code ConvolutionUtils::conv2dBP}
 *       (deconv2d_tf.cpp:100), whose decode is 1 = SAME and 2 = CAUSAL (convolutions_conv2dBP.cpp:86-98), while
 *       its shape helper calcOutDimConv treats 1 and 2 alike as SAME. Value 2 therefore differs from value 1.</li>
 * </ul>
 *
 * <p>Every parity case runs the op with helpers off (native, the oracle) and through the lane as a single-op DSP
 * graph, comparing the bits; the lane census decides which cells have a lane case (the same
 * {@link LaneUnderTest#takes} rule the sibling {@code Deconv3dTfIntegerLaneParityTest} holds). The operands are
 * the small exact floats {+-1, +-2}, so no accumulator order can change a bit and every difference the
 * discrimination asserts measures the padding decode alone.
 */
class DeconvTfSameModeRawIArgTest {

    private static final List<DataType> DTYPES = Arrays.asList(
            DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
            DataType.INT, DataType.UBYTE);

    // deconv3d_tf: NCDHW (iArg 13 absent), wFormat 0 (iArg 14 absent). Kernel 3, stride 2, no explicit padding,
    // isSameMode = 2: the raw value the boolean decode must read as SAME. Native's shape fn sizes gradO at the
    // causal extent (calcOutSizePool3D's paddingMode == 2 branch), which is what the operands present.
    private static final long[] DECONV3D_GRAD_I = {1, 2, 4, 5, 6};
    private static final long[] DECONV3D_WEIGHTS = {3, 3, 3, 2, 3};
    private static final long DECONV3D_OUT_D = (4 + 2 - 1) / 2 + 1;   // causal extent, iD 4, kD 3, sD 2
    private static final long DECONV3D_OUT_H = (5 + 2 - 1) / 2 + 1;   // 4
    private static final long DECONV3D_OUT_W = (6 + 2 - 1) / 2 + 1;   // 4
    private static final long[] DECONV3D_GRAD_O = {1, 3, DECONV3D_OUT_D, DECONV3D_OUT_H, DECONV3D_OUT_W};
    private static final long[] DECONV3D_IARGS_SAME2 = {3, 3, 3, 2, 2, 2, 0, 0, 0, 1, 1, 1, 2};

    // deconv2d_tf: NCHW (iArg 9 absent), wFormat 0 (iArg 10 absent). Kernel 3, stride 2, isSameMode = 2.
    // calcOutDimConv treats 1 and 2 alike as SAME: ceil(i / s) = (i + s - 1) / s.
    private static final long[] DECONV2D_GRAD_I = {1, 2, 4, 5};
    private static final long[] DECONV2D_WEIGHTS = {3, 3, 2, 3};
    private static final long DECONV2D_OUT_H = (4 + 2 - 1) / 2;       // 2
    private static final long DECONV2D_OUT_W = (5 + 2 - 1) / 2;       // 3
    private static final long[] DECONV2D_GRAD_O = {1, 3, DECONV2D_OUT_H, DECONV2D_OUT_W};
    private static final long[] DECONV2D_IARGS_SAME2 = {3, 3, 2, 2, 0, 0, 1, 1, 2};

    /** The float operand values: every product and window sum is a small integer, exact in every dtype. */
    private static final double[] VALUES = {-2.0, -1.0, 1.0, 2.0};

    static Stream<Arguments> cases() {
        return BaseNd4jTestWithBackends.configs().flatMap(backend -> {
            String backendName = backend.get()[0].getClass().getSimpleName();
            List<Arguments> cases = new ArrayList<>();
            for (DataType dtype : DTYPES) {
                // The lane parity case at value 2 IS the discriminator: native decodes it boolean-SAME, so a
                // contract that read 2 as CAUSAL computed different padding and different bits (the SAME and
                // CAUSAL solvers differ at kernel 3, stride 2). Value 1 and value 2 present different gradO
                // shapes on this row (the shape helper alone takes the causal branch at 2), so they are not
                // directly comparable.
                cases.add(Arguments.of("lane/deconv3d_tf/same2/" + dtype + "/" + backendName,
                        (Proof) () -> assertLaneDeconv3D(dtype)));
                cases.add(Arguments.of("native/deconv2d_tf/same2-is-causal/" + dtype + "/" + backendName,
                        (Proof) () -> {
                            INDArray same2 = nativeDeconv2D(dtype, 2);
                            INDArray same1 = nativeDeconv2D(dtype, 1);
                            assertValueDiffers("deconv2d_tf's value 2 is native's CAUSAL branch", same1, same2);
                        }));
                cases.add(Arguments.of("lane/deconv2d_tf/same2/" + dtype + "/" + backendName,
                        (Proof) () -> assertLaneDeconv2D(dtype)));
            }
            return cases.stream();
        });
    }

    /** One proof of a case; it may throw whatever the lane execution throws. */
    interface Proof {
        void run() throws Exception;
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void sameModeTwoDecodesLikeTheRowsNative(String label, Proof proof) throws Exception {
        proof.run();
    }

    // --------------------------------------------------------------------------------------------- native oracle

    private static INDArray nativeDeconv3D(DataType dtype) throws Exception {
        INDArray[] inputs = deconv3DOperands(dtype);
        INDArray result = Nd4j.create(dtype, DECONV3D_GRAD_I);
        DynamicCustomOp op = DynamicCustomOp.builder("deconv3d_tf").addInputs(inputs).build();
        op.addIArgument(DECONV3D_IARGS_SAME2);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(inputs);
            ctx.setOutputArrays(result);
            ctx.setIArguments(DECONV3D_IARGS_SAME2);
            Nd4j.exec(op, ctx);
        }
        return result;
    }

    private static INDArray nativeDeconv2D(DataType dtype, int sameMode) throws Exception {
        INDArray[] inputs = deconv2DOperands(dtype);
        INDArray result = Nd4j.create(dtype, DECONV2D_GRAD_I);
        DynamicCustomOp op = DynamicCustomOp.builder("deconv2d_tf").addInputs(inputs).build();
        long[] iArgs = DECONV2D_IARGS_SAME2.clone();
        iArgs[8] = sameMode;
        op.addIArgument(iArgs);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(inputs);
            ctx.setOutputArrays(result);
            ctx.setIArguments(iArgs);
            Nd4j.exec(op, ctx);
        }
        return result;
    }

    private static INDArray[] deconv3DOperands(DataType dtype) {
        return new INDArray[] {Nd4j.createFromArray(new int[] {1, 2, 4, 5, 6}),
                values(DECONV3D_WEIGHTS, dtype), values(DECONV3D_GRAD_O, dtype)};
    }

    private static INDArray[] deconv2DOperands(DataType dtype) {
        return new INDArray[] {Nd4j.createFromArray(new int[] {1, 2, 4, 5}),
                values(DECONV2D_WEIGHTS, dtype), values(DECONV2D_GRAD_O, dtype)};
    }

    private static INDArray values(long[] shape, DataType dtype) {
        double[] values = new double[(int) Arrays.stream(shape).reduce(1, (a, b) -> a * b)];
        for (int i = 0; i < values.length; i++) values[i] = VALUES[i % VALUES.length];
        return Nd4j.createFromArray(values).castTo(dtype).reshape('c', shape);
    }

    // -------------------------------------------------------------------------------------------------- the lanes

    private static void assertLaneDeconv3D(DataType dtype) throws Exception {
        INDArray expected = nativeDeconv3D(dtype);
        int ran = 0;
        for (LaneUnderTest lane : LaneUnderTest.values()) {
            if (!lane.runnableHere()) continue;
            if (!lane.takes("deconv3d_tf", dtype)) continue;
            assertLaneMatchesNative(lane, "deconv3d_tf", deconv3DOperands(dtype), DECONV3D_IARGS_SAME2, dtype,
                    DECONV3D_GRAD_I, expected, lane + "/deconv3d_tf/same2/" + dtype);
            ran++;
        }
        assumeTrue(ran > 0, "no lane of this batch runs and takes deconv3d_tf at " + dtype);
    }

    private static void assertLaneDeconv2D(DataType dtype) throws Exception {
        INDArray expected = nativeDeconv2D(dtype, 2);
        int ran = 0;
        for (LaneUnderTest lane : LaneUnderTest.values()) {
            if (!lane.runnableHere()) continue;
            if (!lane.takes("deconv2d_tf", dtype)) continue;
            assertLaneMatchesNative(lane, "deconv2d_tf", deconv2DOperands(dtype), DECONV2D_IARGS_SAME2, dtype,
                    DECONV2D_GRAD_I, expected, lane + "/deconv2d_tf/same2/" + dtype);
            ran++;
        }
        assumeTrue(ran > 0, "no lane of this batch runs and takes deconv2d_tf at " + dtype);
    }

    /** The row forced into {@code lane}, bit-equal to native's own run, and proven to have been emitted there. */
    private static void assertLaneMatchesNative(LaneUnderTest lane, String row, INDArray[] inputs, long[] iArgs,
                                                DataType dtype, long[] outputShape, INDArray expected,
                                                String context) throws Exception {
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
                // Operand 0 is the INT32 gradIShape: a placeholder whose values key the segment, as the census samples it.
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
            String output = graphOp.outputVariable().name();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            INDArray actual = lane.executeInLane(sd, () -> sd.output(feeds, output).get(output), context);
            KernelCatalogComparison.assertBitExact(context, expected, actual);
            lane.assertEmittedInLane(sd.dsp(), row, DspDiagnostics.getJsonReport(), context);
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** The two runs differ in at least one stored value: the case discriminates the padding decode. */
    private static void assertValueDiffers(String context, INDArray expected, INDArray actual) {
        long differences = 0;
        for (long i = 0; i < expected.length(); ++i)
            if (Double.doubleToLongBits(expected.getDouble(i)) != Double.doubleToLongBits(actual.getDouble(i)))
                ++differences;
        assertTrue(differences > 0, context + ": the two runs are bit-identical, so the case does not discriminate");
    }
}
