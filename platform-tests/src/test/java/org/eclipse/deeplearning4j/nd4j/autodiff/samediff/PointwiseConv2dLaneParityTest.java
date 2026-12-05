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
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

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
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Lane parity for {@code pointwise_conv2d}, which is a RowGraph composite: one conv2d row call
 * ({@code kPointwiseConv2dGraph} / {@code kPointwiseConv2dBiasGraph}, impl/RowGraph.cpp) with the
 * 1x1 geometry as literals, and the layout and wFormat taken from the op's own iArgs.
 *
 * <p>The batch-3 NCHW cases are the streamed lanes' staged GEMM, case (c) of
 * {@code convolutionGemmNeedsStaging}. Each runs its conv2d part as a CONTRACT into scratch
 * followed by an epilogue, and that part is flattened into the composite row's stages by
 * {@code appendPartStages} (RowDispatchStages.cpp). Before that flattening, the stage planner
 * declined such a part with "staged part p is not a single-stage program". On TRITON and VULKAN,
 * every wFormat-0 case also asserts the conv2d part's GEMM was admitted, through the same DSP
 * COMPILE ring line {@code ConvGemmLaneParityTest} reads.
 *
 * <p>Every case follows {@code ConvGemmLaneParityTest}'s contract:
 * <ul>
 *   <li>the native reference runs with helpers off and DSP off;</li>
 *   <li>the census must not decline the cell;</li>
 *   <li>execution is pinned to the lane and proven to have run there;</li>
 *   <li>the result is held to the engine's convolution contraction bound (bit-exact when the
 *       engine and native fold in one order).</li>
 * </ul>
 *
 * <p>Every operand of pointwise_conv2d is a value input converted to the output type before the
 * body runs (pointwiseConv2d.cpp:90, ADR-0131). The mixed cases prove that the RowGraph's input
 * casts state that same conversion. Integer-output cells are admitted: the RowGraph converts every
 * operand to the integer join (pointwiseConv2dDomain, RowGraph.cpp) and the row carries the
 * {@code integral} signature (KernelSpecOpTable.cpp). {@link #integerCellLaneParity} holds every
 * admitted integer cell to native bit for bit: its operands are small enough that no sum
 * overflows, and integer addition is exact in any fold order.
 */
class PointwiseConv2dLaneParityTest {

    private static final String OP = "pointwise_conv2d";
    private static final LaneUnderTest[] LANES =
            {LaneUnderTest.NVRTC, LaneUnderTest.PTX, LaneUnderTest.TRITON, LaneUnderTest.VULKAN};
    private static final DataType[] FLOAT_DTYPES =
            {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE};
    private static final DataType[] INTEGER_DTYPES = {DataType.INT8, DataType.INT32, DataType.INT64};
    /** pointwise_conv2d's iArg 0: 0 = NCHW, 1 = NHWC (pointwiseConv2d.cpp:57). */
    private static final int NCHW = 0, NHWC = 1;
    private static final long IC = 5, IH = 3, IW = 4, OC = 6;
    private static final String[] NAMES = {"input", "weights", "bias"};

    /**
     * Every bias form native admits: absent, or rank <= 2 with length oC (pointwiseConv2d.cpp:44-47, :71-75). Each
     * reaches its own RowGraph alternative (kPointwiseConv2dBiasGraph, kPointwiseConv2dBiasRank2Graph,
     * kPointwiseConv2dBiasScalarGraph); SCALAR needs oC == 1.
     */
    enum BiasForm {
        NONE, VECTOR, ROW, COLUMN, SCALAR;

        long[] shape(long oc) {
            switch (this) {
                case VECTOR: return new long[]{oc};
                case ROW: return new long[]{1, oc};
                case COLUMN: return new long[]{oc, 1};
                case SCALAR: return new long[]{};
                default: throw new IllegalStateException("no bias");
            }
        }
    }

    private static Stream<Arguments> floatCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (DataType dtype : FLOAT_DTYPES)
                for (int layout : new int[]{NCHW, NHWC})
                    for (int wFormat = 0; wFormat <= 2; wFormat++)
                        for (BiasForm bias : new BiasForm[]{BiasForm.NONE, BiasForm.VECTOR, BiasForm.ROW, BiasForm.COLUMN})
                            for (long batch : new long[]{1, 3})
                                cases.add(Arguments.of(lane, dtype, layout, wFormat, bias, batch));
        return cases.stream();
    }

    @ParameterizedTest(name = "lane={0} dtype={1} layout={2} wFormat={3} bias={4} batch={5}")
    @MethodSource("floatCases")
    void pointwiseLaneParity(LaneUnderTest lane, DataType dtype, int layout, int wFormat, BiasForm bias, long batch) {
        String label = OP + " " + (layout == NCHW ? "NCHW" : "NHWC") + " wFormat=" + wFormat + " bias=" + bias
                + " batch=" + batch;
        laneParity(lane, dtype, sd -> pointwiseCase(sd, dtype, dtype, batch, layout, wFormat, bias, OC), label,
                wFormat == 0);
    }

    private static Stream<Arguments> scalarBiasCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (DataType dtype : FLOAT_DTYPES)
                for (int layout : new int[]{NCHW, NHWC})
                    cases.add(Arguments.of(lane, dtype, layout));
        return cases.stream();
    }

    /** A scalar bias with one output channel, kPointwiseConv2dBiasScalarGraph's form; batch 3. */
    @ParameterizedTest(name = "scalar bias lane={0} dtype={1} layout={2}")
    @MethodSource("scalarBiasCases")
    void scalarBiasWithOneOutputChannel(LaneUnderTest lane, DataType dtype, int layout) {
        String label = OP + " " + (layout == NCHW ? "NCHW" : "NHWC") + " scalar bias oC=1";
        laneParity(lane, dtype, sd -> pointwiseCase(sd, dtype, dtype, 3, layout, 0, BiasForm.SCALAR, 1), label, false);
    }

    /** Operand types whose join is a float type: (input, weights). */
    private static final DataType[][] MIXED = {
            {DataType.HALF, DataType.FLOAT},
            {DataType.FLOAT, DataType.BFLOAT16},
            {DataType.BFLOAT16, DataType.DOUBLE},
            {DataType.INT32, DataType.FLOAT},
    };

    private static Stream<Arguments> mixedCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (int m = 0; m < MIXED.length; m++)
                for (BiasForm bias : new BiasForm[]{BiasForm.NONE, BiasForm.VECTOR})
                    cases.add(Arguments.of(lane, MIXED[m][0], MIXED[m][1], bias));
        return cases.stream();
    }

    @ParameterizedTest(name = "mixed lane={0} input={1} weights={2} bias={3}")
    @MethodSource("mixedCases")
    void mixedValueInputsComputeInTheOutputType(LaneUnderTest lane, DataType inputType, DataType weightsType,
                                                BiasForm bias) {
        String label = OP + " mixed " + inputType + "x" + weightsType + " bias=" + bias;
        INDArray[] raw = rawInputs(inputType, weightsType, 3, NCHW, 0, bias, OC);
        DataType outputType = outputTypeOf(raw, new long[]{NCHW, 0});
        laneParity(lane, outputType, sd -> pointwiseCase(sd, inputType, weightsType, 3, NCHW, 0, bias, OC), label,
                false);
    }

    private static Stream<Arguments> integerCells() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (DataType dtype : INTEGER_DTYPES)
                for (int layout : new int[]{NCHW, NHWC})
                    for (BiasForm bias : new BiasForm[]{BiasForm.NONE, BiasForm.VECTOR})
                        cases.add(Arguments.of(lane, dtype, layout, bias));
        return cases.stream();
    }

    /**
     * An integer input and integer weights: the output is their integer join, the type of every operand inside the
     * GEMM (pointwiseConv2dDomain). A cell the census admits runs on the lane and matches native bit for bit. A cell
     * it does not admit runs the native op, which carries no lane assertion (ADR-0168 section 8).
     */
    @ParameterizedTest(name = "integer cell lane={0} dtype={1} layout={2} bias={3}")
    @MethodSource("integerCells")
    void integerCellLaneParity(LaneUnderTest lane, DataType dtype, int layout, BiasForm bias) {
        lane.requireRunnable();
        if (!lane.takes(OP, dtype)) return;
        String label = OP + " integer " + (layout == NCHW ? "NCHW" : "NHWC") + " bias=" + bias;
        runOnLane(lane, dtype, sd -> pointwiseCase(sd, dtype, dtype, 3, layout, 0, bias, OC), label, true);
    }

    // ------------------------------------------------------------------ cases

    private static final class PointwiseCase {
        final SDVariable[] outs;
        final long[] iArgs;
        final INDArray[] rawInputs;

        PointwiseCase(SDVariable[] outs, long[] iArgs, INDArray[] rawInputs) {
            this.outs = outs;
            this.iArgs = iArgs;
            this.rawInputs = rawInputs;
        }
    }

    /** Weights per wFormat (pointwiseConv2d.cpp:33): 0 [1,1,iC,oC], 1 [oC,iC,1,1], 2 [oC,1,1,iC]. */
    private static long[] weightsShape(int wFormat, long oc) {
        switch (wFormat) {
            case 0: return new long[]{1, 1, IC, oc};
            case 1: return new long[]{oc, IC, 1, 1};
            case 2: return new long[]{oc, 1, 1, IC};
            default: throw new IllegalArgumentException("wFormat " + wFormat);
        }
    }

    private static INDArray[] rawInputs(DataType inputType, DataType weightsType, long batch, int layout, int wFormat,
                                        BiasForm bias, long oc) {
        long[] inputShape = layout == NCHW ? new long[]{batch, IC, IH, IW} : new long[]{batch, IH, IW, IC};
        INDArray input = randomish(inputType, inputShape, 1f);
        INDArray weights = randomish(weightsType, weightsShape(wFormat, oc), 0.2f);
        if (bias == BiasForm.NONE) return new INDArray[]{input, weights};
        return new INDArray[]{input, weights, randomish(weightsType, bias.shape(oc), 0.05f)};
    }

    /** The output type native's own shape function gives the call (matmulOutputType, then the output rule). */
    private static DataType outputTypeOf(INDArray[] raw, long[] iArgs) {
        DynamicCustomOp probe = DynamicCustomOp.builder(OP).addInputs(raw).addIntegerArguments(iArgs).build();
        // calculateOutputShape returns shape-info buffers: their own dataType() is LONG, the described type is inside.
        return Shape.dataType(Nd4j.getExecutioner().calculateOutputShape(probe).get(0).asLong());
    }

    private static PointwiseCase pointwiseCase(SameDiff sd, DataType inputType, DataType weightsType, long batch,
                                               int layout, int wFormat, BiasForm bias, long oc) {
        INDArray[] raw = rawInputs(inputType, weightsType, batch, layout, wFormat, bias, oc);
        long[] iArgs = {layout, wFormat};
        DataType outputType = outputTypeOf(raw, iArgs);
        SDVariable[] args = new SDVariable[raw.length];
        for (int i = 0; i < raw.length; i++) args[i] = sd.constant(NAMES[i], raw[i]);
        DynamicCustomOp op = new DynamicCustomOp(OP, sd, args) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
                return Collections.singletonList(outputType);
            }
        };
        op.addIArgument(iArgs);
        return new PointwiseCase(op.outputVariables(), iArgs, raw);
    }

    // ------------------------------------------------------------------ shared machinery

    /**
     * One case on one lane. On TRITON and VULKAN, {@code assertGemm} additionally requires every
     * admission of the conv2d part's groups==1 GEMM to be in the mode the lane's table implies:
     * EMIT when its CONTRACT covers {@code probeDtype} ({@link LaneUnderTest#tensorOpEmitsCovering}),
     * EXPAND otherwise. It is never satisfied by a decline to the MAC loop.
     */
    private static void laneParity(LaneUnderTest lane, DataType probeDtype, Function<SameDiff, PointwiseCase> build,
                                   String label, boolean assertGemm) {
        lane.requireRunnable();
        if (!assertGemm || (lane != LaneUnderTest.TRITON && lane != LaneUnderTest.VULKAN)) {
            runOnLane(lane, probeDtype, build, label, false);
            return;
        }
        boolean expectEmit = lane.tensorOpEmitsCovering("CONTRACT", probeDtype);
        try (DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.COMPILE)) {
            DspDiagnostics.clear();
            runOnLane(lane, probeDtype, build, label, false);
            String report = DspDiagnostics.getJsonReport();
            String expected = expectEmit ? "GEMM admitted (EMIT)" : "GEMM admitted (EXPAND)";
            String unexpected = expectEmit ? "GEMM admitted (EXPAND)" : "GEMM admitted (EMIT)";
            assertTrue(report.contains(expected) && !report.contains(unexpected),
                    label + " " + lane + " " + probeDtype + ": expected the conv2d part's GEMM CONTRACT to be "
                            + (expectEmit ? "EMITted" : "EXPANDed") + " at every admission -- diagnostics ring: "
                            + report);
        }
    }

    /**
     * {@code exact}: the lane's result must equal native's bit for bit (an integer GEMM whose sums do not overflow);
     * otherwise it is held to the engine's convolution contraction bound.
     */
    private static void runOnLane(LaneUnderTest lane, DataType probeDtype, Function<SameDiff, PointwiseCase> build,
                                  String label, boolean exact) {
        String context = label + " " + lane + " " + probeDtype;
        INDArray expected = nativeEager(build);
        // Triton's section router leaves a CONVOLUTION section native-ordered unless the category is opted in
        // (LaneUnderTest#applyEnvironment).
        Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create()) {
            PointwiseCase c = build.apply(sd);
            sd.setGraphExecutionMode(lane.mode);
            String verdict = lane.callVerdict(sd, OP, probeDtype);
            assertNotEquals("DECLINE", verdict, context + ": KernelSpec catalog declined " + OP + " (verdict="
                    + verdict + "): " + lane.callCause(sd, OP, probeDtype));
            try (LaneUnderTest.LanePin pin = lane.pinBeforeFirstCompile(sd, context)) {
                lane.assertCoverageContract(sd, OP, probeDtype,
                        () -> sd.output(Map.of(), c.outs[0].name()),
                        out -> {
                            INDArray actual = out.get(c.outs[0].name()).dup();
                            if (exact) {
                                KernelCatalogComparison.assertBitExact(context, expected, actual);
                            } else {
                                KernelCatalogComparison.assertEngineConvolutionContractionBound(
                                        lane.coverageEngineName, OP, c.iArgs, new boolean[0], probeDtype, context,
                                        c.rawInputs, expected, actual, 0);
                            }
                        },
                        context);
            }
        } finally {
            restoreEnvironment.run();
        }
    }

    /** Pure native reference: DSP off, platform helpers off -- the native op body only. */
    private static INDArray nativeEager(Function<SameDiff, PointwiseCase> build) {
        boolean dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        Environment env = Nd4j.getEnvironment();
        boolean helpersWereAllowed = env.helpersAllowed();
        InferenceSession.setDynamicShapePlanEnabled(false);
        env.allowHelpers(false);
        try (SameDiff sd = SameDiff.create()) {
            PointwiseCase c = build.apply(sd);
            return sd.output(Map.of(), c.outs[0].name()).get(c.outs[0].name()).dup();
        } finally {
            env.allowHelpers(helpersWereAllowed);
            InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
        }
    }

    /**
     * A varying fill. An integer type holds values in [-2, 2]: a pointwise sum of IC products of two such values,
     * plus such a bias, stays far inside INT8, so an integer GEMM is exact in any fold order.
     */
    private static INDArray randomish(DataType dtype, long[] shape, float base) {
        boolean integer = dtype.isIntType();
        if (shape.length == 0) return Nd4j.scalar(integer ? 1f : base).castTo(dtype);
        long n = 1;
        for (long d : shape) n *= d;
        float[] data = new float[(int) n];
        for (int i = 0; i < n; i++) {
            data[i] = integer ? (i % 5) - 2 : base + i * 0.37f - (i % 3) * 0.11f;
        }
        return Nd4j.createFromArray(data).reshape(shape).castTo(dtype);
    }
}
