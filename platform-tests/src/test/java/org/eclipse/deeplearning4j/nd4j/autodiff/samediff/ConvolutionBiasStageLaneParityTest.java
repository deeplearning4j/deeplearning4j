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
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.SConv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Lane parity for convolutions whose bias type is not the output's. Native (ops/declarable/helpers/
 * convolution_compute_target.h) computes a convolution in its compute target -- the output's type joined with the
 * data, the weights and the bias (convolution_output_type.h convolutionComputeType) -- adds the bias there at its own
 * value, and rounds into the output once: conv2d's GEMM result, deconv2d's columns and col2im image, and sconv2d's
 * depthwise product (outputDepth) are all in that type. The KernelSpec convolution schedules
 * (ConvolutionSchedule::computeType) compute in the same stage.
 *
 * <p>Cases, as (data, weights, bias): a wider bias (HALF, HALF, FLOAT and BFLOAT16, BFLOAT16, FLOAT: the optimizer's
 * fp16 weights beside a FLOAT32 bias), a narrower bias (FLOAT, FLOAT, HALF: an exact widening), a DOUBLE stage (FLOAT,
 * FLOAT, DOUBLE), the same-type control (HALF, HALF, HALF), and -- conv2d only, whose weights admit integers -- an
 * integer product beside a FLOAT bias of 0.5-offset values (INT32, INT32, FLOAT), which native's shape function makes
 * a FLOAT output computed in FLOAT (the integers summed in MmulHelper's FLOAT32 compute type).
 *
 * <p>Lanes: the CPU lanes (CPU_MLIR, TRITON on its CPU target, ONEDNN_GRAPH, OPENVINO, MLX) in the nd4j-native batch
 * and the CUDA lanes (NVRTC, PTX, TRITON, VULKAN) in theirs. {@link LaneUnderTest#requireRunnable} gates each lane: a
 * lane its own batch cannot run fails, every other batch skips it; Triton is gated on its availability, never on CUDA.
 * A case runs where the lane takes every storage type it uses ({@link LaneUnderTest#takes}, as
 * CausalConvCarriedLaneParityTest's mixed-storage cases), pinned EXCLUSIVE, so a plan-time decline of the mixed call
 * is red.
 *
 * <p>Expected before the fix: RED on every mixed case (the schedules declined a bias of another type and an integer
 * product into a float output; deconv2d added an unrounded bias to columns rounded to the output). With it: GREEN.
 */
class ConvolutionBiasStageLaneParityTest {

    private static final LaneUnderTest[] LANES = {LaneUnderTest.CPU_MLIR, LaneUnderTest.TRITON,
            LaneUnderTest.ONEDNN_GRAPH, LaneUnderTest.OPENVINO, LaneUnderTest.MLX, LaneUnderTest.NVRTC, LaneUnderTest.PTX,
            LaneUnderTest.VULKAN};

    /** (data, weights, bias) for every op. */
    private static final DataType[][] FLOAT_TYPES = {
            {DataType.HALF, DataType.HALF, DataType.FLOAT},
            {DataType.BFLOAT16, DataType.BFLOAT16, DataType.FLOAT},
            {DataType.FLOAT, DataType.FLOAT, DataType.HALF},
            {DataType.FLOAT, DataType.FLOAT, DataType.DOUBLE},
            {DataType.HALF, DataType.HALF, DataType.HALF},
    };

    private static final long BS = 2, IC = 3, IH = 5, IW = 5, K = 2, OC = 4, MC = 2;

    private static Stream<Arguments> floatCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (DataType[] types : FLOAT_TYPES)
                cases.add(Arguments.of(lane, types[0], types[1], types[2]));
        return cases.stream();
    }

    private static Stream<Arguments> lanes() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES) cases.add(Arguments.of(lane));
        return cases.stream();
    }

    @ParameterizedTest(name = "conv2d lane={0} data={1} weights={2} bias={3}")
    @MethodSource("floatCases")
    void conv2dComputesInTheStage(LaneUnderTest lane, DataType data, DataType weights, DataType bias) {
        laneParity(lane, sd -> conv2dCase(sd, data, weights, bias, false),
                "conv2d " + data + "/" + weights + "+" + bias);
    }

    /** INT32 data and weights with a FLOAT bias of 0.5-offset values: a FLOAT output computed in FLOAT. */
    @ParameterizedTest(name = "conv2d integer product lane={0}")
    @MethodSource("lanes")
    void conv2dIntegerProductWithAFloatBias(LaneUnderTest lane) {
        laneParity(lane, sd -> conv2dCase(sd, DataType.INT32, DataType.INT32, DataType.FLOAT, true),
                "conv2d INT32/INT32+FLOAT");
    }

    @ParameterizedTest(name = "deconv2d lane={0} data={1} weights={2} bias={3}")
    @MethodSource("floatCases")
    void deconv2dComputesInTheStage(LaneUnderTest lane, DataType data, DataType weights, DataType bias) {
        laneParity(lane, sd -> deconv2dCase(sd, data, weights, bias), "deconv2d " + data + "/" + weights + "+" + bias);
    }

    @ParameterizedTest(name = "sconv2d lane={0} data={1} weights={2} bias={3}")
    @MethodSource("floatCases")
    void sconv2dComputesInTheStage(LaneUnderTest lane, DataType data, DataType weights, DataType bias) {
        laneParity(lane, sd -> sconv2dCase(sd, data, weights, bias), "sconv2d " + data + "/" + weights + "+" + bias);
    }

    // ------------------------------------------------------------------ cases

    private static Conv2DConfig conv2dConfig() {
        return Conv2DConfig.builder().kH(K).kW(K).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).dataFormat(Conv2DConfig.NCHW).build();
    }

    /**
     * A float bias near 1024.5, which HALF and BFLOAT16 round, so a bias rounded to the output first differs from one
     * added at its own value; or, for the integer product, the 0.5-offset values -1.5, -0.5, 0.5, 2.5.
     */
    private static INDArray bias(DataType type, boolean halfOffsets) {
        if (halfOffsets) return Nd4j.createFromArray(new float[]{-1.5f, -0.5f, 0.5f, 2.5f}).castTo(type);
        return randomish(type, new long[]{OC}, 1024.5f);
    }

    private static INDArray operand(DataType type, long[] shape, float base) {
        return type.isIntType() ? smallIntegers(type, shape) : randomish(type, shape, base);
    }

    private static ConvCase conv2dCase(SameDiff sd, DataType data, DataType weights, DataType bias,
                                       boolean halfOffsets) {
        INDArray[] raw = {operand(data, new long[]{BS, IC, IH, IW}, 1f),
                operand(weights, new long[]{K, K, IC, OC}, 0.2f), bias(bias, halfOffsets)};
        Conv2D op = new Conv2D(sd, sd.constant("input", raw[0]), sd.constant("weights", raw[1]),
                sd.constant("bias", raw[2]), conv2dConfig());
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(), raw);
    }

    private static ConvCase deconv2dCase(SameDiff sd, DataType data, DataType weights, DataType bias) {
        // deconv2d weights [kH, kW, oC, iC] (deconv2d.cpp:47).
        INDArray[] raw = {randomish(data, new long[]{BS, IC, IH, IW}, 1f),
                randomish(weights, new long[]{K, K, OC, IC}, 0.2f), bias(bias, false)};
        DeConv2DConfig cfg = DeConv2DConfig.builder().kH(K).kW(K).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .isSameMode(false).dataFormat(DeConv2DConfig.NCHW).build();
        DeConv2D op = new DeConv2D(sd, sd.constant("input", raw[0]), sd.constant("weights", raw[1]),
                sd.constant("bias", raw[2]), cfg);
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(), raw);
    }

    private static ConvCase sconv2dCase(SameDiff sd, DataType data, DataType weights, DataType bias) {
        // sconv2d: depthwise weights [kH, kW, iC, mC], pointwise weights [1, 1, iC * mC, oC], bias [oC].
        INDArray[] raw = {randomish(data, new long[]{BS, IC, IH, IW}, 1f),
                randomish(weights, new long[]{K, K, IC, MC}, 0.2f),
                randomish(weights, new long[]{1, 1, IC * MC, OC}, 0.3f), bias(bias, false)};
        SConv2D op = new SConv2D(sd, sd.constant("input", raw[0]), sd.constant("depthWeights", raw[1]),
                sd.constant("pointWeights", raw[2]), sd.constant("bias", raw[3]), conv2dConfig());
        return new ConvCase(op.opName(), op.outputVariables(), op.iArgs(), op.bArgs(), raw);
    }

    // ------------------------------------------------------------------ shared machinery

    private static final class ConvCase {
        final String opName;
        final SDVariable[] outs;
        final long[] iArgs;
        final boolean[] bArgs;
        final INDArray[] rawInputs;

        ConvCase(String opName, SDVariable[] outs, long[] iArgs, boolean[] bArgs, INDArray[] rawInputs) {
            this.opName = opName;
            this.outs = outs;
            this.iArgs = iArgs;
            this.bArgs = bArgs;
            this.rawInputs = rawInputs;
        }
    }

    /** The output type native's own shape function gives the call: the dtype the lane is probed and bounded at. */
    private static DataType outputTypeOf(ConvCase c) {
        DynamicCustomOp probe = DynamicCustomOp.builder(c.opName).addInputs(c.rawInputs)
                .addIntegerArguments(c.iArgs).addBooleanArguments(c.bArgs).build();
        return Shape.dataType(Nd4j.getExecutioner().calculateOutputShape(probe).get(0).asLong());
    }

    private static void laneParity(LaneUnderTest lane, Function<SameDiff, ConvCase> build, String label) {
        lane.requireRunnable();
        INDArray expected = nativeEager(build);
        Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create()) {
            ConvCase c = build.apply(sd);
            DataType probeDtype = outputTypeOf(c);
            String context = label + " " + lane + " " + probeDtype;
            // A mixed-storage call runs where the lane takes each of its storage types (the census probes one type
            // per cell); there it must be admitted, which the EXCLUSIVE pin below enforces.
            Set<DataType> storage = new LinkedHashSet<>();
            for (INDArray input : c.rawInputs) storage.add(input.dataType());
            storage.add(probeDtype);
            for (DataType type : storage)
                assumeTrue(lane.takesCall(sd, c.opName, type), context + ": " + lane + " does not take " + c.opName
                        + " at " + type + " (" + lane.callVerdict(sd, c.opName, type) + "): "
                        + lane.callCause(sd, c.opName, type));
            sd.setGraphExecutionMode(lane.mode);
            String verdict = lane.callVerdict(sd, c.opName, probeDtype);
            assertNotEquals("DECLINE", verdict,
                    context + ": KernelSpec catalog declined " + c.opName + " (verdict=" + verdict + "): "
                            + lane.callCause(sd, c.opName, probeDtype));
            try (LaneUnderTest.LanePin pin = lane.pinBeforeFirstCompile(sd, context)) {
                // The plan's first, compiling call, before the contract selects the lane: an AUTO_MODE_TAGGED_AUDIT
                // lane (CPU_MLIR) asserts a compiled plan handle in selectForPlan, which only the first output()
                // creates (DspPlanCompilation; VendorLanePrecisionParityTest warms up the same way).
                try {
                    sd.output(Map.of(), c.outs[0].name());
                } catch (RuntimeException failure) {
                    throw pin.attributed(failure, null, context);
                }
                lane.assertCoverageContract(sd, c.opName, probeDtype,
                        () -> sd.output(Map.of(), c.outs[0].name()),
                        out -> KernelCatalogComparison.assertEngineConvolutionContractionBound(
                                lane.coverageEngineName, c.opName, c.iArgs, c.bArgs, probeDtype, context,
                                c.rawInputs, expected, out.get(c.outs[0].name()).dup(), 0),
                        context);
            }
        } finally {
            restoreEnvironment.run();
        }
    }

    /** Pure native reference: DSP off, platform helpers off -- the native op body only. */
    private static INDArray nativeEager(Function<SameDiff, ConvCase> build) {
        boolean dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        Environment env = Nd4j.getEnvironment();
        boolean helpersWereAllowed = env.helpersAllowed();
        InferenceSession.setDynamicShapePlanEnabled(false);
        env.allowHelpers(false);
        try (SameDiff sd = SameDiff.create()) {
            ConvCase c = build.apply(sd);
            return sd.output(Map.of(), c.outs[0].name()).get(c.outs[0].name()).dup();
        } finally {
            env.allowHelpers(helpersWereAllowed);
            InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
        }
    }

    private static INDArray randomish(DataType dtype, long[] shape, float base) {
        long n = 1;
        for (long d : shape) n *= d;
        float[] data = new float[(int) n];
        for (int i = 0; i < n; i++) {
            data[i] = base + i * 0.37f - (i % 3) * 0.11f;
        }
        return Nd4j.createFromArray(data).reshape(shape).castTo(dtype);
    }

    /** Small varying integers in [-3, 3]: every product and sum is exact in FLOAT32, native's compute type here. */
    private static INDArray smallIntegers(DataType dtype, long[] shape) {
        long n = 1;
        for (long d : shape) n *= d;
        float[] data = new float[(int) n];
        for (int i = 0; i < n; i++) data[i] = (i * 5 % 7) - 3;
        return Nd4j.createFromArray(data).reshape(shape).castTo(dtype);
    }
}
