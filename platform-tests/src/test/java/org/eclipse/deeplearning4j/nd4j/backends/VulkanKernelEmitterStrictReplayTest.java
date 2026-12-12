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
package org.eclipse.deeplearning4j.nd4j.backends;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.buffer.HalfPrecisionRounding;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BiasAdd;
import org.nd4j.linalg.api.ops.impl.broadcast.BiasAddGrad;
import org.nd4j.linalg.api.ops.impl.reduce.bp.CumSumBp;
import org.nd4j.linalg.api.ops.impl.reduce.custom.LogSumExp;
import org.nd4j.linalg.api.ops.impl.reduce.floating.Norm1;
import org.nd4j.linalg.api.ops.impl.reduce.floating.Norm2;
import org.nd4j.linalg.api.ops.impl.layers.convolution.BatchNorm;
import org.nd4j.linalg.api.ops.impl.scalar.PRelu;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Einsum;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FlashAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ApplyAlibi;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedBiasDropoutResidual;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedElementwiseChain;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedMRoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GroupedQueryAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LogSoftMax;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MaximumBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MeanSquare;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MinimumBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SiluAndMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.VisionEmbeddingMerge;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SwiGLU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GeGLU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ReGLU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Scale;
import org.nd4j.linalg.api.ops.impl.transforms.custom.AddInplace;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SquaredReLUBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SquaredReLU;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.HardSigmoidBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SiLU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SiLUBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGELU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGELUBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ThresholdRelu;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.ThresholdReluBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.RectifiedTanhBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.Relu6Derivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.TanhDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SigmoidDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.EluBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SeluBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LRelu;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.LeakyReLUBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftPlusBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftSignBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.HardTanhBp;
import org.nd4j.linalg.api.ops.impl.scalar.RectifiedLinearDerivative;
import org.nd4j.linalg.api.ops.impl.scalar.RectifiedLinear;
import org.nd4j.linalg.api.ops.impl.scalar.LeakyReLU;
import org.nd4j.linalg.api.ops.impl.scalar.Relu6;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Tanh;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Sigmoid;
import org.nd4j.linalg.api.ops.impl.transforms.strict.SELU;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ELU;
import org.nd4j.linalg.api.ops.impl.transforms.strict.SoftSign;
import org.nd4j.linalg.api.ops.impl.transforms.strict.HardTanh;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Log1p;
import org.nd4j.linalg.api.ops.impl.transforms.same.Square;
import org.nd4j.linalg.api.ops.impl.transforms.same.Min;
import org.nd4j.linalg.api.ops.impl.transforms.same.Max;
import org.nd4j.linalg.api.ops.impl.transforms.same.Floor;
import org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByValue;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.AddOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.SubOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.MulOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.DivOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FloorModOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.ModOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FloorDivOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RDivOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RSubOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.SquaredDifferenceOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Pow;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ATan2;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Assign;
import org.nd4j.linalg.api.ops.impl.transforms.custom.EqualTo;
import org.nd4j.linalg.api.ops.impl.transforms.custom.NotEqualTo;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LessThan;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GreaterThan;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LessThanOrEqual;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GreaterThanOrEqual;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LogicalAnd;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LogicalOr;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LogicalXor;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ShiftBits;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RShiftBits;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CyclicShiftBits;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CyclicRShiftBits;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SwishMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SwishMulBp;
import org.nd4j.linalg.api.ops.impl.reduce.custom.ReduceVariance;
import org.nd4j.linalg.api.ops.impl.reduce.custom.ReduceStDev;
import org.nd4j.linalg.api.ops.impl.reduce.floating.ReduceNormMax;
import org.nd4j.linalg.api.ops.impl.reduce.floating.SquaredNorm;
import org.nd4j.linalg.api.ops.impl.reduce.same.Sum;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMax;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMin;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgAmax;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgAmin;
import org.nd4j.linalg.api.ops.impl.reduce.bp.SumBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.MeanBp;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.StopGradient;
import org.nd4j.linalg.api.ops.impl.transforms.same.IdentityBp;
import org.nd4j.linalg.api.ops.impl.transforms.IdentityN;
import org.nd4j.linalg.api.ops.custom.LinearCopy;
import org.nd4j.linalg.api.ops.impl.broadcast.BiasAddGrad;
import org.nd4j.linalg.api.ops.impl.shape.FillAs;
import org.nd4j.linalg.api.ops.impl.shape.OnesAs;
import org.nd4j.linalg.api.ops.custom.Triu;
import org.nd4j.linalg.api.ops.custom.TriuBp;
import org.nd4j.linalg.api.ops.impl.shape.Shape;
import org.nd4j.linalg.api.ops.impl.shape.OneHot;
import org.nd4j.linalg.api.ops.impl.shape.Linspace;
import org.nd4j.linalg.api.ops.impl.shape.Eye;
import org.nd4j.linalg.api.ops.random.impl.Range;
import org.nd4j.linalg.api.ops.impl.shape.Rank;
import org.nd4j.linalg.api.ops.impl.shape.SizeAt;
import org.nd4j.linalg.api.ops.impl.shape.Size;
import org.nd4j.linalg.api.ops.impl.transforms.dtype.MinMaxDataType;
import org.nd4j.linalg.api.ops.impl.shape.Split;
import org.nd4j.linalg.api.ops.impl.shape.Unstack;
import org.nd4j.linalg.api.ops.impl.shape.GatherNd;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.EmbeddingLookup;
import org.nd4j.enums.PartitionMode;
import org.nd4j.linalg.api.ops.impl.transforms.strict.HardSigmoid;
import org.nd4j.linalg.api.ops.impl.transforms.strict.RectifiedTanh;
import org.nd4j.linalg.api.ops.impl.transforms.strict.RationalTanh;
import org.nd4j.linalg.api.ops.impl.shape.Tile;
import org.nd4j.linalg.api.ops.impl.shape.Repeat;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Reverse;
import org.nd4j.linalg.api.ops.custom.Roll;
import org.nd4j.linalg.api.ops.impl.shape.Slice;
import org.nd4j.linalg.api.ops.impl.shape.StridedSlice;
import org.nd4j.linalg.api.ops.impl.shape.Stack;
import org.nd4j.linalg.api.ops.custom.WinPart;
import org.nd4j.linalg.api.ops.custom.WinUnpart;
import org.nd4j.linalg.api.ops.impl.shape.ReshapeNoCopy;
import org.nd4j.linalg.api.ops.impl.shape.Squeeze;
import org.nd4j.linalg.api.ops.impl.shape.ExpandDims;
import org.nd4j.linalg.api.ops.impl.shape.Reshape;
import org.nd4j.linalg.api.ops.custom.Flatten;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastTo;
import org.nd4j.linalg.api.ops.impl.shape.SplitV;
import org.nd4j.linalg.api.ops.impl.shape.Create;
import org.nd4j.linalg.api.ops.impl.reduce.NormalizeMoments;
import org.nd4j.linalg.api.ops.impl.reduce.custom.BatchMmul;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterNd;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterNdAdd;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterNdSub;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterAdd;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterSub;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterMul;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterDiv;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterMax;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterMin;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterUpdate;
import org.nd4j.linalg.api.ops.impl.scatter.LegacyScatterUpdate;
import org.nd4j.linalg.api.ops.impl.updaters.SgdUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.AdaGradUpdater;
import org.nd4j.linalg.api.ops.custom.MatrixBandPart;
import org.nd4j.linalg.api.ops.impl.transforms.dtype.Cast;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SoftMax;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LayerNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedLayerNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedLayerNormBp;
import org.nd4j.linalg.api.ops.impl.shape.Gather;
import org.nd4j.linalg.api.ops.impl.shape.Concat;
import org.nd4j.linalg.api.ops.impl.shape.Transpose;
import org.nd4j.linalg.api.ops.impl.shape.Permute;
import org.nd4j.linalg.api.ops.impl.broadcast.BiasAdd;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SkipRmsNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormLinear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGemmSwiglu;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRmsNormSwiGLU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPEBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RoPEBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Zeta;
import org.nd4j.linalg.api.ops.custom.Polygamma;
import org.nd4j.linalg.api.ops.random.custom.RandomBernoulli;
import org.nd4j.linalg.api.ops.random.custom.DistributionUniform;
import org.nd4j.linalg.api.ops.random.custom.RandomNormal;
import org.nd4j.linalg.api.ops.random.custom.RandomExponential;

import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FModOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RealDivOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RemainderOp;
import org.nd4j.linalg.api.ops.impl.transforms.same.Cube;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Rint;
import org.nd4j.linalg.api.ops.impl.transforms.strict.SoftPlus;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.DoubleBinaryOperator;
import java.util.function.DoubleUnaryOperator;
import java.util.function.IntFunction;
import java.util.function.LongPredicate;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Strict, emitter-owned Vulkan coverage tests.
 *
 * <p>Every case is a one-op SameDiff graph. A passing nonconstant case proves
 * that the named descriptor was captured into one real Vulkan compute dispatch,
 * replayed with changed input data, and never executed through slot-by-slot or
 * fallback mode. Zero-input constants prove the same capture dispatch before
 * entering the framework's frozen-constant state. Numerical references are
 * deliberately pure Java and do not call another ND4J implementation of the op.</p>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan kernel emitters: strict real-pipeline capture/replay")
public class VulkanKernelEmitterStrictReplayTest {

    private static final String VULKAN_BINDINGS_CLASS =
            "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan";
    private static final String OUTPUT = "out";
    private static final int REPLAY_STEPS = 24;
    private static final float ABS_TOL = 5.0e-4f;
    private static final float REL_TOL = 5.0e-4f;

    // Canonical FusedElemOp values accepted by the Vulkan descriptor validator.
    private static final int[] ACCEPTED_CHAIN_CODES = acceptedChainCodes();

    private static NativeOps nativeOps;
    private static int selectedDeviceId;
    private static String selectedDeviceName;
    private static boolean mlirEnabled;

    @BeforeAll
    static void setupVulkan() {
        assertNotNull(Nd4j.getBackend(),
                "The Vulkan test profile did not initialize an ND4J backend");
        NativeOps activeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertNotNull(activeOps, "The Vulkan test profile did not initialize NativeOps");
        assertEquals(VULKAN_BINDINGS_CLASS, activeOps.getClass().getName(),
                "The strict Vulkan suite must run through the tooling-selected Vulkan backend");

        MultiBackendNativeOpsHolder holder = MultiBackendNativeOpsHolder.getInstance();
        nativeOps = holder.getOpsForDeviceType(DeviceType.VULKAN_GPU);
        assertSame(activeOps, nativeOps,
                "NativeOpsHolder and the multi-backend registry must share one Vulkan binding");

        VulkanTestDevices.Selection selection = VulkanTestDevices.select(nativeOps);
        assertNotNull(selection, "Strict Vulkan emitter tests require an enumerated Vulkan device");
        selectedDeviceId = selection.deviceId();
        selectedDeviceName = selection.deviceName();
        selection.activate();

        mlirEnabled = Nd4j.getEnvironment().isMlirEnabled();
        assertTrue(mlirEnabled,
                "Strict Vulkan kernel-emitter tests require HAVE_MLIR=1");
        assertEquals("VULKAN",
                System.getProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE),
                "Run strict emitter tests with -Dnd4j.dsp.graphExecutionMode=VULKAN");

        log.info("Strict Vulkan emitter tests selected device[{}]='{}'",
                selectedDeviceId, selectedDeviceName);
    }

    @Test
    @DisplayName("fused_elementwise_chain: every accepted opcode is one real replayed pipeline")
    void fusedElementwiseAcceptedOpcodesCreateSinglePipelinesAndReplay() {
        assertEquals(47, ACCEPTED_CHAIN_CODES.length,
                "The test catalogue must track every accepted fused-chain opcode");

        for (int code : ACCEPTED_CHAIN_CODES) {
            final boolean binary = isBinaryChainCode(code);
            final List<InputSpec> inputs = new ArrayList<>();
            inputs.add(new InputSpec("x", new long[]{2, 3, 4},
                    step -> chainPrimary(code, step, 24)));
            if (binary) {
                inputs.add(new InputSpec("rhs", new long[]{2, 3, 4},
                        step -> chainSecondary(code, step, 24)));
            }

            runStrictSingleDispatch(
                    "fused_elementwise_chain opcode=" + code,
                    "fused_elementwise_chain",
                    inputs,
                    (sd, variables) -> {
                        SDVariable[] secondary = binary
                                ? new SDVariable[]{variables.get("rhs")}
                                : new SDVariable[0];
                        FusedElementwiseChain op = new FusedElementwiseChain(
                                sd, variables.get("x"), secondary, new int[]{code});
                        if (code == 30) {
                            op.addTArgument(-0.75, 0.625);
                        }
                        return op.outputVariable();
                    },
                    step -> {
                        float[][] values = binary
                                ? new float[][]{
                                        chainPrimary(code, step, 24),
                                        chainSecondary(code, step, 24)}
                                : new float[][]{chainPrimary(code, step, 24)};
                        return applyChain(values, new int[]{code}, -0.75f, 0.625f);
                    },
                    ABS_TOL,
                    REL_TOL);
        }
    }

    @Test
    @DisplayName("fused_elementwise_chain: an eight-step chain stays one dispatch")
    void fusedElementwiseMaximumEightStepChainCreatesOnePipeline() {
        final int[] codes = {0, 10, 2, 20, 18, 38, 39, 42};
        final List<InputSpec> inputs = List.of(
                new InputSpec("x", new long[]{2, 3, 4},
                        step -> generalValues(step, 24, 0.19f, -1.1f)),
                new InputSpec("addend", new long[]{2, 3, 4},
                        step -> generalValues(step + 3, 24, 0.07f, -0.2f)),
                new InputSpec("factor", new long[]{2, 3, 4},
                        step -> generalValues(step + 5, 24, 0.03f, 0.55f)),
                new InputSpec("threshold", new long[]{2, 3, 4},
                        step -> chainSecondary(42, step, 24)));

        runStrictSingleDispatch(
                "fused_elementwise_chain eight-step maximum",
                "fused_elementwise_chain",
                inputs,
                (sd, variables) -> new FusedElementwiseChain(
                        sd,
                        variables.get("x"),
                        new SDVariable[]{variables.get("addend"), variables.get("factor"),
                                variables.get("threshold")},
                        codes).outputVariable(),
                step -> applyChain(
                        new float[][]{
                                generalValues(step, 24, 0.19f, -1.1f),
                                generalValues(step + 3, 24, 0.07f, -0.2f),
                                generalValues(step + 5, 24, 0.03f, 0.55f),
                                chainSecondary(42, step, 24)},
                        codes, 0.0f, 0.0f),
                8.0e-4f,
                8.0e-4f);
    }

    @Test
    @DisplayName("swiglu/geglu/reglu: standalone GLU emitters each replay one pipeline")
    void standaloneGluVariantsCreateSinglePipelinesAndReplay() {
        for (String opName : new String[]{"swiglu", "geglu", "reglu"}) {
            final int length = 2 * 3 * 8;
            final List<InputSpec> inputs = Collections.singletonList(
                    new InputSpec("x", new long[]{2, 3, 8},
                            step -> generalValues(step, length, 0.11f, -1.15f)));

            runStrictSingleDispatch(
                    opName + " rank-3",
                    opName,
                    inputs,
                    (sd, variables) -> ("swiglu".equals(opName) ? new SwiGLU(sd, variables.get("x"))
                            : "geglu".equals(opName) ? new GeGLU(sd, variables.get("x"))
                            : new ReGLU(sd, variables.get("x"))).outputVariable(),
                    step -> gluOracle(
                            generalValues(step, length, 0.11f, -1.15f),
                            2 * 3, 4, opName),
                    ABS_TOL,
                    REL_TOL);
        }
    }

    @Test
    @DisplayName("reglu: grid-stride launch stays correct past the legacy 65535 single-invocation dispatch limit")
    void regluGridStrideCoversOutputBeyondLegacyDispatchLimit() {
        // Before the grid-stride conversion this lowering opened its gpu.launch with
        // gridX == total output elements and blockSize == (1,1,1): one invocation per
        // workgroup. That cannot express a dispatch once total exceeds a device's
        // maxComputeWorkGroupCount[0] (commonly 65535), and is also terrible occupancy
        // below that limit. rows * halfWidth below is chosen to clear 65535 so this
        // exercises beginElementwiseGridStride + the recorder-stamped
        // nd4j.workgroup_size, not just the small rank-3 shape already covered above.
        final int rows = 9000;
        final int halfWidth = 8;
        final int length = rows * halfWidth * 2;
        assertTrue(rows * halfWidth > 65535,
                "test fixture must exceed the legacy single-invocation dispatch limit");
        final List<InputSpec> inputs = Collections.singletonList(
                new InputSpec("x", new long[]{rows, halfWidth * 2},
                        step -> generalValues(step, length, 0.11f, -1.15f)));

        runStrictSingleDispatch(
                "reglu large grid-stride output (" + (rows * halfWidth) + " elements)",
                "reglu",
                inputs,
                (sd, variables) -> new ReGLU(sd, variables.get("x")).outputVariable(),
                step -> gluOracle(
                        generalValues(step, length, 0.11f, -1.15f),
                        rows, halfWidth, "reglu"),
                DataType.FLOAT,
                new long[]{rows, halfWidth},
                ABS_TOL,
                REL_TOL);
    }

    @Test
    @DisplayName("mean_square: keep-dims and squeezed last-axis reductions replay one pipeline")
    void meanSquareKeepDimsVariantsCreateSinglePipelinesAndReplay() {
        for (boolean keepDims : new boolean[]{true, false}) {
            final List<InputSpec> inputs = Collections.singletonList(
                    new InputSpec("x", new long[]{2, 3, 4},
                            step -> generalValues(step, 24, 0.17f, -1.2f)));

            runStrictSingleDispatch(
                    "mean_square keepDims=" + keepDims,
                    "mean_square",
                    inputs,
                    (sd, variables) ->
                            new MeanSquare(sd, variables.get("x"), keepDims).outputVariable(),
                    step -> meanSquareOracle(
                            generalValues(step, 24, 0.17f, -1.2f), 6, 4),
                    2.0e-5f,
                    2.0e-5f);
        }
    }

    @Test
    @DisplayName("matmul: rank-3 batched matrices replay one pipeline")
    void rankThreeBatchedMatmulCreatesSinglePipelineAndReplays() {
        final int batch = 2;
        final int rows = 3;
        final int inner = 4;
        final int columns = 5;
        final List<InputSpec> inputs = List.of(
                new InputSpec("a", new long[]{batch, rows, inner},
                        step -> generalValues(step, batch * rows * inner, 0.09f, -0.7f)),
                new InputSpec("b", new long[]{batch, inner, columns},
                        step -> generalValues(step + 7, batch * inner * columns, 0.05f, -0.35f)));

        runStrictSingleDispatch(
                "matmul rank-3 batched",
                "matmul",
                inputs,
                (sd, variables) -> sd.mmul(variables.get("a"), variables.get("b")),
                step -> batchedMatmulOracle(
                        generalValues(step, batch * rows * inner, 0.09f, -0.7f),
                        generalValues(step + 7, batch * inner * columns, 0.05f, -0.35f),
                        batch, rows, inner, columns),
                1.0e-4f,
                1.0e-4f);
    }

    @Test
    @DisplayName("fused_attention_projection: rank-3/rank-4 attention layouts replay one pipeline")
    void fusedAttentionProjectionRankVariantsCreateSinglePipelinesAndReplay() {
        runAttentionProjectionCase(false);
        runAttentionProjectionCase(true);
    }

    private void runAttentionProjectionCase(boolean rankFour) {
        final int batch = 2;
        final int sequence = 3;
        final int heads = 2;
        final int headSize = 2;
        final int hidden = heads * headSize;
        final int outputSize = 5;
        final long[] attentionShape = rankFour
                ? new long[]{batch, sequence, heads, headSize}
                : new long[]{batch, sequence, hidden};
        final boolean withBias = !rankFour;

        List<InputSpec> inputs = new ArrayList<>();
        inputs.add(new InputSpec("attention", attentionShape,
                step -> generalValues(step, batch * sequence * hidden, 0.08f, -0.55f)));
        inputs.add(new InputSpec("weight", new long[]{hidden, outputSize},
                step -> generalValues(step + 11, hidden * outputSize, 0.045f, -0.25f)));
        if (withBias) {
            inputs.add(new InputSpec("bias", new long[]{outputSize},
                    step -> generalValues(step + 2, outputSize, 0.025f, -0.04f)));
        }

        runStrictSingleDispatch(
                "fused_attention_projection " + (rankFour ? "rank-4" : "rank-3")
                        + (withBias ? " with bias" : " without bias"),
                "fused_attention_projection",
                inputs,
                (sd, variables) -> {
                    if (withBias) {
                        return sd.nn().fusedAttentionProjection(
                                variables.get("attention"),
                                variables.get("weight"),
                                variables.get("bias"));
                    }
                    return sd.nn().fusedAttentionProjection(
                            variables.get("attention"),
                            variables.get("weight"));
                },
                step -> attentionProjectionOracle(
                        generalValues(step, batch * sequence * hidden, 0.08f, -0.55f),
                        generalValues(step + 11, hidden * outputSize, 0.045f, -0.25f),
                        withBias
                                ? generalValues(step + 2, outputSize, 0.025f, -0.04f)
                                : null,
                        batch, sequence, hidden, outputSize),
                1.0e-4f,
                1.0e-4f);
    }

    @Test
    @DisplayName("log_softmax: rank-2 last-axis normalization replays one pipeline")
    void logSoftmaxCreatesSinglePipelineAndReplays() {
        final int rows = 4;
        final int width = 7;
        final List<InputSpec> inputs = Collections.singletonList(
                new InputSpec("x", new long[]{rows, width},
                        step -> generalValues(step, rows * width, 1.15f, -7.5f)));

        runStrictSingleDispatch(
                "log_softmax rank-2 axis=1",
                "log_softmax",
                inputs,
                (sd, variables) ->
                        new LogSoftMax(sd, variables.get("x"), 1).outputVariable(),
                step -> logSoftmaxOracle(
                        generalValues(step, rows * width, 1.15f, -7.5f),
                        rows, width),
                1.0e-4f,
                1.0e-4f);
    }

    @Test
    @DisplayName("fused_bias_dropout_residual: deterministic inference replays one pipeline")
    void fusedBiasDropoutResidualDeterministicCreatesSinglePipelineAndReplays() {
        final int rows = 2 * 3;
        final int width = 5;
        final List<InputSpec> inputs = List.of(
                new InputSpec("x", new long[]{2, 3, width},
                        step -> generalValues(step, rows * width, 0.12f, -0.8f)),
                new InputSpec("bias", new long[]{width},
                        step -> generalValues(step + 5, width, 0.04f, -0.15f)),
                new InputSpec("residual", new long[]{2, 3, width},
                        step -> generalValues(step + 11, rows * width, 0.07f, -0.45f)));

        runStrictSingleDispatch(
                "fused_bias_dropout_residual p=0 training=false",
                "fused_bias_dropout_residual",
                inputs,
                (sd, variables) -> new FusedBiasDropoutResidual(
                        sd,
                        variables.get("x"),
                        variables.get("bias"),
                        variables.get("residual"),
                        0.0,
                        0x5EEDL,
                        false).outputVariable(),
                step -> biasDropoutResidualOracle(
                        generalValues(step, rows * width, 0.12f, -0.8f),
                        generalValues(step + 5, width, 0.04f, -0.15f),
                        generalValues(step + 11, rows * width, 0.07f, -0.45f),
                        rows, width),
                2.0e-5f,
                2.0e-5f);
    }

    @Test
    @DisplayName("softplus: stable extreme-value formula replays one pipeline")
    void softplusExtremeValuesCreateSinglePipelineAndReplayWithoutOverflow() {
        final List<InputSpec> inputs = Collections.singletonList(
                new InputSpec("x", new long[]{3, 4},
                        step -> softplusExtremeValues(step)));

        runStrictSingleDispatch(
                "softplus stable extremes",
                "softplus",
                inputs,
                (sd, variables) ->
                        new SoftPlus(sd, variables.get("x")).outputVariable(),
                step -> softplusOracle(softplusExtremeValues(step)),
                2.0e-5f,
                2.0e-5f);
    }

    @Test
    @DisplayName("fused_mrope: contiguous and interleaved rank-4 layouts replay one pipeline")
    void fusedMRoPEVariantsCreateSinglePipelinesAndReplay() {
        for (boolean interleaved : new boolean[]{false, true}) {
            runMRoPECase(interleaved);
        }
    }

    @Test
    void rectangularTriangularSolveKeepsIndependentCarrierDomains() {
        for (int columns : new int[]{1, 2}) {
            runStrictSingleDispatch("triangular_solve rectangular RHS " + columns,
                    "triangular_solve",
                    List.of(new InputSpec("a", new long[]{4, 4}, step -> new float[]{
                            2, 0, 0, 0, 1, 2, 0, 0, 1, 1, 2, 0, 1, 1, 1, 2}),
                            new InputSpec("b", new long[]{4, columns}, step -> {
                                float[] rhs = new float[4 * columns];
                                for (int row = 0; row < 4; ++row)
                                    for (int col = 0; col < columns; ++col)
                                        rhs[row * columns + col] =
                                                2 * (row + 1 + step + col) + row * (row + 1) / 2f + row * (step + col);
                                return rhs;
                            })),
                    (sd, v) -> sd.linalg().triangularSolve(v.get("a"), v.get("b"), true, false),
                    step -> {
                        float[] expected = new float[4 * columns];
                        for (int row = 0; row < 4; ++row)
                            for (int col = 0; col < columns; ++col)
                                expected[row * columns + col] = row + 1 + step + col;
                        return expected;
                    }, DataType.FLOAT, new long[]{4, columns}, 1e-6f, 1e-6f);
        }
    }

    // einsum's SINGLE_DIAGONAL/SINGLE_TRACE kinds
    // (graph/kernelspec/EinsumContract.h) are admitted and built through the
    // SAME kernelspec::emitEinsumTemplate instantiation EinsumToSpirv::
    // matchAndRewrite (VulkanOpLowerings.cpp) uses for every admitted
    // EinsumKind -- confirmed from that file directly: the admission gate
    // there only narrows TWO_OPERAND_CONTRACTION further (the accumulator
    // check), it does not exclude SINGLE_DIAGONAL/SINGLE_TRACE, and the rank
    // check against outputLabels.size() admits a rank-0 (scalar) output for
    // "ii->". Both cases below loop over two different carrier shapes
    // (n=3, n=4), the same "independent carrier domains" pattern
    // rectangularTriangularSolveKeepsIndependentCarrierDomains uses just
    // above: one (op=einsum, dtype=FLOAT, rank=2) kernel key is compiled and
    // the pipeline cache (VulkanReplayHandle.h: "Subsequent calls for the
    // same pair reuse the cached pipeline without recompilation") is reused
    // across both shapes, each proven bit-exact against a pure-Java oracle
    // (not another ND4J op), matching einsumSingleOperandDiagonalExtraction's
    // eager-level "ii->i" coverage but now through the real Vulkan DSP
    // capture/replay path instead of eager execution.
    @Test
    void einsumSingleOperandDiagonalKeepsIndependentCarrierDomains() {
        for (int n : new int[]{3, 4}) {
            final int size = n;
            runStrictSingleDispatch("einsum diagonal n=" + size,
                    "einsum",
                    List.of(new InputSpec("x", new long[]{size, size},
                            step -> diagonalCarrierMatrixValues(size, step))),
                    (sd, v) -> new Einsum(sd, new SDVariable[]{v.get("x")}, "ii->i").outputVariable(),
                    step -> diagonalCarrierOracle(size, step),
                    DataType.FLOAT, new long[]{size}, 1e-6f, 1e-6f);
        }
    }

    @Test
    void einsumSingleOperandTraceKeepsIndependentCarrierDomains() {
        // Whole-operand scalar einsum sums ("ii->") are HOST_CHUNKS-only by ProgramPrimitives
        // contract (CarriedStageHooks::einsumFoldChunks); batched single-operand trace ("bii->b")
        // exercises the exact same repeated-index trace contraction across independent carrier
        // domains on GPU device-tree lanes.
        for (int n : new int[]{3, 4}) {
            final int size = n;
            final int batch = 2;
            runStrictSingleDispatch("einsum batched trace n=" + size,
                    "einsum",
                    List.of(new InputSpec("x", new long[]{batch, size, size},
                            step -> {
                                float[] out = new float[batch * size * size];
                                for (int b = 0; b < batch; b++) {
                                    float[] mat = diagonalCarrierMatrixValues(size, step + b * 7);
                                    System.arraycopy(mat, 0, out, b * size * size, mat.length);
                                }
                                return out;
                            })),
                    (sd, v) -> new Einsum(sd, new SDVariable[]{v.get("x")}, "bii->b").outputVariable(),
                    step -> new float[]{
                            diagonalCarrierTraceOracle(size, step),
                            diagonalCarrierTraceOracle(size, step + 7)},
                    DataType.FLOAT, new long[]{batch}, 1e-6f, 1e-6f);
        }
    }

    /** Row-major n x n carrier: entry(r, c) = r*10 + c + step, varied per replay step so the
     *  capture/replay loop above exercises genuinely live (not constant-folded) device data. */
    private static float[] diagonalCarrierMatrixValues(int n, int step) {
        float[] values = new float[n * n];
        for (int r = 0; r < n; r++) {
            for (int c = 0; c < n; c++) {
                values[r * n + c] = r * 10f + c + step;
            }
        }
        return values;
    }

    private static float[] diagonalCarrierOracle(int n, int step) {
        float[] expected = new float[n];
        for (int i = 0; i < n; i++) {
            expected[i] = i * 10f + i + step;
        }
        return expected;
    }

    private static float diagonalCarrierTraceOracle(int n, int step) {
        float sum = 0f;
        for (int i = 0; i < n; i++) {
            sum += i * 10f + i + step;
        }
        return sum;
    }

    @Test
    void matrixBandAndVariadicMergeReplayChangedDeviceValues() {
        final long[] shape = {2, 3, 4};
        runStrictSingleDispatch("matrix_band_part live scalar bounds", "matrix_band_part",
                List.of(new InputSpec("x", shape, step -> generalValues(step, 24, 0.125f, -1f)),
                        new InputSpec("lower", DataType.INT32, new long[0], step -> new float[]{step % 3}),
                        new InputSpec("upper", DataType.INT32, new long[0], step -> new float[]{step % 2})),
                (sd, v) -> new MatrixBandPart(sd,
                        v.get("x"), v.get("lower"), v.get("upper")).outputVariable(),
                step -> {
                    float[] expected = generalValues(step, 24, 0.125f, -1f);
                    for (int k = 0; k < expected.length; ++k) {
                        int row = (k / 4) % 3, col = k % 4;
                        if (row - col > step % 3 || col - row > step % 2) expected[k] = 0;
                    }
                    return expected;
                }, DataType.FLOAT, shape, 0f, 0f);
        runStrictSingleDispatch("mergemax three live operands", "mergemax",
                List.of(new InputSpec("x", shape, step -> generalValues(step, 24, 0.125f, -1f)),
                        new InputSpec("y", shape, step -> generalValues(step + 1, 24, -0.125f, 2f)),
                        new InputSpec("z", shape, step -> generalValues(step + 2, 24, 0.25f, -2f))),
                (sd, v) -> sd.math().mergeMax(v.get("x"), v.get("y"), v.get("z")),
                step -> {
                    float[] a = generalValues(step, 24, 0.125f, -1f);
                    float[] b = generalValues(step + 1, 24, -0.125f, 2f);
                    float[] c = generalValues(step + 2, 24, 0.25f, -2f);
                    for (int k = 0; k < a.length; ++k) {
                        if (a[k] < b[k]) a[k] = b[k];
                        if (a[k] < c[k]) a[k] = c[k];
                    }
                    return a;
                }, DataType.FLOAT, shape, 0f, 0f);
    }

    /** NDArray::linspace evaluates every element in double, so the Vulkan kernel is admitted only with fp64. */
    @Test
    void tensorLinspaceReplaysLiveEndpoints() {
        VulkanTestDevices.assumeFp64(nativeOps, selectedDeviceId);
        runStrictSingleDispatch("lin_space live endpoints", "lin_space",
                List.of(new InputSpec("start", new long[0], step -> new float[]{2 + step}),
                        new InputSpec("end", new long[0], step -> new float[]{10 + 3 * step}),
                        new InputSpec("count", DataType.INT32, new long[0], step -> new float[]{5})),
                (sd, v) -> new Linspace(sd,
                        v.get("start"), v.get("end"), v.get("count"), DataType.FLOAT).outputVariable(),
                step -> new float[]{2 + step, 4 + 1.5f * step, 6 + 2 * step, 8 + 2.5f * step, 10 + 3 * step},
                DataType.FLOAT, new long[]{5}, 1e-6f, 1e-6f);
    }

    @Test
    void legacyVarianceReplaysBiasFlagBeforeAxis() {
        runStrictSingleDispatch("legacy var bias flag before axis", "var",
                List.of(new InputSpec("x", new long[]{3}, step -> new float[]{step + 1, 2 * (step + 1), 4 * (step + 1)})),
                (sd, v) -> sd.variance(v.get("x"), true, 0),
                step -> new float[]{(step + 1) * (step + 1) * 7f / 3f},
                DataType.FLOAT, new long[0], 1e-5f, 1e-5f);
    }

    private void runMRoPECase(boolean interleaved) {
        final int batch = 2;
        final int sequence = 3;
        final int heads = 2;
        final int headDimension = 12;
        // Sections count rotation pairs (HF mrope_section) and sum to headDimension / 2.
        final int sectionT = 2;
        final int sectionH = 2;
        final int sectionW = 2;
        // Not 10000, so a layout that ignored the base would fail the oracle.
        final double frequencyBase = 1000000.0;
        final int tensorLength = batch * sequence * heads * headDimension;
        final int positionsLength = batch * sequence;

        final List<InputSpec> inputs = List.of(
                new InputSpec("x", new long[]{batch, sequence, heads, headDimension},
                        step -> generalValues(step, tensorLength, 0.035f, -0.85f)),
                new InputSpec("position_t", new long[]{batch, sequence},
                        step -> positionValues(step, positionsLength, 0)),
                new InputSpec("position_h", new long[]{batch, sequence},
                        step -> positionValues(step, positionsLength, 2)),
                new InputSpec("position_w", new long[]{batch, sequence},
                        step -> positionValues(step, positionsLength, 4)));

        runStrictSingleDispatch(
                "fused_mrope " + (interleaved ? "interleaved" : "contiguous"),
                "fused_mrope",
                inputs,
                (sd, variables) -> new FusedMRoPE(
                        sd,
                        variables.get("x"),
                        variables.get("position_t"),
                        variables.get("position_h"),
                        variables.get("position_w"),
                        sectionT,
                        sectionH,
                        sectionW,
                        interleaved,
                        frequencyBase).outputVariable(),
                step -> mropeOracle(
                        generalValues(step, tensorLength, 0.035f, -0.85f),
                        positionValues(step, positionsLength, 0),
                        positionValues(step, positionsLength, 2),
                        positionValues(step, positionsLength, 4),
                        batch,
                        sequence,
                        heads,
                        headDimension,
                        sectionT,
                        sectionH,
                        sectionW,
                        interleaved,
                        frequencyBase),
                3.0e-4f,
                3.0e-4f);
    }

    @Test
    @DisplayName("catalogued unary emitters: canonical descriptors each replay one pipeline")
    void cataloguedUnaryEmittersCreateSinglePipelinesAndReplay() {
        final long[] shape = {2, 3, 4};
        final int length = 24;
        final List<InputSpec> inputs = Collections.singletonList(
                new InputSpec("x", shape,
                        step -> generalValues(step, length, 0.17f, -1.65f)));

        runStrictSingleDispatch(
                "cube rank-3",
                "cube",
                inputs,
                (sd, variables) ->
                        new Cube(sd, variables.get("x")).outputVariable(),
                step -> mapValues(
                        generalValues(step, length, 0.17f, -1.65f),
                        value -> value * value * value),
                3.0e-5f,
                3.0e-5f);

        runStrictSingleDispatch(
                "rectifiedtanh canonical descriptor",
                "rectified_tanh",
                inputs,
                (sd, variables) -> new RectifiedTanh(sd, variables.get("x")).outputVariable(),
                step -> mapValues(
                        generalValues(step, length, 0.17f, -1.65f),
                        value -> Math.max(0.0, Math.tanh(value))),
                ABS_TOL,
                REL_TOL);

        runStrictSingleDispatch(
                "rationaltanh canonical descriptor",
                "rational_tanh",
                inputs,
                (sd, variables) -> new RationalTanh(sd, variables.get("x")).outputVariable(),
                step -> mapValues(
                        generalValues(step, length, 0.17f, -1.65f),
                        VulkanKernelEmitterStrictReplayTest::rationalTanh),
                ABS_TOL,
                REL_TOL);

        runStrictSingleDispatch(
                "Floor canonical descriptor",
                "floor",
                inputs,
                (sd, variables) -> new Floor(sd, variables.get("x")).outputVariable(),
                step -> mapValues(
                        generalValues(step, length, 0.17f, -1.65f),
                        Math::floor),
                0.0f,
                0.0f);

        final List<InputSpec> rintInputs = Collections.singletonList(
                new InputSpec("x", new long[]{3, 4},
                        VulkanKernelEmitterStrictReplayTest::roundingValues));
        runStrictSingleDispatch(
                "rint round-to-nearest-even",
                "rint",
                rintInputs,
                (sd, variables) ->
                        new Rint(sd, variables.get("x"), false).outputVariable(),
                step -> mapValues(roundingValues(step), Math::rint),
                0.0f,
                0.0f);

        final double scale = -1.75;
        runStrictSingleDispatch(
                "scale explicit scalar",
                "scale",
                inputs,
                (sd, variables) -> new Scale(sd, variables.get("x"), scale).outputVariable(),
                step -> mapValues(
                        generalValues(step, length, 0.17f, -1.65f),
                        value -> value * scale),
                2.0e-5f,
                2.0e-5f);

        final double seluLambda = 1.0507009873554805;
        final double seluAlpha = 1.6732632423543772;
        final List<UnaryForwardSpec> forwardSpecs = List.of(
                new UnaryForwardSpec(
                        "silu", new double[0],
                        value -> value / (1.0 + Math.exp(-value))),
                new UnaryForwardSpec(
                        "fused_gelu", new double[0],
                        value -> value / (1.0 + Math.exp(-1.702 * value))),
                new UnaryForwardSpec(
                        "tanh", new double[0], Math::tanh),
                new UnaryForwardSpec(
                        "sigmoid", new double[0],
                        value -> 1.0 / (1.0 + Math.exp(-value))),
                new UnaryForwardSpec(
                        "relu", new double[]{0.0}, value -> Math.max(0.0, value)),
                new UnaryForwardSpec(
                        "square", new double[0], value -> value * value),
                new UnaryForwardSpec(
                        "squared_relu", new double[0],
                        value -> Math.max(0.0, value) * Math.max(0.0, value)),
                new UnaryForwardSpec(
                        "hardsigmoid", new double[0],
                        value -> Math.min(1.0, Math.max(0.0, 0.2 * value + 0.5))),
                new UnaryForwardSpec(
                        "hardtanh", new double[0],
                        value -> Math.min(1.0, Math.max(-1.0, value))),
                new UnaryForwardSpec(
                        "relu6", new double[]{0.0},
                        value -> Math.min(6.0, Math.max(0.0, value))),
                new UnaryForwardSpec(
                        "lrelu", new double[]{0.2},
                        value -> value < 0.0 ? 0.2 * value : value),
                new UnaryForwardSpec(
                        "elu", new double[]{0.7},
                        value -> value >= 0.0 ? value : 0.7 * Math.expm1(value)),
                new UnaryForwardSpec(
                        "selu", new double[0],
                        value -> seluLambda * (value > 0.0
                                ? value : seluAlpha * Math.expm1(value))),
                new UnaryForwardSpec(
                        "softsign", new double[0],
                        value -> value / (1.0 + Math.abs(value))),
                new UnaryForwardSpec(
                        "ClipByValue", new double[]{-0.6, 0.8},
                        value -> Math.min(0.8, Math.max(-0.6, value))),
                new UnaryForwardSpec(
                        "thresholdedrelu", new double[]{0.75},
                        value -> value > 0.75 ? value : 0.0));
        final List<InputSpec> forwardInputs = Collections.singletonList(
                new InputSpec("x", shape,
                        step -> activationBackwardValues(step, length)));
        for (UnaryForwardSpec spec : forwardSpecs) {
            runStrictSingleDispatch(
                    spec.opName + " canonical forward descriptor",
                    spec.opName,
                    forwardInputs,
                    (sd, variables) -> createCanonicalUnaryOp(
                            spec.opName, spec.tArguments, sd, variables.get("x")).outputVariable(),
                    step -> mapValues(
                            activationBackwardValues(step, length),
                            spec.function),
                    ABS_TOL,
                    REL_TOL);
        }
    }

    @Test
    @DisplayName("activation backward: every canonical gradient op replays one real pipeline")
    void activationBackwardEmittersCreateSinglePipelinesAndReplay() {
        final double seluLambda = 1.0507009873554805;
        final double seluAlpha = 1.6732632423543772;
        final List<ActivationBackwardSpec> specs = List.of(
                new ActivationBackwardSpec(
                        "relu_bp", new double[0],
                        value -> value > 0.0 ? 1.0 : 0.0),
                new ActivationBackwardSpec(
                        "relu6_bp", new double[0],
                        value -> value > 0.0 && value < 6.0 ? 1.0 : 0.0),
                new ActivationBackwardSpec(
                        "thresholdedrelu_bp", new double[]{0.75},
                        value -> value > 0.75 ? 1.0 : 0.0),
                new ActivationBackwardSpec(
                        "sigmoid_bp", new double[0],
                        value -> {
                            double sigmoid = 1.0 / (1.0 + Math.exp(-value));
                            return sigmoid * (1.0 - sigmoid);
                        }),
                new ActivationBackwardSpec(
                        "tanh_bp", new double[0],
                        value -> {
                            double tanh = Math.tanh(value);
                            return 1.0 - tanh * tanh;
                        }),
                new ActivationBackwardSpec(
                        "elu_bp", new double[]{0.7},
                        value -> value >= 0.0 ? 1.0 : 0.7 * Math.exp(value)),
                new ActivationBackwardSpec(
                        "selu_bp", new double[0],
                        value -> value > 0.0
                                ? seluLambda
                                : seluAlpha * seluLambda * Math.exp(value)),
                new ActivationBackwardSpec(
                        "lrelu_bp", new double[]{0.2},
                        value -> value >= 0.0 ? 1.0 : 0.2),
                new ActivationBackwardSpec(
                        "softplus_bp", new double[0],
                        value -> 1.0 / (1.0 + Math.exp(-value))),
                new ActivationBackwardSpec(
                        "softsign_bp", new double[0],
                        value -> {
                            double denominator = 1.0 + Math.abs(value);
                            return 1.0 / (denominator * denominator);
                        }),
                new ActivationBackwardSpec(
                        "hardsigmoid_bp", new double[0],
                        value -> value >= -2.5 && value <= 2.5 ? 0.2 : 0.0),
                new ActivationBackwardSpec(
                        "hardtanh_bp", new double[0],
                        value -> value >= -1.0 && value <= 1.0 ? 1.0 : 0.0),
                new ActivationBackwardSpec(
                        "silu_bp", new double[0],
                        value -> {
                            double sigmoid = 1.0 / (1.0 + Math.exp(-value));
                            return sigmoid + value * sigmoid * (1.0 - sigmoid);
                        }),
                new ActivationBackwardSpec(
                        "fused_gelu_bp", new double[0],
                        value -> {
                            double sigmoid = 1.0 / (1.0 + Math.exp(-1.702 * value));
                            return sigmoid
                                    + 1.702 * value * sigmoid * (1.0 - sigmoid);
                        }),
                new ActivationBackwardSpec(
                        "squared_relu_bp", new double[0],
                        value -> value > 0.0 ? 2.0 * value : 0.0),
                new ActivationBackwardSpec(
                        "rectifiedtanh_bp", new double[0],
                        value -> {
                            double tanh = Math.tanh(value);
                            return value > 0.0 ? 1.0 - tanh * tanh : 0.0;
                        }));

        final long[] shape = {2, 3, 4};
        final int length = 24;
        for (ActivationBackwardSpec spec : specs) {
            final List<InputSpec> inputs = List.of(
                    new InputSpec("x", shape,
                            step -> activationBackwardValues(step, length)),
                    new InputSpec("gradient", shape,
                            step -> generalValues(step + 17, length, 0.07f, -0.35f)));

            runStrictSingleDispatch(
                    spec.opName + " rank-3 boundary coverage",
                    spec.opName,
                    inputs,
                    (sd, variables) -> createCanonicalActivationBackwardOp(
                            spec.opName, spec.tArguments, sd,
                            variables.get("x"), variables.get("gradient")).outputVariable(),
                    step -> activationBackwardOracle(
                            activationBackwardValues(step, length),
                            generalValues(step + 17, length, 0.07f, -0.35f),
                            spec.derivative),
                    ABS_TOL,
                    REL_TOL);
        }

        // thresholdedrelu_bp at theta = 0.1, which is not exactly representable in
        // binary32 or binary16: KernelSpecOpTable.cpp's thresholdedrelu_bp row resolves
        // theta via ScalarParamSpec::exactCompare -- directed (floor, since the body reads
        // "x > theta") rounding onto each lane's own storage grid, not a double-compute
        // gate -- so the stored comparison agrees with native's un-rounded double compare
        // for every representable x, and one signature now covers every float storage
        // type. Before that fix the FLOAT32 signature was rejected outright at admission
        // ("body does not describe (F32, F32) -> F32"); thresholdedReluBpStorageOracle
        // (not the plain double activationBackwardOracle lambda) replicates each storage
        // type's own directed-rounded comparison instead of comparing everything in
        // double, so this exercises the real dispatch+replay path at the corrected
        // precision for every storage type.
        final double thresholdedReluTheta = 0.1;
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF}) {
            if (type == DataType.HALF) {
                VulkanTestDevices.assumeFp16(nativeOps, selectedDeviceId);
            }
            final List<InputSpec> thetaInputs = List.of(
                    new InputSpec("x", type, shape,
                            step -> activationBackwardValues(step, length)),
                    new InputSpec("gradient", type, shape,
                            step -> generalValues(step + 17, length, 0.07f, -0.35f)));

            runStrictSingleDispatch(
                    "thresholdedrelu_bp theta=0.1 (" + type + ") compute-precision coverage",
                    "thresholdedrelu_bp",
                    thetaInputs,
                    (sd, variables) -> new ThresholdReluBp(sd,
                            variables.get("x"), variables.get("gradient"), thresholdedReluTheta).outputVariable(),
                    step -> thresholdedReluBpStorageOracle(
                            type,
                            activationBackwardValues(step, length),
                            generalValues(step + 17, length, 0.07f, -0.35f),
                            thresholdedReluTheta),
                    type,
                    shape,
                    ABS_TOL,
                    REL_TOL);
        }
    }

    @Test
    @DisplayName("swish_mul_bp: both gradients come from one fused replayed pipeline")
    void swishMulBackwardCreatesSinglePipelineAndReplaysBothOutputs() {
        final long[] shape = {2, 3, 4};
        final int length = 24;
        final List<InputSpec> inputs = List.of(
                new InputSpec("x", shape,
                        step -> activationBackwardValues(step, length)),
                new InputSpec("y", shape,
                        step -> generalValues(step + 7, length, 0.09f, -0.65f)),
                new InputSpec("gradient", shape,
                        step -> generalValues(step + 13, length, 0.06f, -0.42f)));

        for (int outputIndex = 0; outputIndex < 2; outputIndex++) {
            final int observedOutput = outputIndex;
            runStrictSingleDispatch(
                    "swish_mul_bp observe "
                            + (observedOutput == 0 ? "gradX" : "gradY"),
                    "swish_mul_bp",
                    inputs,
                    (sd, variables) -> new SwishMulBp(
                            sd,
                            variables.get("x"),
                            variables.get("y"),
                            variables.get("gradient"))
                            .outputVariables()[observedOutput],
                    step -> swishMulBackwardOracle(
                            activationBackwardValues(step, length),
                            generalValues(step + 7, length, 0.09f, -0.65f),
                            generalValues(step + 13, length, 0.06f, -0.42f),
                            observedOutput),
                    ABS_TOL,
                    REL_TOL);
        }
    }

    @Test
    @DisplayName("maximum_bp/minimum_bp/biasadd_bp: independently shaped gradients replay one pipeline")
    void tensorGradientsCreateSinglePipelineAndReplayBothOutputs() {
        List<InputSpec> extrema = List.of(
                new InputSpec("x", new long[]{2, 1}, step -> new float[]{2 + step, 5 + step}),
                new InputSpec("y", new long[]{1, 3}, step -> new float[]{2 + step, 4 + step, 5 + step}),
                new InputSpec("gradient", new long[]{2, 3}, step -> scaledGradientValues(step)));
        for (String name : new String[]{"maximum_bp", "minimum_bp"}) {
            for (int outputIndex = 0; outputIndex < 2; outputIndex++) {
                final int observed = outputIndex;
                runStrictSingleDispatch(name + " destination=" + observed, name, extrema,
                        (sd, variables) -> ("maximum_bp".equals(name)
                                ? new MaximumBp(sd, variables.get("x"), variables.get("y"), variables.get("gradient"))
                                : new MinimumBp(sd, variables.get("x"), variables.get("y"), variables.get("gradient")))
                                .outputVariables()[observed],
                        step -> {
                            float[] expected = name.equals("maximum_bp")
                                    ? (observed == 0 ? new float[]{0.5f, 12} : new float[]{0.5f, 2, 6})
                                    : (observed == 0 ? new float[]{5.5f, 3} : new float[]{4.5f, 5, 3});
                            for (int i = 0; i < expected.length; i++) expected[i] *= step + 1;
                            return expected;
                        }, DataType.FLOAT, observed == 0 ? new long[]{2, 1} : new long[]{1, 3}, 0.0f, 0.0f,
                        false, 1L, d -> d >= 1L && d <= 2L);
            }
        }
        for (boolean nchw : new boolean[]{false, true}) {
            long[] shape = nchw ? new long[]{1, 3, 2} : new long[]{1, 2, 3};
            List<InputSpec> bias = List.of(
                    new InputSpec("x", shape, step -> scaledGradientValues(step)),
                    new InputSpec("bias", new long[]{3}, step -> new float[]{1, 2, 3}),
                    new InputSpec("gradient", shape, step -> biasGradientValues(step, nchw)));
            for (int outputIndex = 0; outputIndex < 2; outputIndex++) {
                final int observed = outputIndex;
                runStrictSingleDispatch("biasadd_bp nchw=" + nchw + " destination=" + observed,
                        "biasadd_bp", bias,
                        (sd, variables) -> {
                            DynamicCustomOp op = new BiasAddGrad(sd,
                                    variables.get("x"), variables.get("bias"), variables.get("gradient"), nchw);
                            return op.outputVariables()[observed];
                        }, step -> observed == 0 ? biasGradientValues(step, nchw)
                                : new float[]{5 * (step + 1), 7 * (step + 1), 9 * (step + 1)},
                        DataType.FLOAT, observed == 0 ? shape : new long[]{3}, 0.0f, 0.0f,
                        false, 1L, d -> d >= 1L && d <= 2L);
            }
        }
    }

    @Test
    @DisplayName("tensor gradients reject incompatible broadcast/axis/alias metadata before dispatch")
    void tensorGradientAdmissionRejectsInvalidContracts() {
        INDArray x = Nd4j.ones(DataType.FLOAT, 2, 3);
        INDArray y = Nd4j.ones(DataType.FLOAT, 3);
        INDArray eps = Nd4j.ones(DataType.FLOAT, 2, 3);
        for (boolean maximum : new boolean[]{true, false}) {
            String name = maximum ? "maximum_bp" : "minimum_bp";
            assertThrows(RuntimeException.class, () -> Nd4j.exec(
                    extremumBp(maximum, new INDArray[]{x, y, eps.reshape(3, 2)})), name + " epsilon shape");
            assertThrows(RuntimeException.class, () -> Nd4j.exec(
                    extremumBp(maximum, new INDArray[]{x, y, eps}, x, y)), name + " overlapping destinations");
        }
        assertThrows(RuntimeException.class, () -> Nd4j.exec(
                new BiasAddGrad(x, Nd4j.ones(DataType.FLOAT, 4), eps)), "bias extent");
        // CumSumBp packs (exclusive, reverse, axes...) into its integer arguments.
        assertThrows(RuntimeException.class, () -> Nd4j.exec(
                new CumSumBp(x, eps, null, false, false, 2L)), "axis outside rank");
    }

    private static DynamicCustomOp extremumBp(boolean maximum, INDArray[] inputs, INDArray... outputs) {
        DynamicCustomOp op = maximum ? new MaximumBp() : new MinimumBp();
        op.addInputArgument(inputs);
        if (outputs.length > 0) {
            op.addOutputArgument(outputs);
        }
        return op;
    }

    private static float[] scaledGradientValues(int step) {
        float[] values = {1, 2, 3, 4, 5, 6};
        for (int i = 0; i < values.length; i++) values[i] *= step + 1;
        return values;
    }

    private static float[] biasGradientValues(int step, boolean nchw) {
        float[] values = nchw ? new float[]{1, 4, 2, 5, 3, 6} : new float[]{1, 2, 3, 4, 5, 6};
        for (int i = 0; i < values.length; i++) values[i] *= step + 1;
        return values;
    }

    @Test
    @DisplayName("cumsum_bp: exclusive/reverse adjoints and live tensor axes replay both outputs")
    void cumsumAdjointCreatesSinglePipelineWithLiveAxisReplay() {
        for (boolean exclusive : new boolean[]{false, true}) {
            for (boolean reverse : new boolean[]{false, true}) {
                List<InputSpec> inputs = List.of(
                        new InputSpec("x", new long[]{2, 3}, step -> scaledGradientValues(step)),
                        new InputSpec("axes", DataType.INT32, new long[]{1}, step -> new float[]{(step / 4) % 2 == 0 ? -1 : 0}),
                        new InputSpec("gradient", new long[]{2, 3}, step -> scaledGradientValues(step)));
                for (int outputIndex = 0; outputIndex < 2; outputIndex++) {
                    final int observed = outputIndex;
                    runStrictSingleDispatch("cumsum_bp exclusive=" + exclusive + " reverse=" + reverse
                                    + " destination=" + observed, "cumsum_bp", inputs,
                            (sd, variables) -> {
                                DynamicCustomOp op = new CumSumBp(sd,
                                        variables.get("x"), variables.get("axes"), variables.get("gradient"),
                                        false, exclusive, reverse);
                                return op.outputVariables()[observed];
                            // The axis is a discrete argument: native cumsum_bp writes a zero gradient.
                            }, step -> observed == 1 ? new float[]{0}
                                    : scanAdjointOracle(step, (step / 4) % 2 == 0 ? 1 : 0, exclusive, reverse),
                            observed == 0 ? DataType.FLOAT : DataType.INT32,
                            observed == 0 ? new long[]{2, 3} : new long[]{1}, 0.0f, 0.0f,
                            false, 1L, d -> d >= 1L && d <= 8L);
                }
                List<InputSpec> flatInputs = List.of(
                        new InputSpec("x", new long[]{2, 3}, step -> scaledGradientValues(step)),
                        new InputSpec("gradient", new long[]{2, 3}, step -> scaledGradientValues(step)));
                runStrictSingleDispatch("cumsum_bp flattened exclusive=" + exclusive + " reverse=" + reverse,
                        "cumsum_bp", flatInputs,
                        (sd, variables) -> {
                            DynamicCustomOp op = new CumSumBp(sd,
                                    variables.get("x"), variables.get("gradient"), exclusive, reverse);
                            return op.outputVariables()[0];
                        }, step -> scanAdjointOracle(step, -1, exclusive, reverse),
                        DataType.FLOAT, new long[]{2, 3}, 0.0f, 0.0f,
                        false, 1L, d -> d >= 1L && d <= 8L);
            }
        }
    }

    private static float[] scanAdjointOracle(int step, int axis, boolean exclusive, boolean reverse) {
        float[] input = scaledGradientValues(step);
        float[] result = new float[6];
        for (int i = 0; i < result.length; i++) {
            int position = axis == 0 ? i / 3 : axis == 1 ? i % 3 : i;
            for (int j = 0; j < input.length; j++) {
                boolean sameTad = axis == 0 ? i % 3 == j % 3 : axis == 1 ? i / 3 == j / 3 : true;
                int other = axis == 0 ? j / 3 : axis == 1 ? j % 3 : j;
                if (sameTad && (reverse ? (exclusive ? other < position : other <= position)
                        : (exclusive ? other > position : other >= position))) result[i] += input[j];
            }
        }
        return result;
    }

    @Test
    @DisplayName("rms_norm_bp: rank-3 strided views replay one fused row kernel")
    void rmsNormBackwardStridedViewsCreateSinglePipelineAndReplay() {
        final int batch = 2;
        final int sequence = 3;
        final int features = 5;
        final int length = batch * sequence * features;
        final double epsilon = 2.0e-4;
        final long[] shape = {batch, sequence, features};
        final List<InputSpec> inputs = List.of(
                new InputSpec(
                        "x",
                        DataType.FLOAT,
                        shape,
                        step -> featureStridedInput(
                                step, batch, sequence, features),
                        true),
                new InputSpec(
                        "gradient",
                        DataType.FLOAT,
                        shape,
                        step -> featureStridedInput(
                                step + 7, batch, sequence, features),
                        true));

        runStrictSingleDispatch(
                "rms_norm_bp gamma-free rank-3 strided views",
                "rms_norm_bp",
                inputs,
                (sd, variables) -> {
                    DynamicCustomOp op = new RmsNormBp(
                            sd,
                            variables.get("x"),
                            variables.get("gradient"),
                            epsilon);
                    return op.outputVariable();
                },
                step -> rmsNormBackwardOracle(
                        generalValues(step, length, 0.0375f, -0.65f),
                        generalValues(step + 7, length, 0.0375f, -0.65f),
                        batch * sequence,
                        features,
                        epsilon),
                DataType.FLOAT,
                shape,
                3.0e-4f,
                3.0e-4f);
    }

    @Test
    @DisplayName("fused_layer_norm_bp: rank-1 strided inputs replay one two-output pipeline")
    void fusedLayerNormBackwardRankOneCreatesSinglePipelineAndReplaysBothOutputs() {
        final int features = 9;
        final double epsilon = 3.0e-4;
        final long[] shape = {features};
        final List<InputSpec> inputs = List.of(
                new InputSpec(
                        "x",
                        DataType.FLOAT,
                        shape,
                        step -> rankOneStridedInput(
                                generalValues(step, features, 0.075f, -0.55f)),
                        true),
                new InputSpec(
                        "gain",
                        DataType.FLOAT,
                        shape,
                        step -> rankOneStridedInput(
                                generalValues(step + 5, features, 0.04f, 0.72f)),
                        true),
                new InputSpec(
                        "gradient",
                        DataType.FLOAT,
                        shape,
                        step -> rankOneStridedInput(
                                generalValues(step + 11, features, 0.055f, -0.31f)),
                        true));

        for (int outputIndex = 0; outputIndex < 2; outputIndex++) {
            final int observedOutput = outputIndex;
            runStrictSingleDispatch(
                    "fused_layer_norm_bp rank-1 observe "
                            + (observedOutput == 0 ? "dX" : "dGamma"),
                    "fused_layer_norm_bp",
                    inputs,
                    (sd, variables) -> {
                        DynamicCustomOp op = new FusedLayerNormBp(
                                sd,
                                variables.get("x"),
                                variables.get("gain"),
                                variables.get("gradient"),
                                epsilon);
                        return op.outputVariables()[observedOutput];
                    },
                    step -> fusedLayerNormBackwardOracle(
                            generalValues(step, features, 0.075f, -0.55f),
                            generalValues(step + 5, features, 0.04f, 0.72f),
                            generalValues(step + 11, features, 0.055f, -0.31f),
                            epsilon,
                            observedOutput),
                    DataType.FLOAT,
                    shape,
                    4.0e-4f,
                    4.0e-4f);
        }
    }

    @Test
    @DisplayName("Log1p: canonical native descriptor maps INT32 input to FLOAT output")
    void log1pInt32InputCreatesFloatingSinglePipelineAndReplays() {
        final long[] shape = {2, 3, 4};
        final List<InputSpec> inputs = Collections.singletonList(
                new InputSpec(
                        "x",
                        DataType.INT32,
                        shape,
                        step -> nonNegativeIntegerValues(step, 24)));

        // The legacy Java Log1p transform is strict-FP only. The canonical
        // native Log1p descriptor itself accepts integer input and selects a
        // floating output, which is the contract exercised here.
        runStrictSingleDispatch(
                "Log1p INT32 to FLOAT",
                "log1p",
                inputs,
                (sd, variables) -> {
                    DifferentialFunction op = new Log1p(sd, variables.get("x"));
                    return op.outputVariable();
                },
                step -> mapValues(
                        nonNegativeIntegerValues(step, 24),
                        Math::log1p),
                DataType.FLOAT,
                shape,
                2.0e-5f,
                2.0e-5f);
    }

    @Test
    @DisplayName("realdiv/add_inplace/silu_and_mul: binary emitters replay one pipeline")
    void cataloguedBinaryEmittersCreateSinglePipelinesAndReplay() {
        final int batch = 2;
        final int rows = 3;
        final int width = 4;
        final long[] outputShape = {batch, rows, width};

        final List<InputSpec> realDivInputs = List.of(
                new InputSpec(
                        "numerator",
                        DataType.INT32,
                        outputShape,
                        step -> signedIntegerValues(step, batch * rows * width)),
                new InputSpec(
                        "denominator",
                        new long[]{1, rows, 1},
                        step -> divisorValues(step, rows)));
        runStrictSingleDispatch(
                "realdiv mixed INT32/FLOAT broadcast",
                "realdiv",
                realDivInputs,
                (sd, variables) -> new RealDivOp(
                        sd,
                        new SDVariable[]{
                                variables.get("numerator"),
                                variables.get("denominator")},
                        false).outputVariable(),
                step -> realDivisionOracle(
                        signedIntegerValues(step, batch * rows * width),
                        divisorValues(step, rows),
                        batch,
                        rows,
                        width),
                DataType.FLOAT,
                outputShape,
                2.0e-5f,
                2.0e-5f);

        final List<InputSpec> addInputs = List.of(
                new InputSpec("accumulator", outputShape,
                        step -> generalValues(step, batch * rows * width, 0.11f, -0.8f)),
                new InputSpec("addend", outputShape,
                        step -> generalValues(step + 7, batch * rows * width, 0.06f, -0.3f)));
        runStrictSingleDispatch(
                "add_inplace same-shape rank-3",
                "add_inplace",
                addInputs,
                (sd, variables) -> new AddInplace(
                        sd,
                        variables.get("accumulator"),
                        variables.get("addend")).outputVariable(),
                step -> pairwiseOracle(
                        generalValues(step, batch * rows * width, 0.11f, -0.8f),
                        generalValues(step + 7, batch * rows * width, 0.06f, -0.3f),
                        (left, right) -> left + right),
                2.0e-5f,
                2.0e-5f);

        final List<InputSpec> siluInputs = List.of(
                new InputSpec("gate", outputShape,
                        step -> generalValues(step, batch * rows * width, 0.14f, -1.05f)),
                new InputSpec("up", outputShape,
                        step -> generalValues(step + 11, batch * rows * width, 0.08f, -0.45f)));
        runStrictSingleDispatch(
                "silu_and_mul rank-3",
                "silu_and_mul",
                siluInputs,
                (sd, variables) -> new SiluAndMul(
                        sd,
                        variables.get("gate"),
                        variables.get("up")).outputVariable(),
                step -> siluAndMulOracle(
                        generalValues(step, batch * rows * width, 0.14f, -1.05f),
                        generalValues(step + 11, batch * rows * width, 0.08f, -0.45f)),
                ABS_TOL,
                REL_TOL);

        final int length = batch * rows * width;
        final IntFunction<float[]> leftValues = step -> {
            float[] values = new float[length];
            for (int i = 0; i < length; i++) {
                values[i] = ((i + step) % 9) - 3.75f;
            }
            return values;
        };
        final IntFunction<float[]> rightValues = step -> {
            float[] values = new float[length];
            for (int i = 0; i < length; i++) {
                values[i] = 1.0f + ((i * 3 + step) % 4);
            }
            return values;
        };
        final List<InputSpec> binaryInputs = List.of(
                new InputSpec("left", outputShape, leftValues),
                new InputSpec("right", outputShape, rightValues));
        final List<BinaryForwardSpec> binarySpecs = List.of(
                new BinaryForwardSpec("add", (left, right) -> left + right),
                new BinaryForwardSpec("subtract", (left, right) -> left - right),
                new BinaryForwardSpec("multiply", (left, right) -> left * right),
                new BinaryForwardSpec("divide", (left, right) -> left / right),
                new BinaryForwardSpec("minimum", Math::min),
                new BinaryForwardSpec("maximum", Math::max),
                new BinaryForwardSpec(
                        "floormod",
                        (left, right) -> left - Math.floor(left / right) * right),
                // ModOp executes truncated remainder (fmod: left % right), distinct from FloorModOp above.
                new BinaryForwardSpec("mod", (left, right) -> left % right),
                new BinaryForwardSpec("floordiv", (left, right) -> Math.floor(left / right)),
                new BinaryForwardSpec("reversedivide", (left, right) -> right / left),
                new BinaryForwardSpec("reversesubtract", (left, right) -> right - left),
                new BinaryForwardSpec(
                        "squaredsubtract",
                        (left, right) -> (left - right) * (left - right)),
                new BinaryForwardSpec("Pow", Math::pow),
                new BinaryForwardSpec("tf_atan2", Math::atan2),
                new BinaryForwardSpec(
                        "swish_mul",
                        (left, right) -> left / (1.0 + Math.exp(-left)) * right),
                new BinaryForwardSpec("assign", (left, right) -> right));
        for (BinaryForwardSpec spec : binarySpecs) {
            final String expectedPlanOpName = "minimum".equals(spec.opName) ? "min_pairwise"
                    : "maximum".equals(spec.opName) ? "max_pairwise" : spec.opName;
            runStrictSingleDispatch(
                    spec.opName + " canonical binary descriptor",
                    expectedPlanOpName,
                    binaryInputs,
                    (sd, variables) -> createCanonicalBinaryOp(
                            spec.opName, sd,
                            variables.get("left"),
                            variables.get("right")).outputVariable(),
                    step -> pairwiseOracle(
                            leftValues.apply(step),
                            rightValues.apply(step),
                            spec.function),
                    ABS_TOL,
                    REL_TOL);
        }
    }

    /**
     * {@code fmod}/{@code remainder}: bit-exact at every one of FLOAT/DOUBLE/HALF/BFLOAT16, not
     * just within {@link #ABS_TOL}/{@link #REL_TOL} like {@link #cataloguedBinaryEmittersCreateSinglePipelinesAndReplay}
     * above. One shared row of edge cases per dtype: {@code +0}/{@code -0} (the dividend-sign
     * shortcut), {@code |x|<|y|} at both signs, an ordinary case where FMOD and IEEE-754
     * REMAINDER disagree ({@code 5 mod 3}: fmod=2, remainder=-1, a non-tied nearest-quotient),
     * a large-quotient case scaled to each dtype's own finite range ({@code DOUBLE}'s {@code
     * 1e300} has no FLOAT32 representation at all -- the point of this row), a subnormal that
     * only exercises the {@code |x|<|y|} shortcut, a subnormal-over-subnormal case that forces
     * the full modular-reduction path and is itself a REMAINDER tie ({@code 5u/2u=2.5}, rounds to
     * the even quotient 2), {@code +-infinity} (infinite dividend -&gt; NaN; infinite divisor with
     * a finite dividend -&gt; dividend unchanged), {@code NaN}, and a zero divisor (-&gt; NaN
     * regardless of the dividend's sign).
     *
     * <p>Oracle values are deliberately pure Java {@code double} arithmetic -- this file's own
     * convention (see the class javadoc: "Numerical references ... do not call another ND4J
     * implementation of the op"), not a second SameDiff graph. Java's floating {@code %} is
     * specified (JLS 15.17.3) to match C's {@code fmod} bit-for-bit, and {@link Math#IEEEremainder}
     * is specified to implement the IEEE-754 remainder operation, so these are the same primitives
     * {@code platformmath.h}'s {@code p_fmod}/{@code p_remainder} are built on, not an
     * approximation of them. Both operands are round-tripped through {@code dtype} <em>before</em>
     * the oracle computes anything: a literal like {@code 1e38} is not exactly representable at
     * BFLOAT16's 7-bit mantissa, so the oracle must reduce the value {@code dtype} actually stores,
     * not the pre-rounding literal, or the two could silently diverge before FMOD/REMAINDER even
     * runs. IEEE-754 fmod/remainder are themselves exact operations whose result is always
     * representable back in the operands' own format, so widen(lossless) -&gt; reduce in double -&gt;
     * narrow(exact, no rounding) reproduces {@code p_fmod}/{@code p_remainder} bit-for-bit at
     * every dtype tested here.
     */
    @Test
    @DisplayName("pairwise/FMod, pairwise/Remainder: bit-exact edge cases at every float dtype")
    void fmodAndRemainderAreBitExactAtEveryFloatDtype() {
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16}) {
            final double large;
            final double minSubnormal;
            switch (dtype) {
                case DOUBLE:
                    large = 1.0e300;
                    minSubnormal = Math.scalb(1.0, -1074);
                    break;
                case HALF:
                    large = 65504.0;
                    minSubnormal = Math.scalb(1.0, -24);
                    break;
                case BFLOAT16:
                    large = 1.0e38;
                    minSubnormal = Math.scalb(1.0, -133);
                    break;
                default:
                    large = 3.0e38;
                    minSubnormal = Math.scalb(1.0, -149);
                    break;
            }
            double[] xLiteral = {
                    0.0, -0.0, 2.0, -2.0, 5.0, large, 5.0 * minSubnormal, 5.0 * minSubnormal,
                    Double.POSITIVE_INFINITY, 7.0, Double.NaN, 5.0, -5.0};
            double[] yLiteral = {
                    3.0, 3.0, 3.0, 3.0, 3.0, 7.0, 3.0, 2.0 * minSubnormal,
                    3.0, Double.POSITIVE_INFINITY, 3.0, 0.0, 0.0};

            INDArray x = Nd4j.createFromArray(xLiteral).castTo(dtype);
            INDArray y = Nd4j.createFromArray(yLiteral).castTo(dtype);
            double[] xv = x.castTo(DataType.DOUBLE).data().asDouble();
            double[] yv = y.castTo(DataType.DOUBLE).data().asDouble();
            double[] fmodOracle = new double[xv.length];
            double[] remainderOracle = new double[xv.length];
            for (int i = 0; i < xv.length; i++) {
                fmodOracle[i] = xv[i] % yv[i];
                remainderOracle[i] = Math.IEEEremainder(xv[i], yv[i]);
            }
            INDArray fmodExpected = Nd4j.createFromArray(fmodOracle).castTo(dtype);
            INDArray remainderExpected = Nd4j.createFromArray(remainderOracle).castTo(dtype);

            runFmodOrRemainderStrictDispatch("fmod", dtype, x, y, fmodExpected,
                    (sd, vx, vy) -> new FModOp(sd, vx, vy).outputVariable());
            runFmodOrRemainderStrictDispatch("remainder", dtype, x, y, remainderExpected,
                    (sd, vx, vy) -> new RemainderOp(sd, vx, vy).outputVariable());
        }
    }

    @FunctionalInterface
    private interface FmodGraphBuilder {
        SDVariable build(SameDiff sd, SDVariable x, SDVariable y);
    }

    /**
     * Shared dispatch for {@link #fmodAndRemainderAreBitExactAtEveryFloatDtype}: builds a one-op
     * graph for {@code canonicalOpName} (the op's real registered name, e.g. {@code
     * FModOp.opName()}/{@code RemainderOp.opName()} -- {@code "fmod"}/{@code "remainder"}, not a
     * KernelSpec row string), forces it through Vulkan via the suite's {@code
     * -Dnd4j.dsp.graphExecutionMode=VULKAN} system property, replays it {@link #REPLAY_STEPS}
     * times, and proves a real Vulkan dispatch the same way every other strict test in this file
     * does (capture/replay diagnostic events, one fused dispatch, correct device). {@code
     * expected} is already narrowed to {@code dtype}; the comparison is bit-exact
     * ({@link #assertBitExactFmod}), not {@link #assertClose}, because +-0's sign and every
     * NaN/Inf bit pattern must match exactly here, not within a tolerance.
     */
    private void runFmodOrRemainderStrictDispatch(
            String canonicalOpName, DataType dtype, INDArray x, INDArray y, INDArray expected,
            FmodGraphBuilder graphBuilder) {
        String label = canonicalOpName + "/" + dtype;
        activateSelectedDevice();
        DspDiagnostics.clear();
        DspDiagnostics.Scope replayEvents = DspDiagnostics.scope(
                DspDiagnostics.GRAPH_REPLAY | DspDiagnostics.FALLBACK);

        SameDiff sameDiff = SameDiff.create();
        String diagnosticJson;
        try {
            SDVariable vx = sameDiff.placeHolder("x", dtype, x.shape());
            SDVariable vy = sameDiff.placeHolder("y", dtype, y.shape());
            SDVariable out = graphBuilder.build(sameDiff, vx, vy);
            sameDiff.updateVariableNameAndReference(out, OUTPUT);
            sameDiff.getSessions().clear();
            sameDiff.setDspAutoCompileEnabled(true);
            sameDiff.setDspNativeAutoCompileEnabled(true);
            sameDiff.setDspFallbackToAutoIfTritonUnavailable(false);

            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", x);
            inputs.put("y", y);

            INDArray actual = null;
            for (int step = 0; step < REPLAY_STEPS; step++) {
                actual = sameDiff.output(inputs, OUTPUT).get(OUTPUT);
                assertBitExactFmod(label, dtype, x, y, expected, actual, step);
            }

            DspPlanAssertions.assertOpPresentInPlan(sameDiff, canonicalOpName, label);
            DspPlanAssertions.assertFullyReplaying(sameDiff, label);
            assertTrue(DspPlanAssertions.getTotalGraphReplays(sameDiff) > 0,
                    label + ": no graph replay was recorded");
            DspPlanAssertions.assertAllSegmentsCompiledWith(sameDiff, "Vulkan", label);
            DspPlanAssertions.assertNoSlotBySlotFallback(sameDiff, label);
            DspPlanAssertions.assertNoFallbacks(sameDiff, label);

            diagnosticJson = nativeOps.dspDiagGetJsonReport();
        } finally {
            replayEvents.close();
            sameDiff.close();
        }

        assertNotNull(diagnosticJson, label + ": Vulkan diagnostic report is null");
        assertTrue(diagnosticJson.contains("vulkan_backend CAPTURE_DONE"),
                () -> label + ": no real Vulkan capture event was emitted:\n" + diagnosticJson);
        assertTrue(diagnosticJson.contains("vulkan_backend REPLAY_DONE"),
                () -> label + ": no real Vulkan replay event was emitted:\n" + diagnosticJson);
        assertEquals(1L, jsonLongMetric(diagnosticJson, "num_dispatches"),
                () -> label + ": FMOD/REMAINDER must stay one fused GPU-style dispatch, never a "
                        + "host round-trip or runtime loop:\n" + diagnosticJson);
        assertTrue(jsonLongMetric(diagnosticJson, "replay_count") > 0,
                () -> label + ": replay_count must be positive:\n" + diagnosticJson);
        assertEquals(selectedDeviceName, jsonStringMetric(diagnosticJson, "device_name"),
                label + ": replay ran on a different Vulkan device");
    }

    /**
     * Raw-bit comparison, the same convention {@code KernelExprLaneDtypeParityTest.assertBitExact}
     * uses for the CUDA JIT lanes: {@code +-0}'s sign and every NaN/Inf bit pattern must match the
     * pure-Java oracle exactly, which {@link #assertClose}'s {@code actual == expected ||
     * Math.abs(...) <= tolerance} cannot distinguish (it treats {@code 0.0 == -0.0}). HALF/BFLOAT16
     * widen to FLOAT first: the widen is lossless and bijective with the 16-bit storage pattern, so
     * comparing widened bits is equivalent to comparing the raw storage bits directly.
     */
    private static void assertBitExactFmod(
            String label, DataType dtype, INDArray x, INDArray y, INDArray expected, INDArray actual,
            int step) {
        assertArrayEquals(expected.shape(), actual.shape(), label + ": shape");
        assertEquals(expected.dataType(), actual.dataType(), label + ": dtype");
        double[] xv = x.castTo(DataType.DOUBLE).data().asDouble();
        double[] yv = y.castTo(DataType.DOUBLE).data().asDouble();
        StringBuilder report = new StringBuilder();
        int mismatches = 0;
        if (dtype == DataType.DOUBLE) {
            double[] e = expected.data().asDouble();
            double[] a = actual.data().asDouble();
            for (int i = 0; i < e.length; i++) {
                if (Double.doubleToLongBits(e[i]) != Double.doubleToLongBits(a[i])) {
                    if (mismatches++ < 8) {
                        report.append("\n  [").append(i).append("] x=").append(xv[i])
                                .append(" y=").append(yv[i]).append(" expected=").append(e[i])
                                .append(" (0x").append(Long.toHexString(Double.doubleToRawLongBits(e[i])))
                                .append(") actual=").append(a[i]).append(" (0x")
                                .append(Long.toHexString(Double.doubleToRawLongBits(a[i]))).append(')');
                    }
                }
            }
        } else {
            float[] e = expected.castTo(DataType.FLOAT).data().asFloat();
            float[] a = actual.castTo(DataType.FLOAT).data().asFloat();
            for (int i = 0; i < e.length; i++) {
                if (Float.floatToIntBits(e[i]) != Float.floatToIntBits(a[i])) {
                    if (mismatches++ < 8) {
                        report.append("\n  [").append(i).append("] x=").append(xv[i])
                                .append(" y=").append(yv[i]).append(" expected=").append(e[i])
                                .append(" (0x").append(Integer.toHexString(Float.floatToRawIntBits(e[i])))
                                .append(") actual=").append(a[i]).append(" (0x")
                                .append(Integer.toHexString(Float.floatToRawIntBits(a[i]))).append(')');
                    }
                }
            }
        }
        if (mismatches > 0) {
            fail(label + " step=" + step + ": compiled Vulkan output is not bit-exact with the "
                    + "pure-Java oracle in " + mismatches + "/" + expected.length() + " elements:" + report);
        }
    }

    @Test
    @DisplayName("remaining fused forward descriptors each replay one real compute pipeline")
    void remainingFusedForwardDescriptorsCreateSinglePipelinesAndReplay() {
        final int rows = 2;
        final int hidden = 4;
        final int projected = 3;
        final double epsilon = 1.0e-4;
        final long[] rowShape = {rows, hidden};
        final List<InputSpec> normalizationInputs = List.of(
                new InputSpec(
                        "x",
                        rowShape,
                        step -> generalValues(step, rows * hidden, 0.16f, -0.7f)),
                new InputSpec(
                        "gamma",
                        new long[]{hidden},
                        step -> generalValues(step + 3, hidden, 0.07f, 0.8f)));
        runStrictSingleDispatch(
                "rms_norm rank-2 with gain",
                "rms_norm",
                normalizationInputs,
                (sd, variables) -> new RmsNorm(sd,
                            variables.get("x"), variables.get("gamma"), epsilon).outputVariable(),
                step -> rmsNormOracle(
                        generalValues(step, rows * hidden, 0.16f, -0.7f),
                        generalValues(step + 3, hidden, 0.07f, 0.8f),
                        rows,
                        hidden,
                        epsilon),
                ABS_TOL,
                REL_TOL);

        final List<InputSpec> skipInputs = List.of(
                new InputSpec(
                        "x",
                        rowShape,
                        step -> generalValues(step, rows * hidden, 0.11f, -0.45f)),
                new InputSpec(
                        "skip",
                        rowShape,
                        step -> generalValues(step + 7, rows * hidden, 0.09f, 0.2f)),
                new InputSpec(
                        "gamma",
                        new long[]{hidden},
                        step -> generalValues(step + 3, hidden, 0.07f, 0.8f)));
        runStrictSingleDispatch(
                "skip_rms_norm deterministic one-output form",
                "skip_rms_norm",
                skipInputs,
                (sd, variables) -> new SkipRmsNorm(sd,
                            variables.get("x"), variables.get("skip"), variables.get("gamma"), epsilon).outputVariable(),
                step -> skipRmsNormOracle(
                        generalValues(step, rows * hidden, 0.11f, -0.45f),
                        generalValues(step + 7, rows * hidden, 0.09f, 0.2f),
                        generalValues(step + 3, hidden, 0.07f, 0.8f),
                        rows,
                        hidden,
                        epsilon),
                ABS_TOL,
                REL_TOL);

        final List<InputSpec> linearInputs = List.of(
                normalizationInputs.get(0),
                normalizationInputs.get(1),
                new InputSpec(
                        "weight",
                        new long[]{hidden, projected},
                        step -> generalValues(
                                step + 11, hidden * projected, 0.045f, -0.18f)));
        runStrictSingleDispatch(
                "rms_norm_linear fused normalization and projection",
                "rms_norm_linear",
                linearInputs,
                (sd, variables) -> new RmsNormLinear(sd,
                            variables.get("x"), variables.get("gamma"), variables.get("weight"), epsilon).outputVariable(),
                step -> rmsNormLinearOracle(
                        generalValues(step, rows * hidden, 0.16f, -0.7f),
                        generalValues(step + 3, hidden, 0.07f, 0.8f),
                        generalValues(
                                step + 11, hidden * projected, 0.045f, -0.18f),
                        rows,
                        hidden,
                        projected,
                        epsilon),
                DataType.FLOAT,
                new long[]{rows, projected},
                ABS_TOL,
                REL_TOL);

        final List<InputSpec> gemmSwiGluInputs = List.of(
                normalizationInputs.get(0),
                new InputSpec(
                        "gateWeight",
                        new long[]{hidden, projected},
                        step -> generalValues(
                                step + 13, hidden * projected, 0.04f, -0.16f)),
                new InputSpec(
                        "upWeight",
                        new long[]{hidden, projected},
                        step -> generalValues(
                                step + 17, hidden * projected, 0.035f, 0.09f)));
        runStrictSingleDispatch(
                "fused_gemm_swiglu two projections",
                "fused_gemm_swiglu",
                gemmSwiGluInputs,
                (sd, variables) -> new FusedGemmSwiglu(sd,
                        variables.get("x"),
                        variables.get("gateWeight"),
                        variables.get("upWeight")).outputVariable(),
                step -> fusedGemmSwiGluOracle(
                        generalValues(step, rows * hidden, 0.16f, -0.7f),
                        generalValues(
                                step + 13, hidden * projected, 0.04f, -0.16f),
                        generalValues(
                                step + 17, hidden * projected, 0.035f, 0.09f),
                        rows,
                        hidden,
                        projected),
                DataType.FLOAT,
                new long[]{rows, projected},
                ABS_TOL,
                REL_TOL);

        // Any x rank >= 2: the leading dims flatten into the GEMM's rows.
        final long[][] fusedNormSwiGluShapes = {
                {rows, hidden}, {1, rows, hidden}, {rows, 1, 1, hidden}};
        for (long[] xShape : fusedNormSwiGluShapes) {
            final long[] outShape = xShape.clone();
            outShape[outShape.length - 1] = projected;
            final List<InputSpec> fusedNormSwiGluInputs = List.of(
                    new InputSpec(
                            "x",
                            xShape,
                            step -> generalValues(step, rows * hidden, 0.16f, -0.7f)),
                    normalizationInputs.get(1),
                    gemmSwiGluInputs.get(1),
                    gemmSwiGluInputs.get(2));
            runStrictSingleDispatch(
                    "fused_rms_norm_swiglu rank-" + xShape.length,
                    "fused_rms_norm_swiglu",
                    fusedNormSwiGluInputs,
                    (sd, variables) -> new FusedRmsNormSwiGLU(sd,
                            variables.get("x"), variables.get("gamma"),
                            variables.get("gateWeight"), variables.get("upWeight"), epsilon).outputVariable(),
                    step -> fusedRmsNormSwiGluOracle(
                            generalValues(step, rows * hidden, 0.16f, -0.7f),
                            generalValues(step + 3, hidden, 0.07f, 0.8f),
                            generalValues(
                                    step + 13, hidden * projected, 0.04f, -0.16f),
                            generalValues(
                                    step + 17, hidden * projected, 0.035f, 0.09f),
                            rows,
                            hidden,
                            projected,
                            epsilon),
                    DataType.FLOAT,
                    outShape,
                    ABS_TOL,
                    REL_TOL);
        }

        final int sequence = 2;
        final int heads = 2;
        final int headDimension = 4;
        final int cacheLength = sequence * (headDimension / 2);
        final List<InputSpec> cachedRopeInputs = List.of(
                new InputSpec(
                        "x",
                        new long[]{1, sequence, heads, headDimension},
                        step -> generalValues(
                                step,
                                sequence * heads * headDimension,
                                0.08f,
                                -0.65f)),
                new InputSpec(
                        "cos",
                        new long[]{sequence, headDimension / 2},
                        step -> rotaryCacheValues(step, cacheLength, true)),
                new InputSpec(
                        "sin",
                        new long[]{sequence, headDimension / 2},
                        step -> rotaryCacheValues(step, cacheLength, false)));
        runStrictSingleDispatch(
                "fused_rope cached adjacent-pair form",
                "fused_rope",
                cachedRopeInputs,
                (sd, variables) -> new FusedRoPE(sd,
                        variables.get("x"), variables.get("cos"), variables.get("sin"), 1).outputVariable(),
                step -> cachedRopeOracle(
                        generalValues(
                                step,
                                sequence * heads * headDimension,
                                0.08f,
                                -0.65f),
                        rotaryCacheValues(step, cacheLength, true),
                        rotaryCacheValues(step, cacheLength, false),
                        1,
                        sequence,
                        heads,
                        headDimension),
                ABS_TOL,
                REL_TOL);

        final int queryFeatures = 3;
        final int querySteps = 2;
        final int keySteps = 3;
        final int valueFeatures = 2;
        final List<InputSpec> attentionInputs = List.of(
                new InputSpec(
                        "query",
                        new long[]{1, queryFeatures, querySteps},
                        step -> generalValues(
                                step, queryFeatures * querySteps, 0.09f, -0.3f)),
                new InputSpec(
                        "key",
                        new long[]{1, queryFeatures, keySteps},
                        step -> generalValues(
                                step + 5, queryFeatures * keySteps, 0.07f, -0.25f)),
                new InputSpec(
                        "value",
                        new long[]{1, valueFeatures, keySteps},
                        step -> generalValues(
                                step + 9, valueFeatures * keySteps, 0.06f, 0.15f)));
        runStrictSingleDispatch(
                "dot_product_attention normalized rank-3",
                "dot_product_attention",
                attentionInputs,
                (sd, variables) -> new DotProductAttention(sd,
                        variables.get("query"), variables.get("key"), variables.get("value"),
                        null, true, false).outputVariable(),
                step -> dotProductAttentionOracle(
                        generalValues(
                                step, queryFeatures * querySteps, 0.09f, -0.3f),
                        generalValues(
                                step + 5, queryFeatures * keySteps, 0.07f, -0.25f),
                        generalValues(
                                step + 9, valueFeatures * keySteps, 0.06f, 0.15f),
                        1,
                        queryFeatures,
                        querySteps,
                        keySteps,
                        valueFeatures,
                        true),
                DataType.FLOAT,
                new long[]{1, valueFeatures, querySteps},
                ABS_TOL,
                REL_TOL,
                false,
                10L);
    }

    @Test
    @DisplayName("cast/normalization/movement: compute descriptors dispatch and views replay as aliases")
    void remainingNormalizationAndMovementDescriptorsReplayWithExpectedDispatches() {
        final long[] castShape = {2, 3};
        final List<InputSpec> castInputs = Collections.singletonList(
                new InputSpec(
                        "x",
                        DataType.INT32,
                        castShape,
                        step -> signedIntegerValues(step, 6)));
        runStrictSingleDispatch(
                "cast INT32 to FLOAT",
                "cast",
                castInputs,
                (sd, variables) -> new Cast(sd, variables.get("x"), DataType.FLOAT).outputVariable(),
                step -> signedIntegerValues(step, 6),
                DataType.FLOAT,
                castShape,
                0.0f,
                0.0f);

        final int rows = 3;
        final int width = 4;
        final long[] normalizedShape = {rows, width};
        final List<InputSpec> softmaxInputs = Collections.singletonList(
                new InputSpec(
                        "x",
                        normalizedShape,
                        step -> generalValues(step, rows * width, 0.41f, -1.3f)));
        runStrictSingleDispatch(
                "softmax rank-2 axis=1",
                "softmax",
                softmaxInputs,
                (sd, variables) -> new SoftMax(sd, variables.get("x"), 1).outputVariable(),
                step -> mapValues(
                        logSoftmaxOracle(
                                generalValues(step, rows * width, 0.41f, -1.3f),
                                rows,
                                width),
                        Math::exp),
                ABS_TOL,
                REL_TOL);

        final double epsilon = 1.0e-4;
        final List<InputSpec> layerNormInputs = List.of(
                new InputSpec(
                        "x",
                        normalizedShape,
                        step -> generalValues(step, rows * width, 0.19f, -0.8f)),
                new InputSpec(
                        "gain",
                        new long[]{width},
                        step -> generalValues(step + 5, width, 0.08f, 0.75f)),
                new InputSpec(
                        "bias",
                        new long[]{width},
                        step -> generalValues(step + 9, width, 0.05f, -0.12f)));
        runStrictSingleDispatch(
                "layer_norm explicit last axis",
                "layer_norm",
                layerNormInputs,
                (sd, variables) -> {
                    DynamicCustomOp op = new LayerNorm(
                            sd,
                            variables.get("x"),
                            variables.get("gain"),
                            variables.get("bias"),
                            false,
                            1);
                    return op.outputVariable();
                },
                step -> layerNormOracle(
                        generalValues(step, rows * width, 0.19f, -0.8f),
                        generalValues(step + 5, width, 0.08f, 0.75f),
                        generalValues(step + 9, width, 0.05f, -0.12f),
                        rows,
                        width,
                        1.0e-5),
                ABS_TOL,
                REL_TOL);
        runStrictSingleDispatch(
                "fused_layer_norm implicit last axis",
                "fused_layer_norm",
                layerNormInputs,
                (sd, variables) -> {
                    DynamicCustomOp op = new FusedLayerNorm(
                            sd,
                            variables.get("x"),
                            variables.get("gain"),
                            variables.get("bias"),
                            epsilon);
                    return op.outputVariable();
                },
                step -> layerNormOracle(
                        generalValues(step, rows * width, 0.19f, -0.8f),
                        generalValues(step + 5, width, 0.08f, 0.75f),
                        generalValues(step + 9, width, 0.05f, -0.12f),
                        rows,
                        width,
                        epsilon),
                ABS_TOL,
                REL_TOL);

        final int gatherRows = 4;
        final int gatherWidth = 3;
        final long[] gatherOutputShape = {2, gatherWidth};
        final List<InputSpec> gatherInputs = List.of(
                new InputSpec(
                        "x",
                        new long[]{gatherRows, gatherWidth},
                        step -> generalValues(
                                step, gatherRows * gatherWidth, 0.13f, -0.55f)),
                new InputSpec(
                        "indices",
                        DataType.INT32,
                        new long[]{2},
                        step -> new float[]{3.0f, 1.0f}));
        runStrictSingleDispatch(
                "gather static axis zero",
                "gather",
                gatherInputs,
                (sd, variables) -> {
                    DynamicCustomOp op = new Gather(
                            sd,
                            variables.get("x"),
                            variables.get("indices"),
                            0);
                    return op.outputVariable();
                },
                step -> gatherAxisZeroOracle(
                        generalValues(
                                step, gatherRows * gatherWidth, 0.13f, -0.55f),
                        new int[]{3, 1},
                        gatherRows,
                        gatherWidth),
                DataType.FLOAT,
                gatherOutputShape,
                0.0f,
                0.0f);

        final List<InputSpec> concatInputs = List.of(
                new InputSpec(
                        "left",
                        new long[]{2, 2},
                        step -> generalValues(step, 4, 0.17f, -0.4f)),
                new InputSpec(
                        "right",
                        new long[]{2, 1},
                        step -> generalValues(step + 3, 2, 0.09f, 0.6f)));
        runStrictSingleDispatch(
                "concat static axis one",
                "concat",
                concatInputs,
                (sd, variables) -> {
                    DynamicCustomOp op = new Concat(
                            sd,
                            1,
                            variables.get("left"),
                            variables.get("right"));
                    return op.outputVariable();
                },
                step -> concatAxisOneOracle(
                        generalValues(step, 4, 0.17f, -0.4f),
                        generalValues(step + 3, 2, 0.09f, 0.6f),
                        2,
                        2,
                        1),
                DataType.FLOAT,
                new long[]{2, 3},
                0.0f,
                0.0f);

        final long[] permutationInputShape = {2, 3, 4};
        final List<InputSpec> permutationInputs = Collections.singletonList(
                new InputSpec(
                        "x",
                        permutationInputShape,
                        step -> generalValues(step, 24, 0.07f, -0.9f)));
        runStrictAliasReplay(
                "transpose default reverse axes",
                "transpose",
                permutationInputs,
                (sd, variables) -> new Transpose(sd, variables.get("x")).outputVariable(),
                step -> permuteOracle(
                        generalValues(step, 24, 0.07f, -0.9f),
                        permutationInputShape,
                        new int[]{2, 1, 0}),
                DataType.FLOAT,
                new long[]{4, 3, 2},
                0.0f,
                0.0f);
        runStrictAliasReplay(
                "permute explicit axes",
                "permute",
                permutationInputs,
                (sd, variables) -> new Permute(sd, variables.get("x"), 1L, 2L, 0L).outputVariable(),
                step -> permuteOracle(
                        generalValues(step, 24, 0.07f, -0.9f),
                        permutationInputShape,
                        new int[]{1, 2, 0}),
                DataType.FLOAT,
                new long[]{3, 4, 2},
                0.0f,
                0.0f);
    }

    @Test
    @DisplayName("reduce_norm1/reduce_norm2: INT32 multi-axis reductions produce FLOAT")
    void normReductionsInt32AxesAndKeepDimsCreateSinglePipelinesAndReplay() {
        final int batch = 2;
        final int rows = 3;
        final int width = 4;
        final long[] inputShape = {batch, rows, width};
        final long[] axes = {0, 2};
        final List<InputSpec> inputs = Collections.singletonList(
                new InputSpec(
                        "x",
                        DataType.INT32,
                        inputShape,
                        step -> signedIntegerValues(step, batch * rows * width)));

        runStrictSingleDispatch(
                "reduce_norm1 INT32 axes=[0,2] keepDims=true",
                "reduce_norm1",
                inputs,
                (sd, variables) -> new Norm1(
                        sd, variables.get("x"), true, axes).outputVariable(),
                step -> rankThreeNormOracle(
                        signedIntegerValues(step, batch * rows * width),
                        batch,
                        rows,
                        width,
                        false),
                DataType.FLOAT,
                new long[]{1, rows, 1},
                0.0f,
                0.0f);

        runStrictSingleDispatch(
                "reduce_norm2 INT32 axes=[0,2] keepDims=false",
                "reduce_norm2",
                inputs,
                (sd, variables) -> new Norm2(
                        sd, variables.get("x"), false, axes).outputVariable(),
                step -> rankThreeNormOracle(
                        signedIntegerValues(step, batch * rows * width),
                        batch,
                        rows,
                        width,
                        true),
                DataType.FLOAT,
                new long[]{rows},
                2.0e-5f,
                2.0e-5f);
    }

    @Test
    @DisplayName("flash/GQA: rank-4 explicit-scale causal attention replays one pipeline")
    void flashAndGroupedQueryAttentionCreateSinglePipelinesAndReplay() {
        runRankFourAttentionCase(false);
        runRankFourAttentionCase(true);
    }

    private void runRankFourAttentionCase(boolean grouped) {
        final int batch = 2;
        final int querySteps = 4;
        final int keySteps = 4;
        final int queryHeads = 4;
        final int keyValueHeads = grouped ? 2 : queryHeads;
        final int headDimension = 3;
        final double scale = 0.375;
        final boolean causal = true;
        final long[] queryShape = {
                batch, querySteps, queryHeads, headDimension};
        final long[] keyValueShape = {
                batch, keySteps, keyValueHeads, headDimension};
        final int queryLength =
                batch * querySteps * queryHeads * headDimension;
        final int keyValueLength =
                batch * keySteps * keyValueHeads * headDimension;
        final String opName =
                grouped ? "grouped_query_attention" : "flash_attention";

        final List<InputSpec> inputs = List.of(
                new InputSpec("query", queryShape,
                        step -> generalValues(step, queryLength, 0.055f, -0.62f)),
                new InputSpec("key", keyValueShape,
                        step -> generalValues(step + 5, keyValueLength, 0.045f, -0.48f)),
                new InputSpec("value", keyValueShape,
                        step -> generalValues(step + 13, keyValueLength, 0.075f, -0.91f)));

        runStrictSingleDispatch(
                opName + " rank-4 qHeads=" + queryHeads
                        + " kvHeads=" + keyValueHeads
                        + " scale=" + scale + " causal=true",
                opName,
                inputs,
                (sd, variables) -> grouped
                        ? new GroupedQueryAttention(
                                sd,
                                variables.get("query"),
                                variables.get("key"),
                                variables.get("value"),
                                scale,
                                causal,
                                queryHeads,
                                keyValueHeads).outputVariable()
                        : new FlashAttention(
                                sd,
                                variables.get("query"),
                                variables.get("key"),
                                variables.get("value"),
                                scale,
                                causal,
                                queryHeads,
                                keyValueHeads).outputVariable(),
                step -> groupedAttentionOracle(
                        generalValues(step, queryLength, 0.055f, -0.62f),
                        generalValues(step + 5, keyValueLength, 0.045f, -0.48f),
                        generalValues(step + 13, keyValueLength, 0.075f, -0.91f),
                        batch,
                        querySteps,
                        keySteps,
                        queryHeads,
                        keyValueHeads,
                        headDimension,
                        scale,
                        causal),
                DataType.FLOAT,
                queryShape,
                8.0e-4f,
                8.0e-4f);
    }

    @Test
    @DisplayName("rope: standard/NeoX partial rotation preserves a feature-strided rank-3 view")
    void ropeModesTailAndFeatureStridesCreateSinglePipelinesAndReplay() {
        final int batch = 2;
        final int sequence = 3;
        final int headDimension = 8;
        final int rotaryDimensions = 6;
        final int positionOffset = 5;
        final double frequencyBase = 1000.0;
        final double frequencyScale = 0.75;
        final long[] shape = {batch, sequence, headDimension};
        final int length = batch * sequence * headDimension;

        for (int mode : new int[]{0, 1}) {
            final List<InputSpec> inputs = Collections.singletonList(
                    new InputSpec(
                            "x",
                            DataType.FLOAT,
                            shape,
                            step -> featureStridedInput(
                                    step, batch, sequence, headDimension),
                            true));
            runStrictSingleDispatch(
                    "rope mode=" + mode + " rank-3 feature-stride=2 partial-tail",
                    "rope",
                    inputs,
                    (sd, variables) -> new RoPE(
                            sd,
                            variables.get("x"),
                            mode,
                            positionOffset,
                            rotaryDimensions,
                            frequencyBase,
                            frequencyScale).outputVariable(),
                    step -> ropeOracle(
                            generalValues(step, length, 0.0375f, -0.65f),
                            batch,
                            sequence,
                            1,
                            headDimension,
                            mode,
                            positionOffset,
                            rotaryDimensions,
                            frequencyBase,
                            frequencyScale),
                    DataType.FLOAT,
                    shape,
                    4.0e-4f,
                    4.0e-4f);
        }

        final List<InputSpec> identityInputs = Collections.singletonList(
                new InputSpec("x", new long[]{2, 3, 1},
                        step -> generalValues(step, 6, 0.2f, -0.5f)));
        runStrictSingleDispatch(
                "rope width-1 identity",
                "rope",
                identityInputs,
                (sd, variables) -> new RoPE(
                        sd, variables.get("x"), 0, 3, 0,
                        frequencyBase, frequencyScale).outputVariable(),
                step -> generalValues(step, 6, 0.2f, -0.5f),
                DataType.FLOAT,
                new long[]{2, 3, 1},
                0.0f,
                0.0f);
    }

    @Test
    @DisplayName("rope_bp/fused_rope_bp: inverse rotation replays one strided rank-3 pipeline")
    void ropeBackwardVariantsCreateSinglePipelinesAndReplay() {
        final int batch = 2;
        final int sequence = 3;
        final int headDimension = 8;
        final int rotaryDimensions = 6;
        final int positionOffset = 4;
        final double frequencyBase = 2000.0;
        final double frequencyScale = 0.625;
        final long[] shape = {batch, sequence, headDimension};
        final int length = batch * sequence * headDimension;

        for (String opName : new String[]{"rope_bp", "fused_rope_bp"}) {
            for (int mode : new int[]{0, 1}) {
                final List<InputSpec> inputs = List.of(
                        new InputSpec(
                                "x",
                                DataType.FLOAT,
                                shape,
                                step -> featureStridedInput(
                                        step, batch, sequence, headDimension),
                                true),
                        new InputSpec(
                                "gradient",
                                DataType.FLOAT,
                                shape,
                                step -> featureStridedInput(
                                        step + 9,
                                        batch,
                                        sequence,
                                        headDimension),
                                true));
                runStrictSingleDispatch(
                        opName + " mode=" + mode
                                + " rank-3 feature-stride=2 partial-tail",
                        opName,
                        inputs,
                        (sd, variables) -> ("rope_bp".equals(opName)
                                ? new RoPEBp(sd, variables.get("x"), variables.get("gradient"),
                                        mode, positionOffset, rotaryDimensions, frequencyBase, frequencyScale)
                                : new FusedRoPEBp(sd, variables.get("x"), variables.get("gradient"),
                                        mode, positionOffset, frequencyBase, frequencyScale, rotaryDimensions))
                                .outputVariable(),
                        step -> ropeBackwardOracle(
                                generalValues(
                                        step + 9,
                                        length,
                                        0.0375f,
                                        -0.65f),
                                batch,
                                sequence,
                                1,
                                headDimension,
                                mode,
                                positionOffset,
                                rotaryDimensions,
                                frequencyBase,
                                frequencyScale),
                        DataType.FLOAT,
                        shape,
                        4.0e-4f,
                        4.0e-4f);
            }
        }
    }

    @Test
    @DisplayName("apply_alibi: exact per-head slopes replay one rank-4 pipeline")
    void applyAlibiCreatesSinglePipelineAndReplay() {
        final int batch = 2;
        final int heads = 3;
        final int queries = 4;
        final int keys = 5;
        final int length = batch * heads * queries * keys;
        final long[] shape = {batch, heads, queries, keys};
        final List<InputSpec> inputs = Collections.singletonList(
                new InputSpec("scores", shape,
                        step -> generalValues(step, length, 0.04f, -0.35f)));

        runStrictSingleDispatch(
                "apply_alibi heads=3 rank-4",
                "apply_alibi",
                inputs,
                (sd, variables) -> new ApplyAlibi(
                        sd, variables.get("scores"), heads).outputVariable(),
                step -> alibiOracle(
                        generalValues(step, length, 0.04f, -0.35f),
                        batch, heads, queries, keys),
                DataType.FLOAT,
                shape,
                3.0e-5f,
                3.0e-5f);
    }

    @Test
    @DisplayName("vision_embedding_merge: INT32 tokens select per-batch vision prefixes in one pipeline")
    void visionEmbeddingMergeCreatesSinglePipelineAndReplay() {
        final int batch = 2;
        final int sequence = 5;
        final int hidden = 4;
        final int visionTokens = 3;
        final int targetTokenId = 99;
        final long[] outputShape = {batch, sequence, hidden};
        final List<InputSpec> inputs = List.of(
                new InputSpec("text", outputShape,
                        step -> generalValues(step, batch * sequence * hidden,
                                0.055f, -0.75f)),
                new InputSpec("vision", new long[]{batch, visionTokens, hidden},
                        step -> generalValues(step + 7, batch * visionTokens * hidden,
                                0.075f, 0.35f)),
                new InputSpec("tokens", DataType.INT32,
                        new long[]{batch, sequence},
                        step -> visionTokenIds(step, batch, sequence, targetTokenId)));

        runStrictSingleDispatch(
                "vision_embedding_merge target=99",
                "vision_embedding_merge",
                inputs,
                (sd, variables) -> new VisionEmbeddingMerge(
                        sd,
                        variables.get("text"),
                        variables.get("vision"),
                        variables.get("tokens"),
                        targetTokenId).outputVariable(),
                step -> visionMergeOracle(
                        generalValues(step, batch * sequence * hidden,
                                0.055f, -0.75f),
                        generalValues(step + 7, batch * visionTokens * hidden,
                                0.075f, 0.35f),
                        visionTokenIds(step, batch, sequence, targetTokenId),
                        batch, sequence, hidden, visionTokens, targetTokenId),
                DataType.FLOAT,
                outputShape,
                0.0f,
                0.0f);
    }

    @Test
    @DisplayName("logsumexp/variance/stdev: rank-N reductions replay one AccT pipeline")
    void statisticalReductionsCreateSinglePipelinesAndReplay() {
        final int batch = 2;
        final int middle = 3;
        final int width = 4;
        final int length = batch * middle * width;
        final long[] inputShape = {batch, middle, width};

        final List<InputSpec> logSumExpInputs = Collections.singletonList(
                new InputSpec("x", inputShape,
                        step -> generalValues(step, length, 0.11f, -0.85f)));
        runStrictSingleDispatch(
                "reduce_logsumexp axes=[0,2] keepDims=true",
                "reduce_logsumexp",
                logSumExpInputs,
                (sd, variables) -> new LogSumExp(
                        sd, variables.get("x"), true, new long[]{0, 2})
                        .outputVariable(),
                step -> logSumExpAxesZeroTwoOracle(
                        generalValues(step, length, 0.11f, -0.85f),
                        batch, middle, width),
                DataType.FLOAT,
                new long[]{1, middle, 1},
                5.0e-5f,
                5.0e-5f);

        final List<InputSpec> varianceInputs = Collections.singletonList(
                new InputSpec("x", DataType.INT32, inputShape,
                        step -> integerValues(step, length)));
        runStrictSingleDispatch(
                "reduce_variance INT32 axes=[0,2] biasCorrected=true",
                "reduce_variance",
                varianceInputs,
                (sd, variables) -> {
                    // The constructor sets bArgs [keepDims, biasCorrected] (reduceVariance.cpp reads
                    // B_ARG(1)); appending another pair would leave biasCorrected false.
                    DynamicCustomOp op = new ReduceVariance(
                            sd, variables.get("x"), false, true, 0, 2);
                    return op.outputVariable();
                },
                step -> statisticalAxesZeroTwoOracle(
                        integerValues(step, length), batch, middle, width,
                        true, false),
                DataType.FLOAT,
                new long[]{middle},
                2.0e-5f,
                2.0e-5f);

        final List<InputSpec> stdevInputs = Collections.singletonList(
                new InputSpec("x", DataType.INT32, inputShape,
                        step -> integerValues(step + 5, length)));
        runStrictSingleDispatch(
                "reduce_stdev INT32 axes=[0,2] keepDims=true",
                "reduce_stdev",
                stdevInputs,
                (sd, variables) -> {
                    // The constructor sets bArgs [keepDims, biasCorrected] (reduce_stdev reads B_ARG(0/1)).
                    DynamicCustomOp op = new ReduceStDev(
                            sd, variables.get("x"), true, false, 0, 2);
                    return op.outputVariable();
                },
                step -> statisticalAxesZeroTwoOracle(
                        integerValues(step + 5, length), batch, middle, width,
                        false, true),
                DataType.FLOAT,
                new long[]{1, middle, 1},
                2.0e-5f,
                2.0e-5f);
    }

    @Test
    @DisplayName("sum/mean/max/min/prod: shared reduction traits cover integer, strided, F-order, and full axes")
    void baseReductionsCreateSinglePipelinesAndReplay() {
        final int batch = 2;
        final int rows = 3;
        final int width = 5;
        final int length = batch * rows * width;
        final long[] inputShape = {batch, rows, width};
        final long[] outputShape = {batch, rows};

        for (String opName : new String[]{
                "reduce_sum", "reduce_mean", "reduce_max",
                "reduce_min", "reduce_prod"}) {
            final DataType dataType = opName.equals("reduce_mean")
                    ? DataType.FLOAT
                    : DataType.INT32;
            final List<InputSpec> inputs = Collections.singletonList(
                    new InputSpec(
                            "x",
                            dataType,
                            inputShape,
                            step -> transformedReductionStridedInput(
                                    dataType, step, batch, rows, width),
                            true));
            runStrictSingleDispatch(
                    opName + " " + dataType
                            + " feature-stride=2 axis=-1",
                    opName,
                    inputs,
                    (sd, variables) -> createCanonicalBaseReduction(
                            opName, sd, variables.get("x")),
                    step -> baseLastAxisReductionOracle(
                            transformedReductionValues(dataType, step, length),
                            batch * rows,
                            width,
                            opName),
                    dataType,
                    outputShape,
                    dataType == DataType.FLOAT ? 1.0e-5f : 0.0f,
                    dataType == DataType.FLOAT ? 1.0e-5f : 0.0f);
        }

        final List<InputSpec> fullReductionInputs = Collections.singletonList(
                new InputSpec(
                        "x",
                        DataType.FLOAT,
                        inputShape,
                        step -> denseFortranInput(
                                transformedReductionValues(
                                        DataType.FLOAT, step + 9, length),
                                inputShape),
                        true));
        runStrictSingleDispatch(
                "reduce_sum dense-F full-axis scalar output",
                "reduce_sum",
                fullReductionInputs,
                (sd, variables) -> new Sum(sd, variables.get("x"), false, new long[0]).outputVariable(),
                step -> baseLastAxisReductionOracle(
                        transformedReductionValues(
                                DataType.FLOAT, step + 9, length),
                        1,
                        length,
                        "reduce_sum"),
                DataType.FLOAT,
                new long[0],
                1.0e-5f,
                1.0e-5f);
    }

    @Test
    @DisplayName("argmax/argmin: trait-selected index reductions preserve strided views and first ties")
    void indexReductionsCreateSinglePipelinesAndReplay() {
        final int batch = 2;
        final int rows = 3;
        final int width = 5;
        final long[] inputShape = {batch, rows, width};
        final long[] outputShape = {batch, rows};

        for (String opName : new String[]{"argmax", "argmin"}) {
            final boolean maximum = opName.equals("argmax");
            final List<InputSpec> inputs = Collections.singletonList(
                    new InputSpec(
                            "x",
                            DataType.FLOAT,
                            inputShape,
                            step -> argReductionStridedInput(
                                    step, batch, rows, width),
                            true));
            runStrictSingleDispatch(
                    opName + " FLOAT feature-stride=2 axis=-1 INT32 output",
                    opName,
                    inputs,
                    (sd, variables) -> {
                        DynamicCustomOp op = "argmax".equals(opName)
                                ? new ArgMax(sd, new SDVariable[]{variables.get("x")}, false, DataType.INT32)
                                : new ArgMin(sd, new SDVariable[]{variables.get("x")}, false, DataType.INT32);
                        op.addIArgument(-1);
                        return op.outputVariable();
                    },
                    step -> argReductionOracle(
                            argReductionValues(step, batch, rows, width),
                            batch * rows, width, maximum),
                    DataType.INT32,
                    outputShape,
                    0.0f,
                    0.0f);
        }
    }

    @Test
    @DisplayName("trait-composed square/absolute reductions replay one strided pipeline")
    void transformedReductionsCreateSinglePipelinesAndReplay() {
        final int batch = 2;
        final int rows = 3;
        final int width = 5;
        final int length = batch * rows * width;
        final long[] inputShape = {batch, rows, width};
        final long[] outputShape = {batch, rows};

        for (DataType inputDataType : new DataType[]{DataType.FLOAT, DataType.INT32}) {
            final List<InputSpec> inputs = Collections.singletonList(
                    new InputSpec(
                            "x",
                            inputDataType,
                            inputShape,
                            step -> transformedReductionStridedInput(
                                    inputDataType, step, batch, rows, width),
                            true));
            for (String opName : new String[]{"reduce_sqnorm", "reduce_norm_max"}) {
                final boolean squareAndSum = opName.equals("reduce_sqnorm");
                runStrictSingleDispatch(
                        opName + " " + inputDataType
                                + " feature-stride=2 axis=-1 FLOAT output",
                        opName,
                        inputs,
                        (sd, variables) -> (squareAndSum
                                ? new SquaredNorm(sd, variables.get("x"), false, -1)
                                : new ReduceNormMax(sd, variables.get("x"), false, -1))
                                .outputVariable(),
                        step -> transformedLastAxisReductionOracle(
                                transformedReductionValues(
                                        inputDataType, step, length),
                                batch * rows,
                                width,
                                squareAndSum),
                        DataType.FLOAT,
                        outputShape,
                        1.0e-4f,
                        1.0e-4f);
            }
        }
    }

    @Test
    @DisplayName("argamax/argamin: absolute-input trait covers FLOAT and signed INT32 views")
    void absoluteIndexReductionsCreateSinglePipelinesAndReplay() {
        final int batch = 2;
        final int rows = 3;
        final int width = 7;
        final long[] inputShape = {batch, rows, width};
        final long[] outputShape = {batch, rows};

        for (DataType inputDataType : new DataType[]{DataType.FLOAT, DataType.INT32}) {
            final List<InputSpec> inputs = Collections.singletonList(
                    new InputSpec(
                            "x",
                            inputDataType,
                            inputShape,
                            step -> absoluteArgReductionStridedInput(
                                    inputDataType, step, batch, rows, width),
                            true));
            for (String opName : new String[]{"argamax", "argamin"}) {
                final boolean maximum = opName.equals("argamax");
                runStrictSingleDispatch(
                        opName + " " + inputDataType
                                + " feature-stride=2 axis=-1 INT32 output",
                        opName,
                        inputs,
                        (sd, variables) -> {
                            DynamicCustomOp op = "argamax".equals(opName)
                                    ? new ArgAmax(sd, new SDVariable[]{variables.get("x")}, false, DataType.INT32)
                                    : new ArgAmin(sd, new SDVariable[]{variables.get("x")}, false, DataType.INT32);
                            op.addIArgument(-1);
                            return op.outputVariable();
                        },
                        step -> absoluteArgReductionOracle(
                                absoluteArgReductionValues(
                                        inputDataType, step, batch, rows, width),
                                batch * rows,
                                width,
                                maximum),
                        DataType.INT32,
                        outputShape,
                        0.0f,
                        0.0f);
            }
        }
    }

    @Test
    @DisplayName("identity aliases; stop_gradient/identity_bp copy their selected input")
    void sameShapeCopySchedulesCreateSinglePipelinesAndReplay() {
        final long[] shape = {2, 3, 4};
        final int length = 24;
        final List<InputSpec> inputs = Collections.singletonList(
                new InputSpec(
                        "x",
                        DataType.FLOAT,
                        shape,
                        step -> transformedReductionStridedInput(
                                DataType.FLOAT, step, 2, 3, 4),
                        true));

        runStrictAliasReplay(
                "identity rank-3 feature-stride=2",
                "identity",
                inputs,
                (sd, variables) -> sd.identity(variables.get("x")),
                step -> transformedReductionValues(
                        DataType.FLOAT, step, length),
                DataType.FLOAT,
                shape,
                0.0f,
                0.0f);

        runStrictSingleDispatch(
                "stop_gradient rank-3 feature-stride=2",
                "stop_gradient",
                inputs,
                (sd, variables) -> new StopGradient(sd, variables.get("x")).outputVariable(),
                step -> transformedReductionValues(
                        DataType.FLOAT, step, length),
                DataType.FLOAT,
                shape,
                0.0f,
                0.0f);

        final List<InputSpec> backwardInputs = List.of(
                new InputSpec("activation", shape,
                        step -> generalValues(step + 31, length, 0.13f, -2.0f)),
                new InputSpec(
                        "gradient",
                        DataType.FLOAT,
                        shape,
                        step -> transformedReductionStridedInput(
                                DataType.FLOAT, step + 7, 2, 3, 4),
                        true));
        runStrictSingleDispatch(
                "identity_bp follows trailing gradient payload",
                "identity_bp",
                backwardInputs,
                (sd, variables) -> new IdentityBp(
                        sd,
                        variables.get("activation"),
                        variables.get("gradient")).outputVariable(),
                step -> transformedReductionValues(
                        DataType.FLOAT, step + 7, length),
                DataType.FLOAT,
                shape,
                0.0f,
                0.0f);
    }

    @Test
    @DisplayName("identity_n: heterogeneous shapes copy every destination in one dispatch")
    void identityNMultiDestinationCopyCreatesSinglePipelineAndReplays() {
        final long[] leftShape = {2, 3};
        final long[] rightShape = {2, 2, 2};
        final List<InputSpec> inputs = List.of(
                new InputSpec(
                        "left",
                        leftShape,
                        step -> generalValues(step, 6, 0.17f, -0.9f)),
                new InputSpec(
                        "right",
                        DataType.FLOAT,
                        rightShape,
                        step -> transformedReductionStridedInput(
                                DataType.FLOAT, step + 11, 2, 2, 2),
                        true));

        runStrictMultiOutputSingleDispatch(
                "identity_n two differently-shaped destinations",
                "identity_n",
                inputs,
                (sd, variables) -> new IdentityN(
                        sd,
                        new SDVariable[]{variables.get("left"), variables.get("right")}).outputVariables(),
                List.of(
                        new OutputSpec(
                                DataType.FLOAT,
                                leftShape,
                                step -> generalValues(
                                        step, 6, 0.17f, -0.9f),
                                0.0f,
                                0.0f),
                        new OutputSpec(
                                DataType.FLOAT,
                                rightShape,
                                step -> transformedReductionValues(
                                        DataType.FLOAT, step + 11, 8),
                                0.0f,
                                0.0f)));
    }

    @Test
    @DisplayName("linear_copy: structural shape input drives dense C/F raw-copy pipelines")
    void structuralLinearCopyCreatesSinglePipelinesAndReplay() {
        final long[] inputShape = {2, 3, 4};
        final int inputLength = 24;

        final List<InputSpec> truncatingInputs = List.of(
                new InputSpec(
                        "x",
                        inputShape,
                        step -> generalValues(step, inputLength, 0.11f, -0.8f)),
                new InputSpec(
                        "shape",
                        DataType.INT32,
                        new long[]{2},
                        step -> new float[]{3.0f, 4.0f}));
        runStrictSingleDispatch(
                "linear_copy dense-C rank-change truncation",
                "linear_copy",
                truncatingInputs,
                (sd, variables) -> new LinearCopy(
                        sd,
                        variables.get("x"),
                        variables.get("shape")).outputVariable(),
                step -> {
                    float[] source =
                            generalValues(step, inputLength, 0.11f, -0.8f);
                    float[] output = new float[12];
                    System.arraycopy(source, 0, output, 0, output.length);
                    return output;
                },
                DataType.FLOAT,
                new long[]{3, 4},
                0.0f,
                0.0f);

        final long[] fortranOutputShape = {4, 6};
        final List<InputSpec> fortranInputs = List.of(
                new InputSpec(
                        "x",
                        DataType.FLOAT,
                        inputShape,
                        step -> denseFortranInput(
                                transformedReductionValues(
                                        DataType.FLOAT, step + 5, inputLength),
                                inputShape),
                        true),
                new InputSpec(
                        "shape",
                        DataType.INT32,
                        new long[]{2},
                        step -> new float[]{4.0f, 6.0f}));
        runStrictSingleDispatch(
                "linear_copy dense-F rank-change full copy",
                "linear_copy",
                fortranInputs,
                (sd, variables) -> new LinearCopy(
                        sd,
                        variables.get("x"),
                        variables.get("shape")).outputVariable(),
                step -> linearCopyFortranOracle(
                        transformedReductionValues(
                                DataType.FLOAT, step + 5, inputLength),
                        inputShape,
                        fortranOutputShape),
                DataType.FLOAT,
                fortranOutputShape,
                0.0f,
                0.0f);
    }

    @Test
    @DisplayName("biasadd/prelu/batchnorm: broadcast normalization replays one pipeline")
    void broadcastNormalizationCreateSinglePipelinesAndReplay() {
        final int batch = 2;
        final int channels = 3;
        final int width = 4;
        final int length = batch * channels * width;
        final long[] shape = {batch, channels, width};

        // biasadd's own DECLARE_TYPES (bias_add.cpp:72-78) is ALL_FLOATS only for
        // x, bias and the output, and the compiled kernel confirms it: addBias.cpp's
        // only instantiation is BUILD_DOUBLE_SELECTOR(..., SD_FLOAT_TYPES,
        // SD_FLOAT_TYPES) -- there is no int instantiation at all. The positive
        // cases below therefore cover both channel layouts in FLOAT; the INT32
        // case is a negative case asserting the same rejection every backend
        // gives, not a Vulkan-only capability.
        for (boolean nchw : new boolean[]{true, false}) {
            final boolean isNchw = nchw;
            final long[] biasAddShape = isNchw ? shape : new long[]{batch, width, channels};
            final List<InputSpec> biasAddInputs = List.of(
                    new InputSpec("x", biasAddShape,
                            step -> generalValues(step, length, 0.21f, -0.4f)),
                    new InputSpec("bias", new long[]{channels},
                            step -> generalValues(step + 3, channels, 0.17f, -0.3f)));
            runStrictSingleDispatch(
                    "biasadd FLOAT input FLOAT bias " + (isNchw ? "NCHW" : "NHWC"),
                    "biasadd",
                    biasAddInputs,
                    (sd, variables) -> {
                        DynamicCustomOp op = new BiasAdd(sd,
                                variables.get("x"), variables.get("bias"), isNchw);
                        return op.outputVariable();
                    },
                    step -> isNchw
                            ? biasAddNchwOracle(
                                    generalValues(step, length, 0.21f, -0.4f),
                                    generalValues(step + 3, channels, 0.17f, -0.3f),
                                    batch, channels, width)
                            : biasAddNhwcOracle(
                                    generalValues(step, length, 0.21f, -0.4f),
                                    generalValues(step + 3, channels, 0.17f, -0.3f),
                                    batch, width, channels),
                    DataType.FLOAT,
                    biasAddShape,
                    0.0f,
                    0.0f);
        }
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new BiasAdd(
                Nd4j.ones(DataType.INT32, shape), Nd4j.ones(DataType.FLOAT, channels), true)),
                "biasadd INT32 input is rejected");

        final List<InputSpec> preluInputs = List.of(
                new InputSpec("x", shape,
                        step -> generalValues(step, length, 0.19f, -1.25f)),
                new InputSpec("alpha", new long[]{channels, width},
                        step -> generalValues(step + 11, channels * width,
                                0.025f, 0.05f)));
        runStrictSingleDispatch(
                "prelu unshared rank-3 alpha=[3,4]",
                "prelu",
                preluInputs,
                (sd, variables) -> new PRelu(
                        sd, variables.get("x"), variables.get("alpha"))
                        .outputVariable(),
                step -> preluOracle(
                        generalValues(step, length, 0.19f, -1.25f),
                        generalValues(step + 11, channels * width,
                                0.025f, 0.05f),
                        batch, channels, width),
                DataType.FLOAT,
                shape,
                0.0f,
                0.0f);

        final double epsilon = 1.0e-4;
        final List<InputSpec> batchNormInputs = List.of(
                new InputSpec("x", shape,
                        step -> generalValues(step, length, 0.08f, -0.6f)),
                new InputSpec("mean", new long[]{width},
                        step -> generalValues(step + 2, width, 0.04f, -0.1f)),
                new InputSpec("variance", new long[]{width},
                        step -> positiveVarianceValues(step, width)),
                new InputSpec("gamma", new long[]{width},
                        step -> generalValues(step + 5, width, 0.03f, 0.8f)),
                new InputSpec("beta", new long[]{width},
                        step -> generalValues(step + 7, width, 0.025f, -0.2f)));
        runStrictSingleDispatch(
                "batchnorm axis=2 scale+offset",
                "batchnorm",
                batchNormInputs,
                (sd, variables) -> new BatchNorm(
                        sd,
                        variables.get("x"),
                        variables.get("mean"),
                        variables.get("variance"),
                        variables.get("gamma"),
                        variables.get("beta"),
                        epsilon,
                        new int[]{2}).outputVariable(),
                step -> batchNormOracle(
                        generalValues(step, length, 0.08f, -0.6f),
                        generalValues(step + 2, width, 0.04f, -0.1f),
                        positiveVarianceValues(step, width),
                        generalValues(step + 5, width, 0.03f, 0.8f),
                        generalValues(step + 7, width, 0.025f, -0.2f),
                        batch, channels, width, epsilon),
                DataType.FLOAT,
                shape,
                2.0e-4f,
                2.0e-4f);
    }

    @Test
    @DisplayName("fill_as: frozen scalar fills strided and integer tensors in one pipeline")
    void fillAsCreatesSinglePipelineAndReplay() {
        final long[] shape = {2, 3, 4};
        final int length = 24;
        final double floatingValue = 2.75;
        final List<InputSpec> stridedFloatInput = Collections.singletonList(
                new InputSpec(
                        "x",
                        DataType.FLOAT,
                        shape,
                        step -> featureStridedInput(step, 2, 3, 4),
                        true));
        runStrictSingleDispatch(
                "fill_as FLOAT feature-strided donor",
                "fill_as",
                stridedFloatInput,
                (sd, variables) -> new FillAs(sd, variables.get("x"), floatingValue).outputVariable(),
                step -> constantValues(length, (float) floatingValue),
                DataType.FLOAT,
                shape,
                0.0f,
                0.0f);

        final double integerValue = -7.0;
        final List<InputSpec> integerInput = Collections.singletonList(
                new InputSpec(
                        "x",
                        DataType.INT32,
                        shape,
                        step -> integerValues(step, length)));
        runStrictSingleDispatch(
                "fill_as INT32 donor with TArg conversion",
                "fill_as",
                integerInput,
                (sd, variables) -> new FillAs(sd, variables.get("x"), integerValue).outputVariable(),
                step -> constantValues(length, (float) integerValue),
                DataType.INT32,
                shape,
                0.0f,
                0.0f);
    }

    @Test
    @DisplayName("zeros_as/ones_as/triu/triu_bp: generated and triangular tensors replay real pipelines")
    void generatedAndTriangularTensorsCreateSinglePipelinesAndReplay() {
        final long[] shape = {2, 3, 4};
        final int length = 24;
        final List<InputSpec> integerInput = Collections.singletonList(
                new InputSpec("x", DataType.INT32, shape,
                        step -> integerValues(step, length)));

        runStrictSingleDispatch(
                "zeros_as INT32 rank-3",
                // zeros_as.cpp:43 DECLARE_SYN(zeroslike, zeros_as) -- "zeros_as" is the
                // canonical native registration, but ZerosLike.opName() (the only Java-side
                // class for this op family) deliberately returns the synonym "zeroslike",
                // not "zeros_as": TensorflowOpDeclarations.kt:2378 and nd4j-op-def.pbtxt:31059
                // both key TF import resolution for TF's ZerosLike op on that exact string, so
                // ZerosLike.opName() cannot be changed to "zeros_as" without breaking TF import
                // (unlike OnesAs/OnesLike, which share the canonical "ones_as" because no import
                // mapping depends on a separate "oneslike" synonym). The DSP plan compiler
                // (NativePlanCompiler.cpp:497) copies node->opName() verbatim into
                // slot.ident.opName with no re-canonicalization, so the compiled slot reports
                // "zeroslike" here, not "zeros_as"; match that.
                "zeroslike",
                integerInput,
                (sd, variables) -> sd.zerosLike(variables.get("x")),
                step -> constantValues(length, 0.0f),
                DataType.INT32,
                shape,
                0.0f,
                0.0f);

        runStrictSingleDispatch(
                "ones_as INT32 shape donor with FLOAT output",
                "ones_as",
                integerInput,
                (sd, variables) -> new OnesAs(sd, variables.get("x"), DataType.FLOAT).outputVariable(),
                step -> constantValues(length, 1.0f),
                DataType.FLOAT,
                shape,
                0.0f,
                0.0f);

        final List<InputSpec> triangularInput = Collections.singletonList(
                new InputSpec("x", shape,
                        step -> generalValues(step, length, 0.12f, -0.8f)));
        runStrictSingleDispatch(
                "triu batched rectangular matrices diagonal=1",
                "triu",
                triangularInput,
                (sd, variables) -> new Triu(sd, variables.get("x"), 1).outputVariable(),
                step -> triuOracle(
                        generalValues(step, length, 0.12f, -0.8f),
                        2, 3, 4, 1),
                DataType.FLOAT,
                shape,
                0.0f,
                0.0f);

        final List<InputSpec> triangularGradientInputs = List.of(
                new InputSpec("x", shape,
                        step -> generalValues(step, length, 0.07f, -0.35f)),
                new InputSpec("grad", shape,
                        step -> generalValues(step + 4, length, 0.16f, -1.1f)));
        runStrictSingleDispatch(
                "triu_bp masks upstream gradient diagonal=-1",
                "triu_bp",
                triangularGradientInputs,
                (sd, variables) -> {
                    DynamicCustomOp op = new TriuBp(sd,
                            variables.get("x"), variables.get("grad"));
                    op.addIArgument(-1);
                    return op.outputVariable();
                },
                step -> triuOracle(
                        generalValues(step + 4, length, 0.16f, -1.1f),
                        2, 3, 4, -1),
                DataType.FLOAT,
                shape,
                0.0f,
                0.0f);
    }

    @Test
    @DisplayName("shape_of/onehot: static metadata generates tensors in one real pipeline")
    void shapeAndOneHotGenerationCreateSinglePipelinesAndReplay() {
        final long[] donorShape = {2, 3, 4};
        final List<InputSpec> shapeInputs = Collections.singletonList(
                new InputSpec(
                        "x",
                        DataType.FLOAT,
                        donorShape,
                        step -> featureStridedInput(step, 2, 3, 4),
                        true));
        runStrictFrozenConstantDispatch(
                "shape_of INT32 from rank-3 feature-strided view",
                "shape_of",
                shapeInputs,
                (sd, variables) -> {
                    Shape op = new Shape(sd, variables.get("x"));
                    op.addDArgument(DataType.INT32);
                    return op.outputVariable();
                },
                step -> new float[]{2.0f, 3.0f, 4.0f},
                DataType.INT32,
                new long[]{3},
                0.0f,
                0.0f);

        final int rows = 2;
        final int columns = 3;
        final int depth = 4;
        final int axis = 1;
        final double on = 2.5;
        final double off = -0.25;
        final List<InputSpec> oneHotInputs = Collections.singletonList(
                new InputSpec("indices", new long[]{rows, columns},
                        VulkanKernelEmitterStrictReplayTest::oneHotIndexValues));
        runStrictSingleDispatch(
                "onehot FLOAT indices axis=1 with static on/off values",
                "onehot",
                oneHotInputs,
                (sd, variables) -> new OneHot(sd, variables.get("indices"),
                        depth, axis, on, off, DataType.FLOAT).outputVariable(),
                step -> oneHotOracle(
                        oneHotIndexValues(step), rows, columns,
                        axis, depth, (float) on, (float) off),
                DataType.FLOAT,
                new long[]{rows, depth, columns},
                0.0f,
                0.0f);
    }

    @Test
    @DisplayName("lin_space: the zero-input argument form executes one output-only fp64 pipeline then freezes")
    void zeroInputLinspaceCreatesSinglePipelineAndFreezes() {
        VulkanTestDevices.assumeFp64(nativeOps, selectedDeviceId);
        final int steps = 7;
        final double start = -1.5;
        final double end = 1.5;
        runStrictFrozenConstantDispatch(
                "lin_space static endpoint form",
                "lin_space",
                Collections.emptyList(),
                (sd, variables) -> new Linspace(sd, start, end, steps, DataType.FLOAT, true).outputVariable(),
                step -> linSpaceOracle(start, end, steps),
                DataType.FLOAT,
                new long[]{steps},
                0.0f,
                0.0f);
        // lin_space.cpp: endSpecified = numB() > 0 ? B_ARG(0) : nInputs >= 2, so without a
        // BArg the zero-input form treats T_ARG(1) as the step.
        final double stepSize = 0.375;
        runStrictFrozenConstantDispatch(
                "lin_space static step form without BArgs",
                "lin_space",
                Collections.emptyList(),
                (sd, variables) -> new Linspace(sd, start, stepSize, steps, DataType.FLOAT, false).outputVariable(),
                step -> rangeOracle(start, stepSize, steps),
                DataType.FLOAT,
                new long[]{steps},
                0.0f,
                0.0f);
    }

    @Test
    @DisplayName("eye/range: zero-input constants execute one output-only pipeline then freeze")
    void zeroInputGenerationCreatesSinglePipelinesAndFreezes() {
        final int batches = 2;
        final int rows = 3;
        final int columns = 4;
        runStrictFrozenConstantDispatch(
                "eye F-order batched rectangular matrices",
                "eye",
                Collections.emptyList(),
                (sd, variables) -> {
                    DynamicCustomOp op = new Eye(sd, rows, columns, DataType.FLOAT, new long[]{batches});
                    return op.outputVariable();
                },
                step -> eyeOracle(batches, rows, columns),
                DataType.FLOAT,
                new long[]{batches, rows, columns},
                0.0f,
                0.0f);

        final double rangeStart = 2.25;
        final double rangeLimit = -1.75;
        final double rangeDelta = -0.5;
        final int rangeSteps = 8;
        runStrictFrozenConstantDispatch(
                "range static TArgs FLOAT descending",
                "range",
                Collections.emptyList(),
                (sd, variables) -> {
                    DynamicCustomOp op = new Range(sd, rangeStart, rangeLimit, rangeDelta, DataType.FLOAT);
                    return op.outputVariable();
                },
                step -> rangeOracle(rangeStart, rangeDelta, rangeSteps),
                DataType.FLOAT,
                new long[]{rangeSteps},
                0.0f,
                0.0f);

        final int integerRangeStart = -5;
        final int integerRangeLimit = 8;
        final int integerRangeDelta = 3;
        final int integerRangeSteps = 5;
        runStrictFrozenConstantDispatch(
                "range static IArgs INT32 ascending",
                "range",
                Collections.emptyList(),
                (sd, variables) -> new Range(sd,
                        (long) integerRangeStart, (long) integerRangeLimit, (long) integerRangeDelta,
                        DataType.INT32).outputVariable(),
                step -> rangeOracle(
                        integerRangeStart,
                        integerRangeDelta,
                        integerRangeSteps),
                DataType.INT32,
                new long[]{integerRangeSteps},
                0.0f,
                0.0f);
    }

    /**
     * Companion to {@link #zeroInputGenerationCreatesSinglePipelinesAndFreezes()}:
     * that test only exercises FLOAT. eye.cpp's own {@code DECLARE_TYPES} admits the full
     * {@code {ALL_FLOATS, ALL_INTS, BOOL}} output family. Vulkan's coverage of the {@code eye}
     * row is the central registry verdict ({@code admitOnRegisteredLane(kEngineVulkan, ...)}
     * over the lane's registered tables), held here to that full family, narrow 8/16-bit
     * storage included (the lowering only ever stores a
     * 0 or 1 {@code scalarConstant} built in the output's own element type -- the same
     * trivially-exact contract {@code CAST}/{@code ASSIGN} already rely on). {@link #eyeOracle}'s
     * 0/1 values are exactly representable in every one of these dtypes, so the tolerance stays
     * 0.0f/0.0f for all of them, identical to the FLOAT case.
     */
    @Test
    @DisplayName("eye: the literal IArgs identity form covers every native output dtype")
    void eyeLiteralFormCoversEveryNativeOutputDtype() {
        final int batches = 2;
        final int rows = 3;
        final int columns = 4;
        for (DataType type : new DataType[]{
                DataType.BOOL,
                DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16,
                DataType.INT, DataType.UINT32, DataType.LONG, DataType.UINT64,
                DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE}) {
            if (type == DataType.HALF) {
                VulkanTestDevices.assumeFp16(nativeOps, selectedDeviceId);
            }
            if (type == DataType.DOUBLE || type == DataType.LONG || type == DataType.UINT64) {
                // DOUBLE needs shaderFloat64; LONG/UINT64 need shaderInt64 -- both are probed
                // together by assumeFp64 (VulkanTestDevices.java's own doc: "needs fp64 compute
                // on Vulkan (shaderFloat64 and shaderInt64)").
                VulkanTestDevices.assumeFp64(nativeOps, selectedDeviceId);
            }
            runStrictFrozenConstantDispatch(
                    "eye literal IArgs identity (" + type + ")",
                    "eye",
                    Collections.emptyList(),
                    (sd, variables) -> new Eye(sd, rows, columns, type, new long[]{batches}).outputVariable(),
                    step -> eyeOracle(batches, rows, columns),
                    type,
                    new long[]{batches, rows, columns},
                    0.0f,
                    0.0f);
        }
    }

    /**
     * Vulkan's coverage of the {@code eye} row is the central registry verdict; the tensor-input
     * form accepts one or more wired inputs, mirroring eye.cpp's own
     * {@code DECLARE_SHAPE_FN}: {@code block.width()==0} takes the IArgs literal path (covered by
     * {@link #eyeLiteralFormCoversEveryNativeOutputDtype()}); {@code block.width()>0} concatenates
     * every wired 1D input's elements, in wiring order, into one {@code params} vector before
     * applying the same order-marker + rows/cols/batch-dims decode. Concatenation means an
     * N-operand split of the same {@code params} list resolves to the exact same shape regardless
     * of how the caller partitions it across operands -- {@link #eyeTensorOperands} proves that
     * invariant at N=1 (a single {@code {rows, columns}} operand, the form the live
     * {@code KernelSpecOpTable.cpp} row already registers for every lane via
     * {@code literalIntInput}), N=2 (an order marker split from rows/columns), N=3 (rows, columns,
     * batches each their own operand -- no explicit order marker, since eye.cpp auto-prepends -99
     * once it sees {@code params[0]} is not -99/-102), and N=4 (every field its own operand,
     * including an explicit order marker). Every arity must resolve to the identical
     * {@code {batches, rows, columns}} shape and the identical {@link #eyeOracle} content. Unlike
     * the literal IArgs form, this form's operands are real wired {@code SDVariable} placeholders
     * (eye.cpp's {@code OP_TRAIT_VALUE_DEPENDENT_SHAPE}), so -- exactly like
     * {@link #tensorLinspaceReplaysLiveEndpoints()}'s tensor-sourced {@code lin_space} form --
     * this is a replaying segment, never a frozen constant, even though this test happens to keep
     * every step's values unchanged.
     */
    @Test
    @DisplayName("eye: the tensor-input identity form accepts 1-4 wired operands at every split")
    void eyeTensorInputFormAcceptsVariableOperandCounts() {
        final int rows = 3;
        final int columns = 4;
        final int batches = 2;
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.INT, DataType.BOOL}) {
            for (int operandCount = 1; operandCount <= 4; operandCount++) {
                final int arity = operandCount;
                final List<InputSpec> inputSpecs = eyeTensorOperands(arity, rows, columns, batches);
                runStrictSingleDispatch(
                        "eye tensor-input form, " + arity + " operand(s) (" + type + ")",
                        "eye",
                        inputSpecs,
                        (sd, variables) -> {
                            SDVariable[] operands = new SDVariable[arity];
                            for (int i = 0; i < arity; i++) {
                                operands[i] = variables.get("eyeOperand" + i);
                            }
                            DynamicCustomOp eyeOp = new Eye();
                            eyeOp.setSameDiff(sd);
                            eyeOp.setInstanceId();
                            eyeOp.addDArgument(type);
                            sd.addArgsFor(operands, eyeOp);
                            return eyeOp.outputVariable();
                        },
                        step -> eyeOracle(batches, rows, columns),
                        type,
                        new long[]{batches, rows, columns},
                        0.0f,
                        0.0f);
            }
        }
    }

    /**
     * Splits eye's literal params list ({@code [order?, rows, columns, batches]}) across
     * {@code operandCount} 1D INT32 operands, in the exact wiring order eye.cpp's
     * {@code DECLARE_SHAPE_FN} concatenates them back together.
     */
    private static List<InputSpec> eyeTensorOperands(
            int operandCount, int rows, int columns, int batches) {
        final int[][] split;
        switch (operandCount) {
            case 1:
                split = new int[][]{{rows, columns, batches}};
                break;
            case 2:
                split = new int[][]{{-99}, {rows, columns, batches}};
                break;
            case 3:
                split = new int[][]{{rows}, {columns}, {batches}};
                break;
            case 4:
                split = new int[][]{{-99}, {rows}, {columns}, {batches}};
                break;
            default:
                throw new IllegalArgumentException("unsupported operand count " + operandCount);
        }
        List<InputSpec> specs = new ArrayList<>();
        for (int i = 0; i < split.length; i++) {
            final float[] asFloat = new float[split[i].length];
            for (int e = 0; e < split[i].length; e++) asFloat[e] = split[i][e];
            specs.add(new InputSpec(
                    "eyeOperand" + i, DataType.INT32, new long[]{asFloat.length},
                    step -> asFloat));
        }
        return specs;
    }

    /**
     * range.cpp evaluates {@code s + i * d} in the output type T. The float16/bfloat16
     * operators compute in float and round each result to T (types/float16.h,
     * types/bfloat16.h), so the product is rounded to the storage type before the sum; an
     * inexact delta exposes a kernel that keeps the product in its f32 accumulator. FLOAT is
     * covered with an exact product in {@link #zeroInputGenerationCreatesSinglePipelinesAndFreezes()}:
     * with an inexact delta, native FLOAT depends on whether the compiler contracts the
     * multiply-add (-mfma CPU builds, nvcc --fmad), so it has no single bit-exact reference.
     */
    @Test
    @DisplayName("range: HALF/BFLOAT16 round the inexact-delta product to the output type before the sum")
    void rangeWithInexactDeltaRoundsInTheOutputType() {
        final double start = 0.25;
        final double limit = 30.03;
        final double delta = 0.1;
        // DECLARE_SHAPE_FN(range): (long) ((limit - start) / delta) = 297, plus one because
        // |start + 297 * delta| < |limit|.
        final int steps = 298;
        for (DataType type : new DataType[]{DataType.BFLOAT16, DataType.HALF}) {
            if (type == DataType.HALF) {
                VulkanTestDevices.assumeFp16(nativeOps, selectedDeviceId);
            }
            runStrictFrozenConstantDispatch(
                    "range static TArgs " + type + " inexact delta",
                    "range",
                    Collections.emptyList(),
                    (sd, variables) -> new Range(sd, start, limit, delta, type).outputVariable(),
                    step -> rangeStorageOracle(type, start, delta, steps),
                    type,
                    new long[]{steps},
                    0.0f,
                    0.0f);
        }
    }

    /**
     * lin_space.cpp fills through NDArray::linspace, which evaluates {@code start + step * e}
     * in double and narrows it with static_cast&lt;T&gt;; float16/bfloat16 narrow the double
     * through the float rounded to odd. 1537 points between inexact endpoints are not
     * representable in any output type, so every element checks the f64 evaluation and its
     * single rounding to T, including 16-bit midpoints a nearest-float step would break wrongly.
     */
    @Test
    @DisplayName("lin_space: long inexact sequences match native double evaluation and storage narrowing exactly")
    void longLinspaceMatchesDoubleEvaluationExactly() {
        VulkanTestDevices.assumeFp64(nativeOps, selectedDeviceId);
        final int steps = 1537;
        final double start = 0.1;
        final double end = 7.3;
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.BFLOAT16, DataType.HALF}) {
            if (type == DataType.HALF) {
                VulkanTestDevices.assumeFp16(nativeOps, selectedDeviceId);
            }
            runStrictFrozenConstantDispatch(
                    "lin_space " + type + " " + steps + " inexact points",
                    "lin_space",
                    Collections.emptyList(),
                    (sd, variables) -> new Linspace(sd, start, end, steps, type, true).outputVariable(),
                    step -> linSpaceStorageOracle(type, start, end, steps),
                    type,
                    new long[]{steps},
                    0.0f,
                    0.0f);
        }
    }

    @Test
    @DisplayName("rank/size/size_at/min_max_datatype: scalar metadata executes once then freezes")
    void scalarMetadataGenerationCreatesSinglePipelinesThenFreezes() {
        final long[] shape = {2, 3, 4};
        final List<InputSpec> inputs = Collections.singletonList(
                new InputSpec(
                        "x",
                        DataType.FLOAT,
                        shape,
                        step -> featureStridedInput(step, 2, 3, 4),
                        true));

        runStrictFrozenConstantDispatch(
                "rank with explicit INT32 output override",
                "rank",
                inputs,
                (sd, variables) -> {
                    Rank op = new Rank(sd, variables.get("x"));
                    op.addDArgument(DataType.INT32);
                    return op.outputVariable();
                },
                step -> new float[]{3.0f},
                DataType.INT32,
                new long[0],
                0.0f,
                0.0f);

        runStrictFrozenConstantDispatch(
                "size_at axis=-2 from feature-strided view",
                "size_at",
                inputs,
                (sd, variables) -> {
                    DynamicCustomOp op = new SizeAt(sd, variables.get("x"), -2);
                    op.addDArgument(DataType.INT32);
                    return op.outputVariable();
                },
                step -> new float[]{3.0f},
                DataType.INT32,
                new long[0],
                0.0f,
                0.0f);

        runStrictFrozenConstantDispatch(
                "size with explicit INT32 output override",
                "size",
                inputs,
                (sd, variables) -> {
                    Size op = new Size(sd, variables.get("x"));
                    op.addDArgument(DataType.INT32);
                    return op.outputVariable();
                },
                step -> new float[]{24.0f},
                DataType.INT32,
                new long[0],
                0.0f,
                0.0f);

        runStrictFrozenConstantDispatch(
                "min_max_datatype FLOAT minimum finite value",
                "min_max_datatype",
                Collections.emptyList(),
                (sd, variables) -> new MinMaxDataType(sd, DataType.FLOAT.toInt(), 0).outputVariable(),
                step -> new float[]{Float.MIN_NORMAL},
                DataType.FLOAT,
                new long[0],
                0.0f,
                0.0f);
    }

    @Test
    @DisplayName("split/unstack: multi-output movement replays one compute pipeline")
    void multiOutputMovementCreatesSinglePipelineAndReplay() {
        final List<InputSpec> splitInputs = Collections.singletonList(
                new InputSpec("x", new long[]{2, 6},
                        step -> generalValues(step, 12, 0.14f, -0.7f)));
        runStrictSingleDispatch(
                "split three equal axis-1 shards; observe shard 1",
                "split",
                splitInputs,
                (sd, variables) -> new Split(sd, variables.get("x"), 3, 1).outputVariables()[1],
                step -> splitShardOracle(
                        generalValues(step, 12, 0.14f, -0.7f),
                        2, 6, 3, 1),
                DataType.FLOAT,
                new long[]{2, 2},
                0.0f,
                0.0f,
                false,
                3L);

        final List<InputSpec> unstackInputs = Collections.singletonList(
                new InputSpec("x", DataType.INT32, new long[]{2, 3, 4},
                        step -> integerValues(step, 24)));
        runStrictSingleDispatch(
                "unstack axis=1; observe slice 2",
                "unstack",
                unstackInputs,
                (sd, variables) -> new Unstack(sd, variables.get("x"), 1).outputVariables()[2],
                step -> unstackSliceOracle(
                        integerValues(step, 24), 2, 3, 4, 2),
                DataType.INT32,
                new long[]{2, 4},
                0.0f,
                0.0f,
                false,
                3L);
    }

    @Test
    @DisplayName("gather/embedding/tile/repeat/reverse/roll/slice/stack: rank-N movement replays pipelines")
    void staticRankNMovementEmittersCreateSinglePipelinesAndReplay() {
        final List<InputSpec> gatherInputs = List.of(
                new InputSpec("x", new long[]{3, 4},
                        step -> generalValues(step, 12, 0.13f, -0.8f)),
                new InputSpec("indices", DataType.INT32, new long[]{4, 1},
                        VulkanKernelEmitterStrictReplayTest::gatherNdIndices));
        runStrictSingleDispatch(
                "gather_nd rank-2 with native zero-fill semantics",
                "gather_nd",
                gatherInputs,
                (sd, variables) -> new GatherNd(sd,
                        variables.get("x"), variables.get("indices"))
                        .outputVariable(),
                step -> gatherNdOracle(
                        generalValues(step, 12, 0.13f, -0.8f),
                        gatherNdIndices(step), 3, 4),
                DataType.FLOAT,
                new long[]{4, 4},
                0.0f,
                0.0f);

        final List<InputSpec> embeddingInputs = List.of(
                new InputSpec("table", new long[]{5, 2, 3},
                        step -> generalValues(step, 30, 0.065f, -0.5f)),
                new InputSpec("indices", DataType.UINT32, new long[]{4},
                        VulkanKernelEmitterStrictReplayTest::embeddingIndices));
        runStrictSingleDispatch(
                "embedding_lookup rank-3 table with UINT32 indices",
                "embedding_lookup",
                embeddingInputs,
                (sd, variables) -> {
                    DynamicCustomOp op = new EmbeddingLookup(sd, variables.get("table"),
                            new SDVariable[]{variables.get("indices")},
                            PartitionMode.MOD);
                    return op.outputVariable();
                },
                step -> embeddingLookupOracle(
                        generalValues(step, 30, 0.065f, -0.5f),
                        embeddingIndices(step), 5, 2, 3),
                DataType.FLOAT,
                new long[]{4, 2, 3},
                0.0f,
                0.0f);

        final List<InputSpec> tileInputs = Collections.singletonList(
                new InputSpec("x", new long[]{2, 3},
                        step -> generalValues(step, 6, 0.21f, -0.6f)));
        runStrictSingleDispatch(
                "tile static repetitions [2,3]",
                "tile",
                tileInputs,
                (sd, variables) -> new Tile(sd, variables.get("x"), new long[]{2, 3}).outputVariable(),
                step -> tileOracle(
                        generalValues(step, 6, 0.21f, -0.6f),
                        2, 3, 2, 3),
                DataType.FLOAT,
                new long[]{4, 9},
                0.0f,
                0.0f);

        final List<InputSpec> repeatInputs = Collections.singletonList(
                new InputSpec("x", new long[]{2, 3},
                        step -> generalValues(step, 6, 0.16f, -0.45f)));
        runStrictSingleDispatch(
                "repeat axis=1 prefix counts [1,2,1]",
                "repeat",
                repeatInputs,
                (sd, variables) -> {
                    DynamicCustomOp op = new Repeat(sd, new SDVariable[]{variables.get("x")}, 1);
                    op.addIArgument(1, 2, 1, 1);
                    return op.outputVariable();
                },
                step -> repeatOracle(
                        generalValues(step, 6, 0.16f, -0.45f),
                        2, 3, new int[]{1, 2, 1}),
                DataType.FLOAT,
                new long[]{2, 4},
                0.0f,
                0.0f);

        final List<InputSpec> reverseInputs = Collections.singletonList(
                new InputSpec("x", new long[]{2, 3, 4},
                        step -> generalValues(step, 24, 0.09f, -0.7f)));
        runStrictSingleDispatch(
                "reverse rank-3 axes [0,-1]",
                "reverse",
                reverseInputs,
                (sd, variables) -> new Reverse(sd, variables.get("x"), 0, -1).outputVariable(),
                step -> reverseRankThreeOracle(
                        generalValues(step, 24, 0.09f, -0.7f), 2, 3, 4),
                DataType.FLOAT,
                new long[]{2, 3, 4},
                0.0f,
                0.0f);

        final List<InputSpec> rollLinearInputs = Collections.singletonList(
                new InputSpec("x", new long[]{2, 3},
                        step -> generalValues(step, 6, 0.14f, -0.35f)));
        runStrictSingleDispatch(
                "roll frozen linear shift -2",
                "roll",
                rollLinearInputs,
                (sd, variables) -> new Roll(sd, variables.get("x"), -2).outputVariable(),
                step -> rollLinearOracle(
                        generalValues(step, 6, 0.14f, -0.35f), -2),
                DataType.FLOAT,
                new long[]{2, 3},
                0.0f,
                0.0f);

        final List<InputSpec> rollAxesInputs = Collections.singletonList(
                new InputSpec("x", new long[]{2, 3, 4},
                        step -> generalValues(step, 24, 0.055f, -0.2f)));
        runStrictSingleDispatch(
                "roll frozen shift 1 over axes [0,-1]",
                "roll",
                rollAxesInputs,
                (sd, variables) -> {
                    DynamicCustomOp op = new Roll(sd, variables.get("x"));
                    op.addIArgument(1, 0, -1);
                    return op.outputVariable();
                },
                step -> rollRankThreeOracle(
                        generalValues(step, 24, 0.055f, -0.2f),
                        2, 3, 4, new float[]{1.0f, 1.0f},
                        new float[]{0.0f, -1.0f}),
                DataType.FLOAT,
                new long[]{2, 3, 4},
                0.0f,
                0.0f);

        final List<InputSpec> rollTensorLinearInputs = List.of(
                new InputSpec("x", new long[]{2, 3},
                        step -> generalValues(step, 6, 0.11f, -0.4f)),
                new InputSpec("shift", DataType.INT32, new long[]{1},
                        VulkanKernelEmitterStrictReplayTest::rollLinearShift));
        runStrictSingleDispatch(
                "roll live tensor linear shift",
                "roll",
                rollTensorLinearInputs,
                (sd, variables) -> new Roll(sd, variables.get("x"),
                        variables.get("shift")).outputVariable(),
                step -> rollLinearOracle(
                        generalValues(step, 6, 0.11f, -0.4f),
                        (int) rollLinearShift(step)[0]),
                DataType.FLOAT,
                new long[]{2, 3},
                0.0f,
                0.0f);

        final List<InputSpec> rollTensorAxesInputs = List.of(
                new InputSpec("x", new long[]{2, 3, 4},
                        step -> generalValues(step, 24, 0.07f, -0.55f)),
                new InputSpec("shifts", DataType.INT32, new long[]{3},
                        VulkanKernelEmitterStrictReplayTest::rollAxisShifts),
                new InputSpec("axes", DataType.INT32, new long[]{3},
                        VulkanKernelEmitterStrictReplayTest::rollAxes));
        runStrictSingleDispatch(
                "roll live tensor shifts and duplicate axes",
                "roll",
                rollTensorAxesInputs,
                (sd, variables) -> new Roll(sd, variables.get("x"),
                        variables.get("shifts"),
                        variables.get("axes")).outputVariable(),
                step -> rollRankThreeOracle(
                        generalValues(step, 24, 0.07f, -0.55f),
                        2, 3, 4, rollAxisShifts(step), rollAxes(step)),
                DataType.FLOAT,
                new long[]{2, 3, 4},
                0.0f,
                0.0f);

        final List<InputSpec> sliceInputs = Collections.singletonList(
                new InputSpec("x", new long[]{4, 5},
                        step -> generalValues(step, 20, 0.12f, -0.9f)));
        runStrictSingleDispatch(
                "slice static begin=[1,1] size=[2,3]",
                "slice",
                sliceInputs,
                (sd, variables) -> new Slice(sd, variables.get("x"),
                        new int[]{1, 1}, new int[]{2, 3}).outputVariable(),
                step -> sliceOracle(
                        generalValues(step, 20, 0.12f, -0.9f),
                        4, 5, 1, 1, 2, 3),
                DataType.FLOAT,
                new long[]{2, 3},
                0.0f,
                0.0f);

        final List<InputSpec> stridedSliceInputs = Collections.singletonList(
                new InputSpec("x", new long[]{2, 5, 4},
                        step -> generalValues(step, 40, 0.075f, -0.65f)));
        runStrictSingleDispatch(
                "strided_slice static positive strides rank-3",
                "strided_slice",
                stridedSliceInputs,
                (sd, variables) -> {
                    DynamicCustomOp op = new StridedSlice();
                    op.setSameDiff(sd);
                    op.setInstanceId();
                    sd.addArgsFor(new SDVariable[]{variables.get("x")}, op);
                    op.addIArgument(
                            0, 0, 0, 0, 0,
                            0, 1, 0,
                            2, 5, 4,
                            1, 2, 2);
                    return op.outputVariable();
                },
                step -> stridedSliceOracle(
                        generalValues(step, 40, 0.075f, -0.65f),
                        2, 5, 4),
                DataType.FLOAT,
                new long[]{2, 2, 2},
                0.0f,
                0.0f);

        final List<InputSpec> stackInputs = List.of(
                new InputSpec("a", new long[]{2, 3},
                        step -> generalValues(step, 6, 0.08f, -0.4f)),
                new InputSpec("b", new long[]{2, 3},
                        step -> generalValues(step + 5, 6, 0.11f, -0.2f)),
                new InputSpec("c", new long[]{2, 3},
                        step -> generalValues(step + 9, 6, 0.06f, 0.1f)));
        runStrictSingleDispatch(
                "stack three rank-2 inputs axis=1",
                "stack",
                stackInputs,
                (sd, variables) -> {
                    DynamicCustomOp op = new Stack(sd, new SDVariable[]{
                            variables.get("a"), variables.get("b"), variables.get("c")}, 1);
                    return op.outputVariable();
                },
                step -> stackAxisOneOracle(
                        new float[][]{
                                generalValues(step, 6, 0.08f, -0.4f),
                                generalValues(step + 5, 6, 0.11f, -0.2f),
                                generalValues(step + 9, 6, 0.06f, 0.1f)},
                        2, 3),
                DataType.FLOAT,
                new long[]{2, 3, 3},
                0.0f,
                0.0f);
    }

    @Test
    @DisplayName("win_part/win_unpart: exact rank-4 window mappings replay one pipeline")
    void windowPartitionAndUnpartitionCreateSinglePipelinesAndReplay() {
        final int batch = 2;
        final int height = 4;
        final int width = 4;
        final int channels = 3;
        final int window = 2;
        final int length = batch * height * width * channels;

        final List<InputSpec> partitionInputs = Collections.singletonList(
                new InputSpec("x", new long[]{batch, height, width, channels},
                        step -> generalValues(step, length, 0.045f, -0.55f)));
        runStrictSingleDispatch(
                "win_part rank-4 window=2",
                "win_part",
                partitionInputs,
                (sd, variables) -> new WinPart(sd, variables.get("x"), window).outputVariable(),
                step -> windowPartitionOracle(
                        generalValues(step, length, 0.045f, -0.55f),
                        batch, height, width, channels, window),
                DataType.FLOAT,
                new long[]{8, window, window, channels},
                0.0f,
                0.0f);

        final List<InputSpec> unpartitionInputs = Collections.singletonList(
                new InputSpec("windows", new long[]{8, window, window, channels},
                        step -> generalValues(step + 3, length, 0.055f, -0.35f)));
        runStrictSingleDispatch(
                "win_unpart rank-4 window=2",
                "win_unpart",
                unpartitionInputs,
                (sd, variables) -> new WinUnpart(sd, variables.get("windows"), window, height, width).outputVariable(),
                step -> windowUnpartitionOracle(
                        generalValues(step + 3, length, 0.055f, -0.35f),
                        batch, height, width, channels, window),
                DataType.FLOAT,
                new long[]{batch, height, width, channels},
                0.0f,
                0.0f);
    }

    @Test
    @DisplayName("win_part/win_unpart: every native float storage type replays a bit-exact raw copy")
    void windowPartitionAndUnpartitionCoverAllNativeFloatStorageTypes() {
        // llm_composed_ops.cpp's DECLARE_TYPES(win_part/win_unpart) admits exactly
        // ALL_FLOATS (HALF, FLOAT32, DOUBLE, BFLOAT16) and neither op computes on the
        // payload. Vulkan lowers both through the general LAYOUT stage
        // (lowerGeneralLayout over KernelSpec's WINDOW LayoutContract and the shared
        // kernelspec::layoutSourceReads): a raw memref load/store with no accumulator
        // round-trip, so every admitted storage width must replay the exact
        // value that width holds -- narrowed once at creation, never narrowed again by
        // passing through a wider accumulator type. absoluteTolerance/relativeTolerance
        // stay at 0.0f because a raw copy has no rounding to tolerate.
        final int batch = 2;
        final int height = 4;
        final int width = 4;
        final int channels = 3;
        final int window = 2;
        final int length = batch * height * width * channels;

        for (DataType type : new DataType[]{
                DataType.FLOAT, DataType.DOUBLE, DataType.BFLOAT16, DataType.HALF}) {
            if (type == DataType.HALF) {
                VulkanTestDevices.assumeFp16(nativeOps, selectedDeviceId);
            }
            VulkanTestDevices.assumeFp64For(nativeOps, selectedDeviceId, type);

            final List<InputSpec> partitionInputs = Collections.singletonList(
                    new InputSpec("x", type, new long[]{batch, height, width, channels},
                            step -> generalValues(step, length, 0.045f, -0.55f)));
            runStrictSingleDispatch(
                    "win_part rank-4 window=2 (" + type + ")",
                    "win_part",
                    partitionInputs,
                    (sd, variables) -> new WinPart(sd, variables.get("x"), window).outputVariable(),
                    step -> windowPartitionOracle(
                            narrowStorageArray(type,
                                    generalValues(step, length, 0.045f, -0.55f)),
                            batch, height, width, channels, window),
                    type,
                    new long[]{8, window, window, channels},
                    0.0f,
                    0.0f);

            final List<InputSpec> unpartitionInputs = Collections.singletonList(
                    new InputSpec("windows", type, new long[]{8, window, window, channels},
                            step -> generalValues(step + 3, length, 0.055f, -0.35f)));
            runStrictSingleDispatch(
                    "win_unpart rank-4 window=2 (" + type + ")",
                    "win_unpart",
                    unpartitionInputs,
                    (sd, variables) -> new WinUnpart(sd, variables.get("windows"), window, height, width).outputVariable(),
                    step -> windowUnpartitionOracle(
                            narrowStorageArray(type,
                                    generalValues(step + 3, length, 0.055f, -0.35f)),
                            batch, height, width, channels, window),
                    type,
                    new long[]{batch, height, width, channels},
                    0.0f,
                    0.0f);
        }
    }

    @Test
    @DisplayName("copying reshape_no_copy preserves requested traversal during strict replay")
    void copyingReshapeNoCopyCreatesSinglePipelineAndReplays() {
        final List<InputSpec> inputs = Collections.singletonList(
                new InputSpec("x", DataType.FLOAT, new long[]{2, 3}, step -> {
                    INDArray storage = Nd4j.zeros(DataType.FLOAT, 2, 7);
                    INDArray view = storage.get(NDArrayIndex.all(),
                            NDArrayIndex.interval(1, 2, 7));
                    view.assign(Nd4j.create(new float[]{
                            step + 1, step + 2, step + 3,
                            step + 4, step + 5, step + 6}, new long[]{2, 3}));
                    assertTrue(view.isView());
                    assertEquals(7L, view.stride(0));
                    assertEquals(2L, view.stride(1));
                    return view;
                }, true));
        for (char order : new char[]{'c', 'f'}) {
            for (boolean shapeTensor : new boolean[]{false, true}) {
                List<InputSpec> caseInputs = new ArrayList<>(inputs);
                if (shapeTensor) {
                    caseInputs.add(new InputSpec("shape", DataType.LONG,
                            new long[]{2}, step -> new float[]{3, 2}));
                }
                runStrictSingleDispatch(
                        "copying reshape_no_copy order=" + order + " tensor=" + shapeTensor,
                        "reshape_no_copy",
                        caseInputs,
                        (sd, variables) -> {
                            DynamicCustomOp op = shapeTensor
                                    ? new ReshapeNoCopy(sd,
                                            variables.get("x"), variables.get("shape"))
                                    : new ReshapeNoCopy(sd, variables.get("x"), new long[]{3, 2}, order);
                            if (shapeTensor) {
                                op.addIArgument(-order);
                            }
                            return op.outputVariable();
                        },
                        step -> order == 'c'
                                ? new float[]{step + 1, step + 2, step + 3,
                                        step + 4, step + 5, step + 6}
                                : new float[]{step + 1, step + 5, step + 4,
                                        step + 3, step + 2, step + 6},
                        DataType.FLOAT,
                        new long[]{3, 2},
                        0.0f,
                        0.0f);
            }
        }
    }

    @Test
    @DisplayName("contract movement and normalize_moments create one real replayable pipeline")
    void contractMovementAndNormalizeMomentsCreateSinglePipelinesAndReplay() {
        final List<InputSpec> squeezeInputs = Collections.singletonList(
                new InputSpec(
                        "x",
                        DataType.INT32,
                        new long[]{2, 1, 3},
                        step -> new float[]{
                                step + 1, step + 2, step + 3,
                                step + 4, step + 5, step + 6}));
        runStrictSingleDispatch(
                "squeeze INT32 explicit singleton axis",
                "squeeze",
                squeezeInputs,
                (sd, variables) -> new Squeeze(sd, variables.get("x"), 1).outputVariable(),
                step -> new float[]{
                        step + 1, step + 2, step + 3,
                        step + 4, step + 5, step + 6},
                DataType.INT32,
                new long[]{2, 3},
                0.0f,
                0.0f,
                false,
                0L);

        final List<InputSpec> expandInputs = Collections.singletonList(
                new InputSpec("x", new long[]{2, 3},
                        step -> generalValues(step, 6, 0.125f, -0.5f)));
        runStrictSingleDispatch(
                "expand_dims negative axis",
                "expand_dims",
                expandInputs,
                (sd, variables) -> new ExpandDims(sd, variables.get("x"), -1).outputVariable(),
                step -> generalValues(step, 6, 0.125f, -0.5f),
                DataType.FLOAT,
                new long[]{2, 3, 1},
                0.0f,
                0.0f,
                false,
                0L);

        final List<InputSpec> reshapeInputs = Collections.singletonList(
                new InputSpec(
                        "x",
                        DataType.FLOAT,
                        new long[]{2, 3, 4},
                        step -> featureStridedInput(step, 2, 3, 4),
                        true));
        runStrictSingleDispatch(
                "reshape C-order from a feature-strided view",
                "reshape",
                reshapeInputs,
                (sd, variables) -> new Reshape(sd, variables.get("x"), new long[]{6, 4}, 'c').outputVariable(),
                step -> generalValues(step, 24, 0.0375f, -0.65f),
                DataType.FLOAT,
                new long[]{6, 4},
                0.0f,
                0.0f);

        final List<InputSpec> structuralReshapeInputs = List.of(
                new InputSpec(
                        "x",
                        DataType.FLOAT,
                        new long[]{2, 3, 4},
                        step -> featureStridedInput(step, 2, 3, 4),
                        true),
                new InputSpec(
                        "shape",
                        DataType.LONG,
                        new long[]{2},
                        step -> new float[]{4, 6}));
        runStrictSingleDispatch(
                "reshape structural shape tensor remains device-side metadata",
                "reshape",
                structuralReshapeInputs,
                (sd, variables) -> new Reshape(sd,
                        variables.get("x"), variables.get("shape"))
                        .outputVariable(),
                step -> generalValues(step, 24, 0.0375f, -0.65f),
                DataType.FLOAT,
                new long[]{4, 6},
                0.0f,
                0.0f);

        final List<InputSpec> flattenInputs = List.of(
                new InputSpec("a", new long[]{2, 2},
                        step -> generalValues(step, 4, 0.10f, -0.4f)),
                new InputSpec("b", new long[]{2, 3},
                        step -> generalValues(step + 4, 6, 0.075f, 0.2f)));
        runStrictSingleDispatch(
                "flatten two inputs in Fortran traversal order",
                "flatten",
                flattenInputs,
                (sd, variables) -> {
                    DynamicCustomOp op = new Flatten(sd, 'f',
                            variables.get("a"), variables.get("b"));
                    return op.outputVariable();
                },
                step -> {
                    float[] a = generalValues(step, 4, 0.10f, -0.4f);
                    float[] b = generalValues(step + 4, 6, 0.075f, 0.2f);
                    return new float[]{
                            a[0], a[2], a[1], a[3],
                            b[0], b[3], b[1], b[4], b[2], b[5]};
                },
                DataType.FLOAT,
                new long[]{10},
                0.0f,
                0.0f);

        final List<InputSpec> broadcastInputs = List.of(
                new InputSpec("x", new long[]{2, 1},
                        step -> generalValues(step, 2, 0.25f, -0.75f)),
                new InputSpec("shape", DataType.LONG, new long[]{2},
                        step -> new float[]{2, 3}));
        runStrictSingleDispatch(
                "broadcast_to ignores structural shape payload in the shader",
                "broadcast_to",
                broadcastInputs,
                (sd, variables) -> new BroadcastTo(sd,
                        variables.get("x"), variables.get("shape"))
                        .outputVariable(),
                step -> {
                    float[] input = generalValues(step, 2, 0.25f, -0.75f);
                    return new float[]{
                            input[0], input[0], input[0],
                            input[1], input[1], input[1]};
                },
                DataType.FLOAT,
                new long[]{2, 3},
                0.0f,
                0.0f);

        final List<InputSpec> splitInputs = List.of(
                new InputSpec("x", new long[]{2, 5},
                        step -> generalValues(step, 10, 0.09f, -0.6f)),
                new InputSpec("sizes", DataType.LONG, new long[]{2},
                        step -> new float[]{2, 3}));
        for (int observedOutput = 0; observedOutput < 2; observedOutput++) {
            final int outputIndex = observedOutput;
            runStrictSingleDispatch(
                    "split_v unequal axis partitions output=" + outputIndex,
                    "split_v",
                    splitInputs,
                    (sd, variables) -> {
                        DynamicCustomOp op = new SplitV(sd,
                                variables.get("x"), variables.get("sizes"), 2, 1);
                        return op.outputVariables()[outputIndex];
                    },
                    step -> {
                        float[] input = generalValues(step, 10, 0.09f, -0.6f);
                        return outputIndex == 0
                                ? new float[]{input[0], input[1], input[5], input[6]}
                                : new float[]{
                                        input[2], input[3], input[4],
                                        input[7], input[8], input[9]};
                    },
                    DataType.FLOAT,
                    outputIndex == 0 ? new long[]{2, 2} : new long[]{2, 3},
                    0.0f,
                    0.0f,
                    false,
                    1L,
                    d -> d >= 1L && d <= 2L);
        }

        final List<InputSpec> createInputs = Collections.singletonList(
                new InputSpec("shape", DataType.LONG, new long[]{2},
                        step -> new float[]{2, 3}));
        runStrictSingleDispatch(
                "create initialized INT32 tensor",
                "create",
                createInputs,
                (sd, variables) -> {
                    // Create(sd, shape, type) already sets bArg initialize=false and iArgs ['c', type];
                    // appending more left initialize false. State order and initialize once.
                    DynamicCustomOp op = new Create(sd, variables.get("shape"), DataType.INT32, "c", true);
                    return op.outputVariable();
                },
                step -> new float[6],
                DataType.INT32,
                new long[]{2, 3},
                0.0f,
                0.0f);
        runStrictSingleDispatch(
                "create initialized FLOAT tensor",
                "create",
                createInputs,
                (sd, variables) -> {
                    // See the INT32 case above: one order and initialize=true, set by the constructor.
                    DynamicCustomOp op = new Create(sd, variables.get("shape"), DataType.FLOAT, "c", true);
                    return op.outputVariable();
                },
                step -> new float[6],
                DataType.FLOAT,
                new long[]{2, 3},
                0.0f,
                0.0f);

        final List<InputSpec> normalizeInputs = List.of(
                new InputSpec("counts", new long[]{1},
                        step -> new float[]{2.0f + step * 0.25f}),
                new InputSpec("summedMeans", new long[]{2, 3},
                        step -> generalValues(step, 6, 0.16f, -0.3f)),
                new InputSpec("summedVariances", new long[]{2, 3},
                        step -> generalValues(step + 7, 6, 0.23f, 2.5f)));
        final double shift = 0.25;
        for (int observedOutput = 0; observedOutput < 2; observedOutput++) {
            final int outputIndex = observedOutput;
            runStrictSingleDispatch(
                    "normalize_moments output=" + outputIndex,
                    "normalize_moments",
                    normalizeInputs,
                    (sd, variables) -> {
                        DynamicCustomOp op = new NormalizeMoments(sd,
                                variables.get("counts"),
                                variables.get("summedMeans"),
                                variables.get("summedVariances"), shift);
                        return op.outputVariables()[outputIndex];
                    },
                    step -> {
                        float count = 2.0f + step * 0.25f;
                        float[] summedMeans =
                                generalValues(step, 6, 0.16f, -0.3f);
                        float[] summedVariances =
                                generalValues(step + 7, 6, 0.23f, 2.5f);
                        float[] output = new float[6];
                        for (int i = 0; i < output.length; i++) {
                            float mean = summedMeans[i] / count;
                            output[i] = outputIndex == 0
                                    ? (float) (mean + shift)
                                    : summedVariances[i] / count - mean * mean;
                        }
                        return output;
                    },
                    DataType.FLOAT,
                    new long[]{2, 3},
                    1.0e-6f,
                    1.0e-6f,
                    false,
                    1L,
                    d -> d >= 1L && d <= 2L);
        }
    }

    @Test
    @DisplayName("batched matrix lists replay one GEMM part per pair in one command buffer; scatter_nd family replays its deterministic sort+fold stages")
    void batchedMatrixListAndScatterNdFamilyReplay() {
        final List<InputSpec> batchedInputs = List.of(
                new InputSpec("alpha", new long[]{2},
                        step -> new float[]{
                                1.0f + step * 0.05f,
                                -0.75f + step * 0.025f}),
                new InputSpec("beta", new long[]{1},
                        step -> new float[]{0.0f}),
                new InputSpec("a0", new long[]{3, 2},
                        step -> generalValues(step, 6, 0.09f, -0.4f)),
                new InputSpec("a1", new long[]{3, 2},
                        step -> generalValues(step + 3, 6, 0.08f, 0.15f)),
                new InputSpec("b0", new long[]{2, 3},
                        step -> generalValues(step + 4, 6, 0.07f, 0.2f)),
                new InputSpec("b1", new long[]{2, 3},
                        step -> generalValues(step + 8, 6, 0.06f, -0.3f)));
        for (int observedOutput = 0; observedOutput < 2; observedOutput++) {
            final int outputIndex = observedOutput;
            runStrictSingleDispatch(
                    "batched_gemm transposed pair output=" + outputIndex,
                    "batched_gemm",
                    batchedInputs,
                    (sd, variables) -> {
                        DynamicCustomOp op = new BatchMmul(sd,
                                variables.get("alpha"), variables.get("beta"),
                                new SDVariable[]{variables.get("a0"), variables.get("a1")},
                                new SDVariable[]{variables.get("b0"), variables.get("b1")},
                                true, true);
                        return op.outputVariables()[outputIndex];
                    },
                    step -> {
                        float alpha = outputIndex == 0
                                ? 1.0f + step * 0.05f
                                : -0.75f + step * 0.025f;
                        float[] a = outputIndex == 0
                                ? generalValues(step, 6, 0.09f, -0.4f)
                                : generalValues(step + 3, 6, 0.08f, 0.15f);
                        float[] b = outputIndex == 0
                                ? generalValues(step + 4, 6, 0.07f, 0.2f)
                                : generalValues(step + 8, 6, 0.06f, -0.3f);
                        float[] output = new float[4];
                        for (int row = 0; row < 2; row++) {
                            for (int column = 0; column < 2; column++) {
                                float sum = 0.0f;
                                for (int k = 0; k < 3; k++) {
                                    sum += a[k * 2 + row] * b[column * 3 + k];
                                }
                                output[row * 2 + column] = alpha * sum;
                            }
                        }
                        return output;
                    },
                    DataType.FLOAT,
                    new long[]{2, 2},
                    1.0e-5f,
                    1.0e-5f,
                    false,
                    // batched_gemm fused into one compute dispatch inside its monolithic
                    // command buffer; alpha changes every step and is read at run time.
                    1L);
        }

        for (int[] transposePair : new int[][]{
                {0, 0}, {1, 0}, {0, 1}}) {
            final boolean transposeA = transposePair[0] != 0;
            final boolean transposeB = transposePair[1] != 0;
            final long[] aShape = transposeA
                    ? new long[]{3, 2}
                    : new long[]{2, 3};
            final long[] bShape = transposeB
                    ? new long[]{4, 3}
                    : new long[]{3, 4};
            final List<InputSpec> singlePairInputs = List.of(
                    new InputSpec("alpha", new long[]{1},
                            step -> new float[]{0.5f + step * 0.02f}),
                    new InputSpec("beta", new long[]{1},
                            step -> new float[]{1.25f - step * 0.01f}),
                    new InputSpec("a", aShape,
                            step -> generalValues(step + 2, 6, 0.08f, -0.3f)),
                    new InputSpec("b", bShape,
                            step -> generalValues(step + 6, 12, 0.055f, 0.2f)));
            runStrictSingleDispatch(
                    "batched_gemm single pair transposeA=" + transposeA
                            + " transposeB=" + transposeB,
                    "batched_gemm",
                    singlePairInputs,
                    (sd, variables) -> {
                        DynamicCustomOp op = new BatchMmul(sd,
                                variables.get("alpha"), variables.get("beta"),
                                new SDVariable[]{variables.get("a")},
                                new SDVariable[]{variables.get("b")},
                                transposeA, transposeB);
                        return op.outputVariables()[0];
                    },
                    step -> batchedMatrixProductOracle(
                            generalValues(step + 2, 6, 0.08f, -0.3f),
                            generalValues(step + 6, 12, 0.055f, 0.2f),
                            2,
                            3,
                            4,
                            transposeA,
                            transposeB,
                            0.5f + step * 0.02f),
                    DataType.FLOAT,
                    new long[]{2, 4},
                    1.0e-5f,
                    1.0e-5f);
        }

        // scatter_nd family = Vulkan GENERAL_STAGES (CUDA scatter.cu scatterND):
        // rows within one workgroup chunk run ONE fused dispatch (key build,
        // workgroup-memory bitonic sort, fold onto the seed); larger row counts
        // run seed + KEY + LOCAL chunk sort + per-level SORT/LOCAL merge + FOLD.
        // Per target the rows fold in ascending row order in AccT and the output
        // rounds once, so every oracle below is the exact float fold and the
        // tolerance is zero.
        final List<InputSpec> scatterInputs = List.of(
                new InputSpec("indices", DataType.INT32, new long[]{3, 1},
                        step -> new float[]{1, 1, 3}),
                new InputSpec("updates", new long[]{3},
                        step -> generalValues(step, 3, 0.2f, -0.4f)),
                new InputSpec("shape", DataType.LONG, new long[]{1},
                        step -> new float[]{5}));
        runStrictSingleDispatch(
                "scatter_nd duplicate indices fold in row order",
                "scatter_nd",
                scatterInputs,
                (sd, variables) -> new ScatterNd(sd,
                        variables.get("indices"),
                        variables.get("updates"),
                        variables.get("shape")).outputVariable(),
                step -> scatterFoldOracle(
                        new float[5], new int[]{1, 1, 3},
                        generalValues(step, 3, 0.2f, -0.4f), 1, false),
                DataType.FLOAT,
                new long[]{5},
                0.0f,
                0.0f,
                false,
                scatterDispatches(3));

        final List<InputSpec> sliceScatterInputs = List.of(
                new InputSpec(
                        "indices",
                        DataType.UINT32,
                        new long[]{2, 2, 1},
                        step -> new float[]{0, 2, 1, 2}),
                new InputSpec(
                        "updates",
                        new long[]{2, 2, 4},
                        step -> generalValues(step + 11, 16, 0.075f, -0.5f)),
                new InputSpec(
                        "shape",
                        DataType.LONG,
                        new long[]{2},
                        step -> new float[]{3, 4}));
        runStrictSingleDispatch(
                "scatter_nd UINT32 rank-two prefix slice accumulation lock=true",
                "scatter_nd",
                sliceScatterInputs,
                (sd, variables) -> {
                    DynamicCustomOp op = new ScatterNd(sd,
                            variables.get("indices"),
                            variables.get("updates"),
                            variables.get("shape"));
                    op.addBArgument(true, false);
                    return op.outputVariable();
                },
                step -> scatterFoldOracle(
                        new float[12], new int[]{0, 2, 1, 2},
                        generalValues(step + 11, 16, 0.075f, -0.5f), 4, false),
                DataType.FLOAT,
                new long[]{3, 4},
                0.0f,
                0.0f,
                false,
                scatterDispatches(4));

        // Scalar slices with many more index rows than targets: the sort groups
        // each target's rows, and one invocation per target folds its group in
        // row order (no invocation scans rows it does not own). Rows 13 and 29
        // point outside [0, 6) and are skipped.
        final int manyRows = 40;
        final int scalarTargets = 6;
        final int[] manyRowTargets = new int[manyRows];
        final float[] manyRowIndices = new float[manyRows];
        for (int row = 0; row < manyRows; row++) {
            manyRowTargets[row] = row == 13 ? scalarTargets : row == 29 ? -1
                    : (row * 7) % scalarTargets;
            manyRowIndices[row] = manyRowTargets[row];
        }
        final List<InputSpec> manyRowScatterInputs = List.of(
                new InputSpec("indices", DataType.INT32, new long[]{manyRows, 1},
                        step -> manyRowIndices.clone()),
                new InputSpec("updates", new long[]{manyRows},
                        step -> generalValues(step + 5, manyRows, 0.03f, -0.6f)),
                new InputSpec("shape", DataType.LONG, new long[]{1},
                        step -> new float[]{scalarTargets}));
        runStrictSingleDispatch(
                "scatter_nd scalar slices with many rows fold per target group",
                "scatter_nd",
                manyRowScatterInputs,
                (sd, variables) -> new ScatterNd(sd,
                        variables.get("indices"),
                        variables.get("updates"),
                        variables.get("shape")).outputVariable(),
                step -> scatterFoldOracle(
                        new float[scalarTargets], manyRowTargets,
                        generalValues(step + 5, manyRows, 0.03f, -0.6f), 1, false),
                DataType.FLOAT,
                new long[]{scalarTargets},
                0.0f,
                0.0f,
                false,
                scatterDispatches(manyRows));

        // 4096 rows onto 8 scalar targets (512 rows per target): beyond the
        // chunk of every common device, so the multi-stage plan runs (its exact
        // dispatch count follows the device chunk) and the fold is still
        // bit-exact on every replay.
        final int largeRows = 4096;
        final int largeTargets = 8;
        final int[] largeRowTargets = new int[largeRows];
        final float[] largeRowIndices = new float[largeRows];
        for (int row = 0; row < largeRows; row++) {
            largeRowTargets[row] = Math.floorMod(row * 5 + row / 3, largeTargets);
            largeRowIndices[row] = largeRowTargets[row];
        }
        final List<InputSpec> largeScatterInputs = List.of(
                new InputSpec("indices", DataType.INT32, new long[]{largeRows, 1},
                        step -> largeRowIndices.clone()),
                new InputSpec("updates", new long[]{largeRows},
                        step -> generalValues(step + 9, largeRows, 0.013f, -0.1f)),
                new InputSpec("shape", DataType.LONG, new long[]{1},
                        step -> new float[]{largeTargets}));
        runStrictSingleDispatch(
                "scatter_nd 4096 rows onto 8 targets fold bit-exactly",
                "scatter_nd",
                largeScatterInputs,
                (sd, variables) -> new ScatterNd(sd,
                        variables.get("indices"),
                        variables.get("updates"),
                        variables.get("shape")).outputVariable(),
                step -> scatterFoldOracle(
                        new float[largeTargets], largeRowTargets,
                        generalValues(step + 9, largeRows, 0.013f, -0.1f), 1, false),
                DataType.FLOAT,
                new long[]{largeTargets},
                0.0f,
                0.0f,
                false,
                1L,
                scatterAdmissibleDispatches(largeRows, true));

        // scatter_nd_add / scatter_nd_sub seed the output from the input operand;
        // each target's rows, duplicates included, fold in row order and the
        // output is input + acc (sub: input + (-u0 - u1 ...)), rounded once.
        final int[] baseRows = {1, 3, 1, 0, 3};
        final float[] baseRowIndices = new float[baseRows.length];
        for (int row = 0; row < baseRows.length; row++) {
            baseRowIndices[row] = baseRows[row];
        }
        for (String accumulateOp : new String[]{"scatter_nd_add", "scatter_nd_sub"}) {
            final boolean subtract = accumulateOp.equals("scatter_nd_sub");
            final List<InputSpec> baseScatterInputs = List.of(
                    new InputSpec("input", new long[]{4, 3},
                            step -> generalValues(step + 21, 12, 0.11f, 0.25f)),
                    new InputSpec("indices", DataType.INT32,
                            new long[]{baseRows.length, 1},
                            step -> baseRowIndices.clone()),
                    new InputSpec("updates", new long[]{baseRows.length, 3},
                            step -> generalValues(
                                    step + 31, baseRows.length * 3, 0.07f, -0.45f)));
            runStrictSingleDispatch(
                    accumulateOp + " duplicate rows accumulate onto the input",
                    accumulateOp,
                    baseScatterInputs,
                    (sd, variables) -> ("scatter_nd_add".equals(accumulateOp)
                            ? new ScatterNdAdd(sd, variables.get("input"), variables.get("indices"), variables.get("updates"))
                            : new ScatterNdSub(sd, variables.get("input"), variables.get("indices"), variables.get("updates")))
                            .outputVariable(),
                    step -> scatterFoldOracle(
                            generalValues(step + 21, 12, 0.11f, 0.25f), baseRows,
                            generalValues(step + 31, baseRows.length * 3, 0.07f, -0.45f),
                            3, subtract),
                    DataType.FLOAT,
                    new long[]{4, 3},
                    0.0f,
                    0.0f,
                    false,
                    scatterDispatches(baseRows.length));
        }
    }

    @Test
    @DisplayName("scatter family: rows within one chunk replay ONE fused dispatch bit-exactly; scatter_update replays copy + TAD rows")
    void scatterFamilyFusedDispatchReplay() {
        // 256 rows = the smallest chunk a conformant device admits, so the
        // whole op is one dispatch on every device; rows 17 and 200 point
        // outside [0, 16) and are skipped.
        final int fusedRows = 256;
        final int fusedTargets = 16;
        final int[] fusedRowTargets = new int[fusedRows];
        final float[] fusedRowIndices = new float[fusedRows];
        for (int row = 0; row < fusedRows; row++) {
            fusedRowTargets[row] = row == 17 ? fusedTargets : row == 200 ? -3
                    : Math.floorMod(row * 11 + row / 5, fusedTargets);
            fusedRowIndices[row] = fusedRowTargets[row];
        }
        runStrictSingleDispatch(
                "scatter_nd 256 rows fold in one fused dispatch",
                "scatter_nd",
                List.of(
                        new InputSpec("indices", DataType.INT32, new long[]{fusedRows, 1},
                                step -> fusedRowIndices.clone()),
                        new InputSpec("updates", new long[]{fusedRows},
                                step -> generalValues(step + 13, fusedRows, 0.017f, -0.13f)),
                        new InputSpec("shape", DataType.LONG, new long[]{1},
                                step -> new float[]{fusedTargets})),
                (sd, variables) -> new ScatterNd(sd,
                        variables.get("indices"),
                        variables.get("updates"),
                        variables.get("shape")).outputVariable(),
                step -> scatterFoldOracle(
                        new float[fusedTargets], fusedRowTargets,
                        generalValues(step + 13, fusedRows, 0.017f, -0.13f), 1, false),
                DataType.FLOAT,
                new long[]{fusedTargets},
                0.0f,
                0.0f,
                false,
                scatterDispatches(fusedRows));

        // Non-ND scatter ops: index i names z's dim-0 row; duplicates apply in
        // row order (z = z op u, one rounding per step; scatter_add/sub fold
        // the repeated target 1 in AccT and round once); row 4 (target 6) is
        // outside [0, 4) and skipped. Input seed + key sort + fold: one dispatch.
        final int[] applyRows = {1, 3, 1, 0, 6, 1};
        final float[] applyIndices = new float[applyRows.length];
        for (int row = 0; row < applyRows.length; row++) {
            applyIndices[row] = applyRows[row];
        }
        for (String scatterOp : new String[]{"scatter_add", "scatter_sub", "scatter_mul",
                "scatter_div", "scatter_max", "scatter_min", "scatter_upd"}) {
            // Vulkan's OpFDiv is specified to 2.5 ULP; every other step is exact.
            final float relative = scatterOp.equals("scatter_div") ? 2.0e-6f : 0.0f;
            runStrictSingleDispatch(
                    scatterOp + " duplicate rows apply in row order onto the input",
                    scatterOp,
                    List.of(
                            new InputSpec("input", new long[]{4, 3},
                                    step -> generalValues(step + 41, 12, 0.13f, 0.35f)),
                            new InputSpec("indices", DataType.INT32, new long[]{applyRows.length},
                                    step -> applyIndices.clone()),
                            new InputSpec("updates", new long[]{applyRows.length, 3},
                                    step -> generalValues(step + 43, applyRows.length * 3, 0.09f, 0.5f))),
                    (sd, variables) -> createCanonicalScatterOp(scatterOp, sd,
                            variables.get("input"), variables.get("indices"), variables.get("updates")),
                    step -> scatterApplyOracle(scatterOp,
                            generalValues(step + 41, 12, 0.13f, 0.35f), applyRows,
                            generalValues(step + 43, applyRows.length * 3, 0.09f, 0.5f), 3),
                    DataType.FLOAT,
                    new long[]{4, 3},
                    0.0f,
                    relative,
                    false,
                    scatterDispatches(applyRows.length));
        }

        // scatter_max / scatter_min with NaN in the seed and in an update row:
        // MaxPairwise/MinPairwise z > u ? z : u (z < u ? z : u), so a NaN on
        // either side yields the update.
        final float nan = Float.NaN;
        final int[] nanRows = {1, 1, 0, 1};
        final float[] nanIndices = {1, 1, 0, 1};
        for (String scatterOp : new String[]{"scatter_max", "scatter_min"}) {
            runStrictSingleDispatch(
                    scatterOp + " NaN follows the pairwise select in row order",
                    scatterOp,
                    List.of(
                            new InputSpec("input", new long[]{2, 3},
                                    step -> new float[]{0.5f + step, nan, -2.0f, 3.0f, 1.0f - step, nan}),
                            new InputSpec("indices", DataType.INT32, new long[]{nanRows.length},
                                    step -> nanIndices.clone()),
                            new InputSpec("updates", new long[]{nanRows.length, 3},
                                    step -> scatterNanUpdates(step))),
                    (sd, variables) -> createCanonicalScatterOp(scatterOp, sd,
                            variables.get("input"), variables.get("indices"), variables.get("updates")),
                    step -> scatterApplyOracle(scatterOp,
                            new float[]{0.5f + step, nan, -2.0f, 3.0f, 1.0f - step, nan},
                            nanRows, scatterNanUpdates(step), 3),
                    DataType.FLOAT,
                    new long[]{2, 3},
                    0.0f,
                    0.0f,
                    false,
                    scatterDispatches(nanRows.length));
        }

        // scatter_update (deprecated IArg form): TAD dimension 1, so index i
        // names a row; duplicates apply in index order. The SCATTER_UPDATE
        // program is one stage over the output (IndexedWriteStageHooks.cpp
        // familyStages): each position takes the operand's value and folds every
        // entry that names it, so seed and fold are one dispatch.
        final int[] updateIndices = {1, 3, 1, 0, 1};
        final String[] updateOps = {"add", "sub", "mul", "div", "rsub", "rdiv", "assign"};
        for (int opCode = 0; opCode < updateOps.length; opCode++) {
            final int code = opCode;
            final String kind = updateOps[opCode];
            final float relative = kind.endsWith("div") ? 2.0e-6f : 0.0f;
            runStrictSingleDispatch(
                    "scatter_update op code " + code + " (" + kind + ") applies duplicate indices in order",
                    "scatter_update",
                    List.of(
                            new InputSpec("operand", new long[]{4, 3},
                                    step -> generalValues(step + 51, 12, 0.11f, 0.75f)),
                            new InputSpec("updates", new long[]{updateIndices.length, 3},
                                    step -> generalValues(step + 53, updateIndices.length * 3, 0.07f, 0.5f))),
                    (sd, variables) -> {
                        long[] indices = new long[updateIndices.length];
                        for (int i = 0; i < updateIndices.length; i++) {
                            indices[i] = updateIndices[i];
                        }
                        DynamicCustomOp op = new LegacyScatterUpdate(sd,
                                variables.get("operand"),
                                variables.get("updates"),
                                code,
                                new int[]{1},
                                indices);
                        return op.outputVariable();
                    },
                    step -> scatterApplyOracle(kind,
                            generalValues(step + 51, 12, 0.11f, 0.75f), updateIndices,
                            generalValues(step + 53, updateIndices.length * 3, 0.07f, 0.5f), 3),
                    DataType.FLOAT,
                    new long[]{4, 3},
                    0.0f,
                    relative,
                    false,
                    1L);
        }
    }

    @Test
    @DisplayName("scatter checkIndices: the device error count raises the op's error at capture and on replay; the capture survives")
    void scatterCheckIndicesRaisesOnCaptureAndReplay() {
        activateSelectedDevice();
        final String expectedError = "SCATTER_ND_ADD OP: please check elements of indices-array, "
                + "total number of wrong elements is 2!";
        // Cells (0,1), (3,2), (0,1) of a [4, 3] output; the bad rows put both
        // coordinates of row 1 out of range: two wrong index elements.
        final float[] goodIndices = {0, 1, 3, 2, 0, 1};
        final int[] goodTargets = {1, 11, 1};
        final float[] badIndices = {0, 1, 5, 9, 2, 2};
        DspDiagnostics.clear();
        // FALLBACK so assertNoFallbacks below observes rather than vacuously passes — the
        // native ring only records a category's events while that category is enabled.
        DspDiagnostics.Scope fallbackEvents = DspDiagnostics.scope(DspDiagnostics.FALLBACK);
        SameDiff sameDiff = SameDiff.create();
        try {
            SDVariable input = sameDiff.placeHolder("input", DataType.FLOAT, 4, 3);
            SDVariable indices = sameDiff.placeHolder("indices", DataType.INT32, 3, 2);
            SDVariable updates = sameDiff.placeHolder("updates", DataType.FLOAT, 3);
            DynamicCustomOp op = new ScatterNdAdd(sameDiff, input, indices, updates);
            op.addBArgument(false, true);
            sameDiff.updateVariableNameAndReference(op.outputVariable(), OUTPUT);
            sameDiff.getSessions().clear();
            sameDiff.setDspAutoCompileEnabled(true);
            sameDiff.setDspNativeAutoCompileEnabled(true);
            sameDiff.setDspFallbackToAutoIfTritonUnavailable(false);
            sameDiff.compileDynamicShapePlan(OUTPUT).assignDevices(Collections.singletonMap(
                    Nd4j.getAffinityManager().getDeviceForCurrentThread(), 1L));

            int badSteps = 0;
            for (int step = 0; step < REPLAY_STEPS; step++) {
                // Step 1 is the capture execution, later bad steps replay.
                final boolean bad = step % 3 == 1;
                final float[] seed = generalValues(step + 3, 12, 0.21f, -0.6f);
                final float[] upd = generalValues(step + 5, 3, 0.4f, -0.3f);
                final Map<String, INDArray> feed = new LinkedHashMap<>();
                feed.put("input", Nd4j.create(seed, new long[]{4, 3}, DataType.FLOAT));
                feed.put("indices", Nd4j.create(bad ? badIndices : goodIndices,
                        new long[]{3, 2}, DataType.INT32));
                feed.put("updates", Nd4j.create(upd, new long[]{3}, DataType.FLOAT));
                final int at = step;
                if (bad) {
                    Throwable thrown = assertThrows(Throwable.class,
                            () -> sameDiff.output(feed, OUTPUT),
                            "step " + at + ": out-of-range indices with checkIndices=true must fail");
                    final String text = throwableText(thrown);
                    assertTrue(text.contains(expectedError),
                            () -> "step " + at + ": the op's own checkIndices error was not raised:\n" + text);
                    nativeOps.clearLastError();
                    badSteps++;
                    continue;
                }
                INDArray result = sameDiff.output(feed, OUTPUT).get(OUTPUT);
                assertNotNull(result, "step " + at + ": no output");
                assertClose(scatterFoldOracle(seed, goodTargets, upd, 1, false),
                        result.dup('c').toFloatVector(), 0.0f, 0.0f,
                        "scatter_nd_add checkIndices=true valid step " + at);
            }
            assertTrue(badSteps > 1, "the bad steps must cover capture and replay");
            assertTrue(DspPlanAssertions.getTotalGraphReplays(sameDiff) > 0,
                    "a checkIndices error must not stop the segment from replaying");
            DspPlanAssertions.assertAllSegmentsCompiledWith(
                    sameDiff, "Vulkan", "scatter_nd_add checkIndices");
            DspPlanAssertions.assertNoSlotBySlotFallback(sameDiff, "scatter_nd_add checkIndices");
            DspPlanAssertions.assertNoFallbacks(sameDiff, "scatter_nd_add checkIndices");
        } finally {
            fallbackEvents.close();
            sameDiff.close();
        }
    }

    /**
     * matrix_band_part.cpp reads its bound tensors through their dtype and raises when a non-negative bound is above
     * its matrix extent (TF's rule), checking the lower bound first. The Vulkan stage checks the live bounds on the device
     * on every execution, so the error is raised at capture and on replay, and the capture keeps replaying valid
     * bounds afterwards.
     */
    @Test
    @DisplayName("matrix_band_part: out-of-range bound tensors raise the op's error at capture and on replay; the capture survives")
    void matrixBandBoundsRaiseOnCaptureAndReplay() {
        activateSelectedDevice();
        final long[] shape = {2, 3, 4};
        // {lower, upper, expected message}: rows = 3, columns = 4.
        final Object[][] badBounds = {
                {4, 0, "matrix_band_part: lower diagonal count 4 should be negative (keep all) or at most 3."},
                {1, 5, "matrix_band_part: upper diagonal count 5 should be negative (keep all) or at most 4."},
                {7, 9, "matrix_band_part: lower diagonal count 7 should be negative (keep all) or at most 3."}};
        DspDiagnostics.clear();
        // FALLBACK so assertNoFallbacks below observes rather than vacuously passes.
        DspDiagnostics.Scope fallbackEvents = DspDiagnostics.scope(DspDiagnostics.FALLBACK);
        SameDiff sameDiff = SameDiff.create();
        try {
            SDVariable x = sameDiff.placeHolder("x", DataType.FLOAT, shape);
            SDVariable lower = sameDiff.placeHolder("lower", DataType.INT32, new long[0]);
            SDVariable upper = sameDiff.placeHolder("upper", DataType.INT32, new long[0]);
            SDVariable band = new MatrixBandPart(sameDiff, x, lower, upper).outputVariable();
            sameDiff.updateVariableNameAndReference(band, OUTPUT);
            sameDiff.getSessions().clear();
            sameDiff.setDspAutoCompileEnabled(true);
            sameDiff.setDspNativeAutoCompileEnabled(true);
            sameDiff.setDspFallbackToAutoIfTritonUnavailable(false);
            sameDiff.compileDynamicShapePlan(OUTPUT).assignDevices(Collections.singletonMap(
                    Nd4j.getAffinityManager().getDeviceForCurrentThread(), 1L));

            int badSteps = 0;
            for (int step = 0; step < REPLAY_STEPS; step++) {
                // Step 1 is the capture execution, later bad steps replay.
                final boolean bad = step % 3 == 1;
                final Object[] bounds = badBounds[badSteps % badBounds.length];
                final int lowerBound = bad ? (Integer) bounds[0] : step % 3 - 1;
                final int upperBound = bad ? (Integer) bounds[1] : step % 4 - 1;
                final float[] values = generalValues(step, 24, 0.125f, -1f);
                final Map<String, INDArray> feed = new LinkedHashMap<>();
                feed.put("x", Nd4j.create(values, shape, DataType.FLOAT));
                feed.put("lower", Nd4j.scalar(DataType.INT32, lowerBound));
                feed.put("upper", Nd4j.scalar(DataType.INT32, upperBound));
                final int at = step;
                if (bad) {
                    final String expectedError = (String) bounds[2];
                    Throwable thrown = assertThrows(Throwable.class,
                            () -> sameDiff.output(feed, OUTPUT),
                            "step " + at + ": an out-of-range band bound must fail");
                    final String text = throwableText(thrown);
                    assertTrue(text.contains(expectedError),
                            () -> "step " + at + ": the op's own bound error was not raised:\n" + text);
                    if (lowerBound > 3) {
                        assertFalse(text.contains("upper diagonal count"),
                                () -> "step " + at + ": the lower bound is checked first:\n" + text);
                    }
                    nativeOps.clearLastError();
                    badSteps++;
                    continue;
                }
                final float[] expected = values.clone();
                for (int k = 0; k < expected.length; ++k) {
                    int row = (k / 4) % 3, col = k % 4;
                    if ((lowerBound >= 0 && row - col > lowerBound) || (upperBound >= 0 && col - row > upperBound)) {
                        expected[k] = 0;
                    }
                }
                INDArray result = sameDiff.output(feed, OUTPUT).get(OUTPUT);
                assertNotNull(result, "step " + at + ": no output");
                assertClose(expected, result.dup('c').toFloatVector(), 0.0f, 0.0f,
                        "matrix_band_part valid bounds " + lowerBound + ", " + upperBound + " at step " + at);
            }
            assertTrue(badSteps > badBounds.length, "the bad steps must cover capture and every bound error on replay");
            assertTrue(DspPlanAssertions.getTotalGraphReplays(sameDiff) > 0,
                    "a bound error must not stop the segment from replaying");
            DspPlanAssertions.assertAllSegmentsCompiledWith(
                    sameDiff, "Vulkan", "matrix_band_part bounds");
            DspPlanAssertions.assertNoSlotBySlotFallback(sameDiff, "matrix_band_part bounds");
            DspPlanAssertions.assertNoFallbacks(sameDiff, "matrix_band_part bounds");
        } finally {
            fallbackEvents.close();
            sameDiff.close();
        }
    }

    /** Message and class of {@code thrown} and every cause. */
    private static String throwableText(Throwable thrown) {
        StringBuilder text = new StringBuilder();
        Throwable current = thrown;
        for (int depth = 0; current != null && depth < 16; depth++) {
            text.append(current.getClass().getName()).append(": ")
                    .append(current.getMessage()).append('\n');
            if (current.getCause() == current) {
                break;
            }
            current = current.getCause();
        }
        return text.toString();
    }

    /** Updates of the NaN max/min case: a NaN in rows 0 and 1 and in row 2's middle element. */
    private static float[] scatterNanUpdates(int step) {
        return new float[]{
                1.0f + step, 2.0f, Float.NaN,
                Float.NaN, -1.0f, 4.0f - step,
                -3.0f, Float.NaN, 0.25f,
                2.5f, -0.5f + step, 7.0f};
    }

    /**
     * Non-ND scatter chain (helpers scatter, scatterUpdate): rows naming a target
     * inside [0, targets) apply in ascending row order, z = z op u in float, one
     * rounding per step; other rows are skipped. scatter_add / scatter_sub
     * instead apply a target named once directly and fold a target named by
     * two or more rows from +0 in AccT (float for FLOAT) in row order, then
     * round once onto the seed (ADR 0128).
     */
    private static float[] scatterApplyOracle(
            String op, float[] seed, int[] rowTargets, float[] updates, int slice) {
        final float[] z = seed.clone();
        final int targets = seed.length / slice;
        if (op.equals("scatter_add") || op.equals("scatter_sub")) {
            final boolean subtract = op.equals("scatter_sub");
            for (int target = 0; target < targets; target++) {
                int named = 0;
                int lone = -1;
                for (int row = 0; row < rowTargets.length; row++) {
                    if (rowTargets[row] == target) {
                        named++;
                        lone = row;
                    }
                }
                for (int s = 0; s < slice && named > 0; s++) {
                    final int at = target * slice + s;
                    if (named == 1) {
                        final float u = updates[lone * slice + s];
                        z[at] = subtract ? z[at] - u : z[at] + u;
                        continue;
                    }
                    float acc = 0.0f;
                    for (int row = 0; row < rowTargets.length; row++) {
                        if (rowTargets[row] == target) {
                            final float u = updates[row * slice + s];
                            acc = subtract ? acc - u : acc + u;
                        }
                    }
                    z[at] = z[at] + acc;
                }
            }
            return z;
        }
        for (int row = 0; row < rowTargets.length; row++) {
            final int target = rowTargets[row];
            if (target < 0 || target >= targets) {
                continue;
            }
            for (int s = 0; s < slice; s++) {
                final int at = target * slice + s;
                final float a = z[at];
                final float u = updates[row * slice + s];
                switch (op) {
                    case "scatter_add": case "add": z[at] = a + u; break;
                    case "scatter_sub": case "sub": z[at] = a - u; break;
                    case "scatter_mul": case "mul": z[at] = a * u; break;
                    case "scatter_div": case "div": z[at] = a / u; break;
                    case "rsub": z[at] = u - a; break;
                    case "rdiv": z[at] = u / a; break;
                    case "scatter_max": z[at] = a > u ? a : u; break;
                    case "scatter_min": z[at] = a < u ? a : u; break;
                    case "scatter_upd": case "assign": z[at] = u; break;
                    default: throw new IllegalArgumentException(op);
                }
            }
        }
        return z;
    }

    /**
     * Smallest log2 of the scatter chunk C = 2W any conformant device yields:
     * W = the largest power of two within maxComputeWorkGroupInvocations,
     * maxComputeWorkGroupSize[0] and maxComputeSharedMemorySize / 20, and the
     * Vulkan minimums of those limits (128, 128, 16384 B) give W >= 128.
     */
    private static final int SCATTER_MIN_LOG2_CHUNK = 8;

    /**
     * Captured dispatches of one Vulkan scatter-family op whose rows fit the
     * smallest conformant chunk (rows <= 256): ONE fused dispatch builds the
     * (target, row) keys, sorts them in workgroup memory and folds each group
     * onto the zero/input/in-place seed.
     */
    private static long scatterDispatches(int rows) {
        assertTrue(rows <= (1 << SCATTER_MIN_LOG2_CHUNK),
                "scatterDispatches(" + rows + ") depends on the device chunk; use scatterLargeDispatches");
        return 1L;
    }

    /**
     * Captured dispatches of the multi-stage scatter plan for a chunk of 2^log2Chunk
     * entries: [seed] + KEY + LOCAL chunk sort + per bitonic level K above the chunk
     * one SORT dispatch per half-cleaner of distance >= C plus one LOCAL merge
     * (K - log2C + 1 dispatches) + FOLD. Rows within one chunk run the single
     * fused dispatch instead.
     */
    private static long scatterLargeDispatches(int rows, int log2Chunk, boolean seedStage) {
        int log2Length = 0;
        while ((1L << log2Length) < rows) {
            log2Length++;
        }
        if (log2Length <= log2Chunk) {
            return 1L;
        }
        final long levels = log2Length - log2Chunk;
        return (seedStage ? 1L : 0L) + 1L + 1L + levels * (levels + 3) / 2 + 1L;
    }

    /**
     * Every dispatch count a conformant device can produce for {@code rows}: the
     * chunk follows device limits the test cannot read, so the count must equal
     * the plan for one chunk size between the Vulkan minimum and 2^31.
     */
    private static LongPredicate scatterAdmissibleDispatches(int rows, boolean seedStage) {
        return captured -> {
            for (int log2Chunk = SCATTER_MIN_LOG2_CHUNK; log2Chunk <= 31; log2Chunk++) {
                if (captured == scatterLargeDispatches(rows, log2Chunk, seedStage)) {
                    return true;
                }
            }
            return false;
        };
    }

    /**
     * Cross-backend scatter_nd fold (helpers scatterND, FLOAT so AccT = float):
     * per touched target acc = +0, acc = acc +/- update over the target's rows
     * in ascending row order, then z = seed + acc (one rounding). Rows whose
     * target is outside [0, targets) are skipped; untouched targets keep the
     * seed bit-for-bit.
     */
    private static float[] scatterFoldOracle(
            float[] seed, int[] rowTargets, float[] updates, int slice, boolean subtract) {
        int targets = seed.length / slice;
        float[] acc = new float[seed.length];
        boolean[] touched = new boolean[seed.length];
        for (int row = 0; row < rowTargets.length; row++) {
            int target = rowTargets[row];
            if (target < 0 || target >= targets) {
                continue;
            }
            for (int s = 0; s < slice; s++) {
                int at = target * slice + s;
                float update = updates[row * slice + s];
                acc[at] = subtract ? acc[at] - update : acc[at] + update;
                touched[at] = true;
            }
        }
        float[] output = seed.clone();
        for (int i = 0; i < output.length; i++) {
            if (touched[i]) {
                output[i] = seed[i] + acc[i];
            }
        }
        return output;
    }

    @Test
    void reductionBpLiveAxesReplayEqualExtentsWithoutShapeInference() {
        for (String name : new String[]{"reduce_sum_bp", "reduce_mean_bp"}) {
            runStrictSingleDispatch(name + " live equal-sized axes", name,
                    List.of(new InputSpec("x", new long[]{2, 2}, step -> new float[]{4, 3, 2, 1}),
                            new InputSpec("g", new long[]{2}, step -> new float[]{10 + step, 20 + step}),
                            new InputSpec("axis", DataType.INT, new long[]{1},
                                    step -> new float[]{(step / 4) % 2 == 0 ? -2 : -1})),
                    (sd, vars) -> ("reduce_sum_bp".equals(name)
                            ? new SumBp(sd, vars.get("x"), vars.get("g"), false, vars.get("axis"))
                            : new MeanBp(sd, vars.get("x"), vars.get("g"), false, vars.get("axis")))
                            .outputVariable(),
                    step -> {
                        float a = 10 + step, b = 20 + step;
                        if (name.equals("reduce_mean_bp")) { a /= 2; b /= 2; }
                        return (step / 4) % 2 == 0 ? new float[]{a, b, a, b} : new float[]{a, a, b, b};
                    }, DataType.FLOAT, new long[]{2, 2}, 0, 0, false, 1L, d -> d >= 1L && d <= 2L);
        }
    }

    @Test
    void customRandomReplaysOneDeviceKernelWithTheLiveGenerator() {
        var rng = Nd4j.getRandom();
        long oldRoot = rng.rootState(), oldNode = rng.nodeState();
        try {
            for (String name : new String[]{"random_normal", "random_exponential", "random_bernoulli", "randomuniform"}) {
                rng.setStates(0x5DEECE66DL, 0x2545F4914F6CDD1DL);
                float[][] expected = new float[REPLAY_STEPS][];
                long[] roots = new long[REPLAY_STEPS], nodes = new long[REPLAY_STEPS];
                double[] parameters = name.equals("random_normal") ? new double[]{0.5, 1.25}
                        : name.equals("randomuniform") ? new double[]{-2, 3}
                        : new double[]{name.equals("random_bernoulli") ? 0.375 : 2.0};
                // A plan slot carries the op's own opName: RandomNormal registers the native
                // synonym randomnormal (DECLARE_SYN(randomnormal, random_normal)).
                String planOpName = name.equals("random_normal") ? "randomnormal" : name;
                runStrictSingleDispatch(name + " live generator", planOpName,
                        List.of(new InputSpec("shape", DataType.INT, new long[]{1}, step -> {
                            roots[step] = rng.rootState();
                            nodes[step] = rng.nodeState();
                            double[] values = VulkanGeneralOpCoverageTest.nativeRandomOracle(
                                    name, DataType.FLOAT, roots[step], nodes[step], 9, parameters);
                            expected[step] = new float[values.length];
                            for (int i = 0; i < values.length; ++i) expected[step][i] = (float)values[i];
                            return Nd4j.createFromArray(9);
                        }, true)),
                        (sd, vars) -> createCanonicalShapeRandomOp(name, parameters, sd, vars.get("shape")),
                        step -> {
                            assertEquals(roots[step], rng.rootState(), "captured RNG root state");
                            assertEquals(VulkanGeneralOpCoverageTest.nativeRandomAdvance(nodes[step], 9),
                                    rng.nodeState(), "captured RNG must advance once");
                            return expected[step];
                        }, DataType.FLOAT, new long[]{9},
                        name.equals("random_bernoulli") || name.equals("randomuniform") ? 0 : 6e-6f,
                        0, false, 1L);
            }
        } finally {
            rng.setStates(oldRoot, oldNode);
        }
    }

    @Test
    void polygammaReplaysChangedOrdersThroughTwoRealStages() {
        final float[] expected = {(float)-0.5772156649015329, (float)(Math.PI*Math.PI/6),
                (float)(-2*1.2020569031595942854), (float)(Math.pow(Math.PI, 4)/15)};
        runStrictSingleDispatch("polygamma integer orders", "polygamma",
                List.of(new InputSpec("n", new long[]{4}, step -> new float[]{step%4, (step+1)%4, (step+2)%4, (step+3)%4}),
                        new InputSpec("x", new long[]{4}, step -> new float[]{1, 1, 1, 1})),
                (sd, vars) -> new Polygamma(sd, vars.get("n"), vars.get("x")).outputVariable(),
                step -> new float[]{expected[step%4], expected[(step+1)%4], expected[(step+2)%4], expected[(step+3)%4]},
                DataType.FLOAT, new long[]{4}, 3e-6f, 3e-6f, false, 1L);
    }

    private void runStrictMultiOutputSingleDispatch(
            String label,
            String canonicalOpName,
            List<InputSpec> inputSpecs,
            MultiOutputGraphBuilder graphBuilder,
            List<OutputSpec> outputSpecs) {

        assertTrue(outputSpecs.size() > 1,
                label + ": multi-output helper requires at least two outputs");
        activateSelectedDevice();
        DspDiagnostics.clear();
        // GRAPH_REPLAY for the vulkan_backend capture/replay JSON summary (device_name,
        // num_dispatches, replay_count: libnd4j/include/graph/impl/DspDiagnostics.cpp:677-699);
        // FALLBACK so assertNoFallbacks below observes rather than vacuously passes — the
        // native ring only records a category's events while that category is enabled.
        DspDiagnostics.Scope replayEvents = DspDiagnostics.scope(
                DspDiagnostics.GRAPH_REPLAY | DspDiagnostics.FALLBACK);

        SameDiff sameDiff = SameDiff.create();
        String diagnosticJson;
        try {
            Map<String, SDVariable> variables = new LinkedHashMap<>();
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            for (InputSpec spec : inputSpecs) {
                variables.put(spec.name,
                        sameDiff.placeHolder(spec.name, spec.dataType, spec.shape));
                inputs.put(spec.name, spec.arrayAt(0));
            }

            SDVariable[] outputs = graphBuilder.build(sameDiff, variables);
            assertNotNull(outputs, label + ": graph builder returned no outputs");
            assertEquals(outputSpecs.size(), outputs.length,
                    label + ": graph output count");
            String[] outputNames = new String[outputs.length];
            for (int outputIndex = 0; outputIndex < outputs.length; outputIndex++) {
                outputNames[outputIndex] = OUTPUT + outputIndex;
                sameDiff.updateVariableNameAndReference(
                        outputs[outputIndex], outputNames[outputIndex]);
            }
            sameDiff.getSessions().clear();
            sameDiff.setDspAutoCompileEnabled(true);
            sameDiff.setDspNativeAutoCompileEnabled(true);
            sameDiff.setDspFallbackToAutoIfTritonUnavailable(false);

            float[][] actual = new float[outputs.length][];
            for (int step = 0; step < REPLAY_STEPS; step++) {
                for (InputSpec spec : inputSpecs) {
                    inputs.get(spec.name).assign(spec.arrayAt(step));
                }
                Map<String, INDArray> results =
                        sameDiff.output(inputs, outputNames);
                for (int outputIndex = 0;
                        outputIndex < outputNames.length;
                        outputIndex++) {
                    OutputSpec expected = outputSpecs.get(outputIndex);
                    INDArray result = results.get(outputNames[outputIndex]);
                    assertNotNull(
                            result,
                            label + ": SameDiff returned no output["
                                    + outputIndex + "] at step " + step);
                    assertEquals(
                            expected.dataType,
                            result.dataType(),
                            label + ": output[" + outputIndex
                                    + "] dtype at step " + step);
                    assertArrayEquals(
                            expected.shape,
                            result.shape(),
                            label + ": output[" + outputIndex
                                    + "] shape at step " + step);
                    actual[outputIndex] = result.dup('c').toFloatVector();
                    assertClose(
                            expected.oracle.apply(step),
                            actual[outputIndex],
                            expected.absoluteTolerance,
                            expected.relativeTolerance,
                            label + " output[" + outputIndex
                                    + "] numerical result at step " + step);
                }
            }

            assertEquals(1, sameDiff.dsp().numSegments(),
                    label + ": a one-op graph must compile as exactly one segment");
            DspPlanAssertions.assertOpPresentInPlan(
                    sameDiff, canonicalOpName, label);
            DspPlanAssertions.assertFullyReplaying(sameDiff, label);
            assertTrue(DspPlanAssertions.getTotalGraphReplays(sameDiff) > 0,
                    label + ": no graph replay was recorded");
            DspPlanAssertions.assertAllSegmentsCompiledWith(
                    sameDiff, "Vulkan", label);
            DspPlanAssertions.assertNoSlotBySlotFallback(sameDiff, label);
            DspPlanAssertions.assertNoFallbacks(sameDiff, label);

            diagnosticJson = nativeOps.dspDiagGetJsonReport();
        } finally {
            replayEvents.close();
            sameDiff.close();
        }

        assertNotNull(diagnosticJson,
                label + ": Vulkan diagnostic report is null");
        assertTrue(diagnosticJson.contains("vulkan_backend CAPTURE_DONE"),
                () -> label + ": no real Vulkan capture event was emitted:\n"
                        + diagnosticJson);
        assertTrue(diagnosticJson.contains("vulkan_backend REPLAY_DONE"),
                () -> label + ": no real Vulkan replay event was emitted:\n"
                        + diagnosticJson);
        assertEquals(1L, jsonLongMetric(diagnosticJson, "num_dispatches"),
                () -> label
                        + ": all destinations must share one compute dispatch:\n"
                        + diagnosticJson);
        assertTrue(jsonLongMetric(diagnosticJson, "replay_count") > 0,
                () -> label + ": replay_count must be positive:\n"
                        + diagnosticJson);
        assertEquals(
                selectedDeviceName,
                jsonStringMetric(diagnosticJson, "device_name"),
                label + ": replay ran on a different Vulkan device");

        if (Boolean.getBoolean("nd4j.vulkan.test.requireHardware")) {
            String lower = selectedDeviceName.toLowerCase(Locale.ROOT);
            assertFalse(lower.contains("lavapipe")
                            || lower.contains("llvmpipe"),
                    label + ": strict hardware mode selected a software device");
        }
    }

    private void runStrictSingleDispatch(
            String label,
            String canonicalOpName,
            List<InputSpec> inputSpecs,
            GraphBuilder graphBuilder,
            IntFunction<float[]> oracle,
            float absoluteTolerance,
            float relativeTolerance) {
        runStrictSingleDispatch(
                label,
                canonicalOpName,
                inputSpecs,
                graphBuilder,
                oracle,
                DataType.FLOAT,
                null,
                absoluteTolerance,
                relativeTolerance);
    }

    private void runStrictAliasReplay(
            String label,
            String canonicalOpName,
            List<InputSpec> inputSpecs,
            GraphBuilder graphBuilder,
            IntFunction<float[]> oracle,
            DataType expectedOutputDataType,
            long[] expectedOutputShape,
            float absoluteTolerance,
            float relativeTolerance) {
        runStrictSingleDispatch(
                label,
                canonicalOpName,
                inputSpecs,
                graphBuilder,
                oracle,
                expectedOutputDataType,
                expectedOutputShape,
                absoluteTolerance,
                relativeTolerance,
                false,
                0L);
    }

    private void runStrictFrozenConstantDispatch(
            String label,
            String canonicalOpName,
            List<InputSpec> inputSpecs,
            GraphBuilder graphBuilder,
            IntFunction<float[]> oracle,
            DataType expectedOutputDataType,
            long[] expectedOutputShape,
            float absoluteTolerance,
            float relativeTolerance) {
        runStrictSingleDispatch(
                label,
                canonicalOpName,
                inputSpecs,
                graphBuilder,
                oracle,
                expectedOutputDataType,
                expectedOutputShape,
                absoluteTolerance,
                relativeTolerance,
                true,
                1L);
    }

    private void runStrictSingleDispatch(
            String label,
            String canonicalOpName,
            List<InputSpec> inputSpecs,
            GraphBuilder graphBuilder,
            IntFunction<float[]> oracle,
            DataType expectedOutputDataType,
            long[] expectedOutputShape,
            float absoluteTolerance,
            float relativeTolerance) {
        runStrictSingleDispatch(
                label,
                canonicalOpName,
                inputSpecs,
                graphBuilder,
                oracle,
                expectedOutputDataType,
                expectedOutputShape,
                absoluteTolerance,
                relativeTolerance,
                false,
                1L);
    }

    private void runStrictSingleDispatch(
            String label,
            String canonicalOpName,
            List<InputSpec> inputSpecs,
            GraphBuilder graphBuilder,
            IntFunction<float[]> oracle,
            DataType expectedOutputDataType,
            long[] expectedOutputShape,
            float absoluteTolerance,
            float relativeTolerance,
            boolean expectFrozenConstant,
            long expectedDispatches) {
        runStrictSingleDispatch(label, canonicalOpName, inputSpecs, graphBuilder, oracle,
                expectedOutputDataType, expectedOutputShape, absoluteTolerance,
                relativeTolerance, expectFrozenConstant, expectedDispatches, null);
    }

    /**
     * As above, but when {@code dispatchAccepts} is non-null the captured dispatch
     * count is checked against it instead of {@code expectedDispatches} (which must
     * then be non-zero). Used where the count is derived from device limits the
     * test cannot read (the scatter chunk size follows the workgroup and shared
     * memory limits).
     */
    private void runStrictSingleDispatch(
            String label,
            String canonicalOpName,
            List<InputSpec> inputSpecs,
            GraphBuilder graphBuilder,
            IntFunction<float[]> oracle,
            DataType expectedOutputDataType,
            long[] expectedOutputShape,
            float absoluteTolerance,
            float relativeTolerance,
            boolean expectFrozenConstant,
            long expectedDispatches,
            LongPredicate dispatchAccepts) {

        activateSelectedDevice();
        DspDiagnostics.clear();
        // GRAPH_REPLAY for the vulkan_backend capture/replay JSON summary (device_name,
        // num_dispatches, replay_count: libnd4j/include/graph/impl/DspDiagnostics.cpp:677-699);
        // FALLBACK so assertNoFallbacks below observes rather than vacuously passes — the
        // native ring only records a category's events while that category is enabled.
        DspDiagnostics.Scope replayEvents = DspDiagnostics.scope(
                DspDiagnostics.GRAPH_REPLAY | DspDiagnostics.FALLBACK);

        SameDiff sameDiff = SameDiff.create();
        String diagnosticJson;
        try {
            Map<String, SDVariable> variables = new LinkedHashMap<>();
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            for (InputSpec spec : inputSpecs) {
                variables.put(spec.name,
                        sameDiff.placeHolder(spec.name, spec.dataType, spec.shape));
                inputs.put(spec.name, spec.arrayAt(0));
            }

            SDVariable output = graphBuilder.build(sameDiff, variables);
            sameDiff.updateVariableNameAndReference(output, OUTPUT);
            sameDiff.getSessions().clear();
            sameDiff.setDspAutoCompileEnabled(true);
            sameDiff.setDspNativeAutoCompileEnabled(true);
            sameDiff.setDspFallbackToAutoIfTritonUnavailable(false);
            // The subject is one emitted kernel, not placement. Default placement splits even a
            // small plan across GPUs by free memory, which adds cross-device input migration
            // (VulkanMultiDeviceMigrationTest), so keep the plan on the device
            // activateSelectedDevice() bound.
            sameDiff.compileDynamicShapePlan(OUTPUT).assignDevices(Collections.singletonMap(
                    Nd4j.getAffinityManager().getDeviceForCurrentThread(), 1L));

            float[] actual = null;
            for (int step = 0; step < REPLAY_STEPS; step++) {
                for (InputSpec spec : inputSpecs) {
                    inputs.get(spec.name).assign(spec.arrayAt(step));
                }
                INDArray result = sameDiff.output(inputs, OUTPUT).get(OUTPUT);
                assertNotNull(result, label + ": SameDiff returned no output at step " + step);
                assertEquals(
                        expectedOutputDataType,
                        result.dataType(),
                        label + ": output dtype at step " + step);
                if (expectedOutputShape != null) {
                    assertArrayEquals(
                            expectedOutputShape,
                            result.shape(),
                            label + ": output shape at step " + step);
                }
                if (expectedDispatches == 0L) {
                    assertFalse(
                            result.isView(),
                            label + ": requested alias output was not materialized at the plan boundary at step "
                                    + step);
                }
                actual = result.dup('c').toFloatVector();
                assertClose(
                        oracle.apply(step),
                        actual,
                        absoluteTolerance,
                        relativeTolerance,
                        label + " numerical result at step " + step);
            }

            assertEquals(1, sameDiff.dsp().numSegments(),
                    label + ": a one-op graph must compile as exactly one segment");
            DspPlanAssertions.assertOpPresentInPlan(sameDiff, canonicalOpName, label);
            if (expectFrozenConstant) {
                // CUDA's established DSP contract freezes descriptor-static
                // constant segments after capture replay.  That includes both
                // zero-input generators and shape-only outputs whose placeholder
                // shapes are frozen; no later execution is needed.
                // Freezing releases the live segment handle (and therefore its
                // backend-name field), so the Vulkan backend is proven below by
                // the captured diagnostic event and selected hardware device.
                DspPlanAssertions.assertPhaseReached(
                        sameDiff, PlanPhase.SHAPES_FROZEN, label);
                DspPlanAssertions.assertSlotIsFrozenConstant(sameDiff, 0, label);
                DspPlanAssertions.assertFrozenExecCountAtLeast(sameDiff, 1, label);
                DspPlanAssertions.assertSegmentReplayMode(sameDiff, 0,
                        DspPlanAssertions.REPLAY_MODE_FROZEN_CONSTANT, label);
            } else {
                DspPlanAssertions.assertFullyReplaying(sameDiff, label);
                DspPlanAssertions.assertSegmentReplayMode(sameDiff, 0,
                        DspPlanAssertions.REPLAY_MODE_MONOLITHIC, label);
                assertTrue(DspPlanAssertions.getTotalGraphReplays(sameDiff) > 0,
                        label + ": no graph replay was recorded");
                DspPlanAssertions.assertAllSegmentsCompiledWith(
                        sameDiff, "Vulkan", label);
            }
            DspPlanAssertions.assertNoSlotBySlotFallback(sameDiff, label);
            DspPlanAssertions.assertNoFallbacks(sameDiff, label);

            diagnosticJson = nativeOps.dspDiagGetJsonReport();
        } finally {
            replayEvents.close();
            sameDiff.close();
        }

        assertNotNull(diagnosticJson, label + ": Vulkan diagnostic report is null");
        assertTrue(diagnosticJson.contains("vulkan_backend CAPTURE_DONE"),
                () -> label + ": no real Vulkan capture event was emitted:\n" + diagnosticJson);
        assertTrue(diagnosticJson.contains("vulkan_backend REPLAY_DONE"),
                () -> label + ": no real Vulkan replay event was emitted:\n" + diagnosticJson);
        if (expectedDispatches == 0L) {
            assertTrue(hasReplayEventWithDispatchCount(diagnosticJson, 0L),
                    () -> label + ": the view-only plan replayed a compute dispatch:\n"
                            + diagnosticJson);
        } else if (dispatchAccepts != null) {
            final long captured = jsonLongMetric(diagnosticJson, "num_dispatches");
            assertTrue(dispatchAccepts.test(captured),
                    () -> label + ": captured compute-dispatch count " + captured
                            + " matches no admissible plan:\n" + diagnosticJson);
        } else {
            assertEquals(expectedDispatches, jsonLongMetric(diagnosticJson, "num_dispatches"),
                    () -> label + ": unexpected captured compute-dispatch count:\n"
                            + diagnosticJson);
        }
        assertTrue(jsonLongMetric(diagnosticJson, "replay_count") > 0,
                () -> label + ": replay_count must be positive:\n" + diagnosticJson);
        assertEquals(selectedDeviceName, jsonStringMetric(diagnosticJson, "device_name"),
                label + ": replay ran on a different Vulkan device");

        if (Boolean.getBoolean("nd4j.vulkan.test.requireHardware")) {
            String lower = selectedDeviceName.toLowerCase(Locale.ROOT);
            assertFalse(lower.contains("lavapipe") || lower.contains("llvmpipe"),
                    label + ": strict hardware mode selected a software device");
        }
    }

    private static void activateSelectedDevice() {
        assertNotNull(nativeOps, "Vulkan NativeOps must be initialized");
        assertEquals(1, nativeOps.setDevice(selectedDeviceId),
                () -> "setDevice(" + selectedDeviceId + ") must succeed: "
                        + nativeOps.lastErrorMessage());
    }

    private static long jsonLongMetric(String json, String key) {
        Matcher matcher = Pattern.compile(
                "\"" + Pattern.quote(key) + "\"\\s*:\\s*([0-9]+)")
                .matcher(json);
        assertTrue(matcher.find(),
                () -> "Missing Vulkan diagnostic metric '" + key + "':\n" + json);
        return Long.parseLong(matcher.group(1));
    }

    private static boolean hasReplayEventWithDispatchCount(
            String json, long expectedDispatches) {
        return Pattern.compile(
                        "vulkan_backend REPLAY_DONE[^\\r\\n}]*replay_count=([1-9][0-9]*)"
                                + "[^\\r\\n}]*dispatches=" + expectedDispatches
                                + "(?:[^0-9]|$)")
                .matcher(json)
                .find();
    }

    private static String jsonStringMetric(String json, String key) {
        Matcher matcher = Pattern.compile(
                "\"" + Pattern.quote(key) + "\"\\s*:\\s*\"([^\"]+)\"")
                .matcher(json);
        assertTrue(matcher.find(),
                () -> "Missing Vulkan diagnostic metric '" + key + "':\n" + json);
        return matcher.group(1);
    }

    private static void assertClose(
            float[] expected,
            float[] actual,
            float absoluteTolerance,
            float relativeTolerance,
            String context) {
        assertNotNull(actual, context + ": actual output is null");
        assertEquals(expected.length, actual.length,
                context + ": output length mismatch");
        for (int i = 0; i < expected.length; i++) {
            final float wanted = expected[i];
            final float got = actual[i];
            if (Float.isNaN(wanted)) {
                assertTrue(Float.isNaN(got),
                        context + ": element[" + i + "] expected NaN but got " + got);
                continue;
            }
            if (Float.isInfinite(wanted)) {
                assertEquals(wanted, got,
                        context + ": element[" + i + "] infinity mismatch");
                continue;
            }
            float difference = Math.abs(wanted - got);
            float allowed = absoluteTolerance
                    + relativeTolerance * Math.abs(wanted);
            assertTrue(difference <= allowed,
                    context + ": element[" + i + "] expected=" + wanted
                            + " actual=" + got + " difference=" + difference
                            + " allowed=" + allowed);
        }
    }

    private static int[] acceptedChainCodes() {
        int[] result = new int[47];
        int index = 0;
        for (int code = 0; code <= 3; code++) {
            result[index++] = code;
        }
        for (int code = 10; code <= 42; code++) {
            result[index++] = code;
        }
        for (int code = 50; code <= 59; code++) {
            result[index++] = code;
        }
        assert index == result.length;
        return result;
    }

    private static boolean isBinaryChainCode(int code) {
        return (code >= 0 && code <= 3)
                || code == 31
                || code == 42
                || (code >= 50 && code <= 59);
    }

    private static float[] chainPrimary(int code, int step, int length) {
        if (code == 15 || code == 23 || code == 24 || code == 59) {
            return generalValues(step, length, 0.09f, 0.25f);
        }
        if (code == 28) {
            return generalValues(step, length, 0.08f, -0.70f);
        }
        if (code == 14 || code == 22 || code == 26 || code == 27) {
            return generalValues(step, length, 0.10f, -1.0f);
        }
        if (code == 55) {
            return generalValues(step, length, 0.08f, 0.30f);
        }
        return generalValues(step, length, 0.17f, -1.35f);
    }

    private static float[] chainSecondary(int code, int step, int length) {
        float[] values;
        if (code == 31 || code == 42) {
            values = new float[length];
            for (int i = 0; i < length; i++) {
                values[i] = 0.05f + (i % 4) * 0.05f;
            }
            return values;
        }
        if (code == 59) {
            values = new float[length];
            for (int i = 0; i < length; i++) {
                values[i] = 0.5f + (i % 4) * 0.5f;
            }
            return values;
        }

        values = generalValues(step + 13, length, 0.11f, 0.35f);
        if (code == 3 || code == 58) {
            for (int i = 0; i < length; i += 5) {
                values[i] = 0.0f;
            }
        } else if (code == 52 || code == 54) {
            for (int i = 0; i < length; i++) {
                if (Math.abs(values[i]) < 0.15f) {
                    values[i] = 0.75f;
                }
            }
        }
        return values;
    }

    private static float[] generalValues(
            int step, int length, float scale, float offset) {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) {
            int bucket = Math.floorMod(i * 7 + step * 3, 17);
            values[i] = offset + bucket * scale;
        }
        return values;
    }

    private static float[] activationBackwardValues(int step, int length) {
        final float[] boundaryValues = {
                -6.0f, -4.0f, -2.5f, -1.0f, -0.5f, 0.0f,
                0.75f, 1.0f, 2.5f, 4.0f, 6.0f, 7.0f
        };
        float[] values = new float[length];
        for (int i = 0; i < length; i++) {
            values[i] = boundaryValues[
                    Math.floorMod(i * 5 + step, boundaryValues.length)];
        }
        return values;
    }

    private static float[] activationBackwardOracle(
            float[] input,
            float[] gradient,
            DoubleUnaryOperator derivative) {
        assertEquals(input.length, gradient.length,
                "Activation backward input/gradient length");
        float[] output = new float[input.length];
        for (int i = 0; i < input.length; i++) {
            output[i] = (float) (gradient[i]
                    * derivative.applyAsDouble(input[i]));
        }
        return output;
    }

    /**
     * thresholdedrelu_bp's gate ({@code x > theta ? gradient : 0}) compares at the
     * body's own storage precision, never in double (KernelSpecOpTable.cpp): every
     * float storage type resolves {@code theta} via {@code ScalarParamSpec::exactCompare},
     * which rounds it directed (floor, since the body reads {@code x > theta}) onto that
     * storage type's own grid instead of to nearest -- the directed rounding keeps the
     * stored comparison's boolean result identical to native's un-rounded double compare
     * for every representable {@code x}, at any lane's own compute width. Narrows the
     * storage inputs with {@link #narrowToStorage} first too, since that is the value the
     * native kernel actually reads back out of a HALF/BFLOAT16 tensor.
     */
    private static float[] thresholdedReluBpStorageOracle(
            DataType type, float[] input, float[] gradient, double theta) {
        assertEquals(input.length, gradient.length,
                "thresholdedrelu_bp input/gradient length");
        float[] output = new float[input.length];
        final boolean computeIsDouble = type == DataType.FLOAT;
        final float thetaAsFloat32 = (float) theta;
        for (int i = 0; i < input.length; i++) {
            float x = narrowToStorage(type, input[i]);
            float gradientValue = narrowToStorage(type, gradient[i]);
            boolean gate = computeIsDouble
                    ? ((double) x) > theta
                    : x > thetaAsFloat32;
            output[i] = narrowToStorage(type, gate ? gradientValue : 0.0f);
        }
        return output;
    }

    private static float[] swishMulBackwardOracle(
            float[] x,
            float[] y,
            float[] gradient,
            int outputIndex) {
        assertEquals(x.length, y.length, "swish_mul_bp x/y length");
        assertEquals(x.length, gradient.length, "swish_mul_bp gradient length");
        assertTrue(outputIndex == 0 || outputIndex == 1,
                "swish_mul_bp output index must select gradX or gradY");
        float[] output = new float[x.length];
        for (int i = 0; i < x.length; i++) {
            double sigmoid = 1.0 / (1.0 + Math.exp(-x[i]));
            output[i] = outputIndex == 0
                    ? (float) (gradient[i] * y[i]
                            * (sigmoid + x[i] * sigmoid * (1.0 - sigmoid)))
                    : (float) (gradient[i] * x[i] * sigmoid);
        }
        return output;
    }

    private static float[] rmsNormBackwardOracle(
            float[] input,
            float[] gradient,
            int rows,
            int features,
            double epsilon) {
        assertEquals(rows * features, input.length,
                "rms_norm_bp input shape");
        assertEquals(input.length, gradient.length,
                "rms_norm_bp gradient shape");
        float[] output = new float[input.length];
        for (int row = 0; row < rows; row++) {
            int offset = row * features;
            double squareSum = 0.0;
            double dot = 0.0;
            for (int feature = 0; feature < features; feature++) {
                double value = input[offset + feature];
                squareSum += value * value;
                dot += value * gradient[offset + feature];
            }
            double inverseRms = 1.0
                    / Math.sqrt(squareSum / features + epsilon);
            double correction = dot / features
                    * inverseRms * inverseRms * inverseRms;
            for (int feature = 0; feature < features; feature++) {
                int index = offset + feature;
                output[index] = (float) (gradient[index] * inverseRms
                        - input[index] * correction);
            }
        }
        return output;
    }

    private static float[] fusedLayerNormBackwardOracle(
            float[] input,
            float[] gain,
            float[] gradient,
            double epsilon,
            int outputIndex) {
        assertEquals(input.length, gain.length,
                "fused_layer_norm_bp input/gain shape");
        assertEquals(input.length, gradient.length,
                "fused_layer_norm_bp input/gradient shape");
        assertTrue(outputIndex == 0 || outputIndex == 1,
                "fused_layer_norm_bp output index must select dX or dGamma");
        final int features = input.length;
        double mean = 0.0;
        for (float value : input) mean += value;
        mean /= features;
        double variance = 0.0;
        for (float value : input) {
            double centered = value - mean;
            variance += centered * centered;
        }
        variance /= features;
        double inverseStd = 1.0 / Math.sqrt(variance + epsilon);
        double meanDyGain = 0.0;
        double meanDyGainXHat = 0.0;
        for (int feature = 0; feature < features; feature++) {
            double xHat = (input[feature] - mean) * inverseStd;
            double dyGain = gradient[feature] * gain[feature];
            meanDyGain += dyGain;
            meanDyGainXHat += dyGain * xHat;
        }
        meanDyGain /= features;
        meanDyGainXHat /= features;
        float[] output = new float[features];
        for (int feature = 0; feature < features; feature++) {
            double xHat = (input[feature] - mean) * inverseStd;
            output[feature] = outputIndex == 0
                    ? (float) (inverseStd
                            * (gradient[feature] * gain[feature]
                            - meanDyGain
                            - xHat * meanDyGainXHat))
                    : (float) (gradient[feature] * xHat);
        }
        return output;
    }

    private static float[] integerValues(int step, int length) {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) {
            values[i] = Math.floorMod(i * 5 + step * 3, 13) - 6;
        }
        return values;
    }

    private static float[] applyChain(
            float[][] inputs, int[] codes, float clipMin, float clipMax) {
        float[] output = new float[inputs[0].length];
        for (int i = 0; i < output.length; i++) {
            float value = inputs[0][i];
            int secondary = 1;
            for (int code : codes) {
                float rhs = isBinaryChainCode(code)
                        ? inputs[secondary++][i]
                        : 0.0f;
                value = applyChainStep(code, value, rhs, clipMin, clipMax);
            }
            assertEquals(inputs.length, secondary,
                    "Pure-Java chain oracle did not consume every secondary input");
            output[i] = value;
        }
        return output;
    }

    private static float applyChainStep(
            int code, float value, float rhs, float clipMin, float clipMax) {
        switch (code) {
            case 0:
                return value + rhs;
            case 1:
                return value - rhs;
            case 2:
                return value * rhs;
            case 3:
                return value / rhs;
            case 10:
                return Math.max(value, 0.0f);
            case 11:
                return sigmoid(value);
            case 12:
                return (float) Math.tanh(value);
            case 13:
                // FUSED_GELU is simdOps::GELU, the sigmoid form (legacy transform 53); the tanh form
                // (PreciseGELU) is never fused.
                return fastGelu(value);
            case 14:
                return (float) Math.exp(value);
            case 15:
                return value > 0.0f ? (float) Math.log(value) : -1.0e38f;
            case 16:
                return Math.abs(value);
            case 17:
                return -value;
            case 18:
                return value * value;
            case 19:
                return (float) Math.sqrt(value);
            case 20:
            case 21:
                return value * sigmoid(value);
            case 22:
                return value * (float) Math.tanh(Math.log1p(Math.exp(value)));
            case 23:
                return 1.0f / (float) Math.sqrt(value);
            case 24:
                return 1.0f / value;
            case 25:
                return Math.signum(value);
            case 26:
                return erfApprox(value);
            case 27:
                return 1.0f - erfApprox(value);
            case 28:
                return (float) Math.log1p(value);
            case 29:
                return (float) Math.ceil(value);
            case 30:
                return Math.min(Math.max(value, clipMin), clipMax);
            case 31:
                return value >= 0.0f ? value : value * rhs;
            case 32:
                return (float) Math.floor(value);
            case 33: {
                // FUSED_ROUND is simdOps::Round = sd_round (C round): halves go
                // away from zero, where Math.rint takes the even neighbor.
                // magnitude - floored is exact, unlike magnitude + 0.5f.
                float magnitude = Math.abs(value);
                float floored = (float) Math.floor(magnitude);
                float rounded = magnitude - floored >= 0.5f ? floored + 1.0f : floored;
                return Math.copySign(rounded, value);
            }
            case 34:
                return (float) Math.sin(value);
            case 35:
                return (float) Math.cos(value);
            case 36:
                return value >= 0.0f ? value : (float) Math.expm1(value);
            case 37:
                return 1.0507009873554805f * (value >= 0.0f
                        ? value
                        : 1.6732632423543772f * (float) Math.expm1(value));
            case 38:
                return (float) Math.log1p(Math.exp(value));
            case 39:
                return value / (1.0f + Math.abs(value));
            case 40:
                // simdOps::HardSigmoid (ops.h), which fusedElementwiseChainMath.h applies.
                return Math.min(1.0f, Math.max(0.0f, 0.2f * value + 0.5f));
            case 41:
                return Math.min(1.0f, Math.max(-1.0f, value));
            case 42: {
                // simdOps::RELU(d1, d2) clamps to d2 (ops.h:1188), then RELU6 clamps at 6.
                float relu = value < rhs ? rhs : value;
                return relu < 6.0f ? relu : 6.0f;
            }
            case 50:
                return Math.min(value, rhs);
            case 51:
                return Math.max(value, rhs);
            case 52:
                return value % rhs;
            case 53:
                return (float) Math.atan2(value, rhs);
            case 54:
                return (float) Math.floor(value / rhs);
            case 55:
                return rhs / value;
            case 56:
                return rhs - value;
            case 57:
                float difference = value - rhs;
                return difference * difference;
            case 58:
                return rhs == 0.0f ? 0.0f : value * rhs;
            case 59:
                return (float) Math.pow(value, rhs);
            default:
                throw new AssertionError("Uncatalogued fused-chain opcode " + code);
        }
    }

    private static float sigmoid(float value) {
        return (float) (1.0 / (1.0 + Math.exp(-value)));
    }

    private static float fastGelu(float value) {
        return value * sigmoid(1.702f * value);
    }

    private static float gelu(float value) {
        double cube = value * value * value;
        return (float) (0.5 * value
                * (1.0 + Math.tanh(0.7978845608 * (value + 0.044715 * cube))));
    }

    private static float erfApprox(float value) {
        float absolute = Math.abs(value);
        float t = 1.0f / (1.0f + 0.3275911f * absolute);
        float polynomial = 1.061405429f;
        for (float coefficient :
                new float[]{-1.453152027f, 1.421413741f, -0.284496736f, 0.254829592f}) {
            polynomial = coefficient + polynomial * t;
        }
        polynomial *= t;
        float magnitude = 1.0f
                - polynomial * (float) Math.exp(-absolute * absolute);
        return value < 0.0f ? -magnitude : magnitude;
    }

    private static float[] gluOracle(
            float[] input, int rows, int halfWidth, String opName) {
        float[] output = new float[rows * halfWidth];
        for (int row = 0; row < rows; row++) {
            int inputOffset = row * halfWidth * 2;
            int outputOffset = row * halfWidth;
            for (int column = 0; column < halfWidth; column++) {
                float gate = input[inputOffset + column];
                float up = input[inputOffset + halfWidth + column];
                float activated;
                switch (opName) {
                    case "swiglu":
                        activated = gate * sigmoid(gate);
                        break;
                    case "geglu":
                        activated = gelu(gate);
                        break;
                    case "reglu":
                        activated = Math.max(gate, 0.0f);
                        break;
                    default:
                        throw new AssertionError("Unknown GLU variant " + opName);
                }
                output[outputOffset + column] = activated * up;
            }
        }
        return output;
    }

    private static float[] meanSquareOracle(
            float[] input, int rows, int width) {
        float[] output = new float[rows];
        for (int row = 0; row < rows; row++) {
            float sum = 0.0f;
            for (int column = 0; column < width; column++) {
                float value = input[row * width + column];
                sum += value * value;
            }
            output[row] = sum / width;
        }
        return output;
    }

    private static float[] logSumExpAxesZeroTwoOracle(
            float[] input, int batch, int middle, int width) {
        float[] output = new float[middle];
        for (int m = 0; m < middle; m++) {
            double maximum = Double.NEGATIVE_INFINITY;
            for (int b = 0; b < batch; b++) {
                for (int w = 0; w < width; w++) {
                    maximum = Math.max(
                            maximum, input[(b * middle + m) * width + w]);
                }
            }
            double exponentialSum = 0.0;
            for (int b = 0; b < batch; b++) {
                for (int w = 0; w < width; w++) {
                    exponentialSum += Math.exp(
                            input[(b * middle + m) * width + w] - maximum);
                }
            }
            output[m] = (float) (maximum + Math.log(exponentialSum));
        }
        return output;
    }

    private static float[] statisticalAxesZeroTwoOracle(
            float[] input,
            int batch,
            int middle,
            int width,
            boolean biasCorrected,
            boolean squareRoot) {
        float[] output = new float[middle];
        final int count = batch * width;
        final int denominator = count - (biasCorrected ? 1 : 0);
        assertTrue(denominator > 0,
                "Statistical reduction oracle requires a positive denominator");
        for (int m = 0; m < middle; m++) {
            double mean = 0.0;
            for (int b = 0; b < batch; b++) {
                for (int w = 0; w < width; w++) {
                    mean += input[(b * middle + m) * width + w];
                }
            }
            mean /= count;
            double sumSquares = 0.0;
            for (int b = 0; b < batch; b++) {
                for (int w = 0; w < width; w++) {
                    double delta = input[(b * middle + m) * width + w] - mean;
                    sumSquares += delta * delta;
                }
            }
            double variance = sumSquares / denominator;
            output[m] = (float) (squareRoot ? Math.sqrt(variance) : variance);
        }
        return output;
    }

    private static float[] argReductionValues(
            int step, int batch, int rows, int width) {
        float[] values = new float[batch * rows * width];
        for (int outer = 0; outer < batch * rows; outer++) {
            int base = outer * width;
            for (int column = 0; column < width; column++) {
                values[base + column] =
                        (float) Math.sin((step + 1) * 0.17
                                + outer * 0.41 + column * 0.73);
            }
            int maximumIndex = Math.floorMod(step + outer, width);
            int minimumIndex = Math.floorMod(step + outer + 2, width);
            values[base + maximumIndex] = 100.0f + step + outer;
            values[base + minimumIndex] = -100.0f - step - outer;
            if (outer == 0) {
                // Exercise first-index tie behavior without making every replay
                // choose the same coordinate.
                int tiedMaximum = (maximumIndex + 1) % width;
                if (tiedMaximum != minimumIndex) {
                    values[base + tiedMaximum] = values[base + maximumIndex];
                }
            }
        }
        return values;
    }

    private static INDArray argReductionStridedInput(
            int step, int batch, int rows, int width) {
        INDArray storage = Nd4j.zeros(
                DataType.FLOAT, batch, rows, width * 2L);
        INDArray view = storage.get(
                NDArrayIndex.all(),
                NDArrayIndex.all(),
                NDArrayIndex.interval(0, 2, width * 2L));
        view.assign(Nd4j.create(
                argReductionValues(step, batch, rows, width),
                new long[]{batch, rows, width}));
        assertTrue(view.isView(), "Index-reduction input must remain a view");
        assertEquals(2L, view.stride(2),
                "Index-reduction feature dimension must have stride two");
        return view;
    }

    private static float[] argReductionOracle(
            float[] input, int outerSize, int width, boolean maximum) {
        float[] output = new float[outerSize];
        for (int outer = 0; outer < outerSize; outer++) {
            int base = outer * width;
            int bestIndex = 0;
            float best = input[base];
            for (int column = 1; column < width; column++) {
                float candidate = input[base + column];
                if (maximum ? candidate > best : candidate < best) {
                    best = candidate;
                    bestIndex = column;
                }
            }
            output[outer] = bestIndex;
        }
        return output;
    }

    private static float[] transformedReductionValues(
            DataType dataType, int step, int length) {
        float[] values = new float[length];
        for (int index = 0; index < length; index++) {
            int integral =
                    Math.floorMod(index * 5 + step * 3, 13) - 6;
            values[index] = dataType == DataType.INT32
                    ? integral
                    : integral + (index % 3) * 0.125f;
        }
        return values;
    }

    private static INDArray transformedReductionStridedInput(
            DataType dataType,
            int step,
            int batch,
            int rows,
            int width) {
        INDArray storage = Nd4j.zeros(
                dataType, batch, rows, width * 2L);
        INDArray view = storage.get(
                NDArrayIndex.all(),
                NDArrayIndex.all(),
                NDArrayIndex.interval(0, 2, width * 2L));
        view.assign(Nd4j.create(
                transformedReductionValues(
                        dataType, step, batch * rows * width),
                new long[]{batch, rows, width},
                dataType));
        assertTrue(view.isView(),
                "Transformed-reduction input must remain a view");
        assertEquals(2L, view.stride(2),
                "Transformed-reduction feature dimension must have stride two");
        return view;
    }

    private static float[] transformedLastAxisReductionOracle(
            float[] input,
            int outerSize,
            int width,
            boolean squareAndSum) {
        float[] output = new float[outerSize];
        for (int outer = 0; outer < outerSize; outer++) {
            int base = outer * width;
            double accumulator = 0.0;
            for (int column = 0; column < width; column++) {
                double value = input[base + column];
                if (squareAndSum) {
                    accumulator += value * value;
                } else if (Math.abs(value) > accumulator) {
                    // ops.h NormMax: sd_max(|opOutput|, |old|), so NaN never wins.
                    accumulator = Math.abs(value);
                }
            }
            output[outer] = (float) accumulator;
        }
        return output;
    }

    private static float[] baseLastAxisReductionOracle(
            float[] input,
            int outerSize,
            int width,
            String opName) {
        assertEquals(outerSize * width, input.length,
                "Base-reduction oracle input length");
        float[] output = new float[outerSize];
        for (int outer = 0; outer < outerSize; outer++) {
            double accumulator;
            if (opName.equals("reduce_prod")) {
                accumulator = 1.0;
            } else if (opName.equals("reduce_max")) {
                accumulator = -Double.MAX_VALUE;
            } else if (opName.equals("reduce_min")) {
                accumulator = Double.MAX_VALUE;
            } else {
                accumulator = 0.0;
            }
            for (int column = 0; column < width; column++) {
                double value = input[outer * width + column];
                if (opName.equals("reduce_prod")) {
                    accumulator *= value;
                } else if (opName.equals("reduce_max")) {
                    // ops.h Max: sd_max(opOutput, old) keeps old for NaN and for
                    // a zero of either sign after the first.
                    if (value > accumulator) {
                        accumulator = value;
                    }
                } else if (opName.equals("reduce_min")) {
                    if (value < accumulator) {
                        accumulator = value;
                    }
                } else if (opName.equals("reduce_sum") ||
                        opName.equals("reduce_mean")) {
                    accumulator += value;
                } else {
                    throw new IllegalArgumentException(
                            "Unsupported base reduction oracle: " + opName);
                }
            }
            if (opName.equals("reduce_mean")) {
                accumulator /= width;
            }
            output[outer] = (float) accumulator;
        }
        return output;
    }

    private static float[] absoluteArgReductionValues(
            DataType dataType,
            int step,
            int batch,
            int rows,
            int width) {
        assertEquals(7, width,
                "Absolute-index test templates require width seven");
        final float[] template = dataType == DataType.INT32
                ? new float[]{
                        Integer.MIN_VALUE, -1.0f, 7.0f, 1.0f,
                        -23.0f, 9.0f, -4.0f}
                : new float[]{
                        9.0f, -1.0f, -5.0f, 1.0f,
                        -12.0f, 12.0f, -7.0f};
        float[] values = new float[batch * rows * width];
        for (int outer = 0; outer < batch * rows; outer++) {
            int shift = Math.floorMod(step + outer * 2, width);
            for (int column = 0; column < width; column++) {
                int templateIndex =
                        Math.floorMod(column - shift, width);
                values[outer * width + column] =
                        template[templateIndex];
            }
        }
        return values;
    }

    private static INDArray absoluteArgReductionStridedInput(
            DataType dataType,
            int step,
            int batch,
            int rows,
            int width) {
        INDArray storage = Nd4j.zeros(
                dataType, batch, rows, width * 2L);
        INDArray view = storage.get(
                NDArrayIndex.all(),
                NDArrayIndex.all(),
                NDArrayIndex.interval(0, 2, width * 2L));
        view.assign(Nd4j.create(
                absoluteArgReductionValues(
                        dataType, step, batch, rows, width),
                new long[]{batch, rows, width},
                dataType));
        assertTrue(view.isView(),
                "Absolute-index input must remain a view");
        assertEquals(2L, view.stride(2),
                "Absolute-index feature dimension must have stride two");
        return view;
    }

    private static float[] absoluteArgReductionOracle(
            float[] input,
            int outerSize,
            int width,
            boolean maximum) {
        float[] output = new float[outerSize];
        for (int outer = 0; outer < outerSize; outer++) {
            int base = outer * width;
            int bestIndex = 0;
            float bestMagnitude = Math.abs(input[base]);
            for (int column = 1; column < width; column++) {
                float candidateMagnitude =
                        Math.abs(input[base + column]);
                if (maximum
                        ? candidateMagnitude > bestMagnitude
                        : candidateMagnitude < bestMagnitude) {
                    bestMagnitude = candidateMagnitude;
                    bestIndex = column;
                }
            }
            output[outer] = bestIndex;
        }
        return output;
    }

    private static INDArray denseFortranInput(
            float[] logicalValues, long[] shape) {
        INDArray result =
                Nd4j.createUninitialized(DataType.FLOAT, shape, 'f');
        result.assign(Nd4j.create(logicalValues, shape));
        assertFalse(result.isView(),
                "Fortran raw-copy payload must own its storage");
        assertEquals('f', result.ordering(),
                "Fortran raw-copy payload order");
        long expectedStride = 1L;
        for (int dimension = 0; dimension < shape.length; dimension++) {
            assertEquals(expectedStride, result.stride(dimension),
                    "Fortran raw-copy payload stride at dimension " + dimension);
            expectedStride *= shape[dimension];
        }
        return result;
    }

    private static float[] linearCopyFortranOracle(
            float[] inputLogicalValues,
            long[] inputShape,
            long[] outputShape) {
        long inputLength = 1;
        for (long dimension : inputShape) {
            inputLength *= dimension;
        }
        long outputLength = 1;
        for (long dimension : outputShape) {
            outputLength *= dimension;
        }
        assertEquals(inputLength, outputLength,
                "Full Fortran raw-copy test requires equal element counts");
        assertEquals(inputLength, inputLogicalValues.length,
                "Fortran raw-copy input value count");

        float[] physicalValues = new float[inputLogicalValues.length];
        for (int physicalOffset = 0;
                physicalOffset < physicalValues.length;
                physicalOffset++) {
            long remaining = physicalOffset;
            long cLinearIndex = 0;
            long cStride = 1;
            long[] coordinates = new long[inputShape.length];
            for (int dimension = 0;
                    dimension < inputShape.length;
                    dimension++) {
                coordinates[dimension] =
                        remaining % inputShape[dimension];
                remaining /= inputShape[dimension];
            }
            for (int dimension = inputShape.length - 1;
                    dimension >= 0;
                    dimension--) {
                cLinearIndex += coordinates[dimension] * cStride;
                cStride *= inputShape[dimension];
            }
            physicalValues[physicalOffset] =
                    inputLogicalValues[(int) cLinearIndex];
        }

        float[] outputLogicalValues = new float[physicalValues.length];
        for (int cLinearIndex = 0;
                cLinearIndex < outputLogicalValues.length;
                cLinearIndex++) {
            long remaining = cLinearIndex;
            long[] coordinates = new long[outputShape.length];
            for (int dimension = outputShape.length - 1;
                    dimension >= 0;
                    dimension--) {
                coordinates[dimension] =
                        remaining % outputShape[dimension];
                remaining /= outputShape[dimension];
            }

            long physicalOffset = 0;
            long fortranStride = 1;
            for (int dimension = 0;
                    dimension < outputShape.length;
                    dimension++) {
                physicalOffset +=
                        coordinates[dimension] * fortranStride;
                fortranStride *= outputShape[dimension];
            }
            outputLogicalValues[cLinearIndex] =
                    physicalValues[(int) physicalOffset];
        }
        return outputLogicalValues;
    }

    private static float[] biasAddNchwOracle(
            float[] input,
            float[] bias,
            int batch,
            int channels,
            int width) {
        float[] output = new float[input.length];
        for (int b = 0; b < batch; b++) {
            for (int channel = 0; channel < channels; channel++) {
                for (int w = 0; w < width; w++) {
                    int index = (b * channels + channel) * width + w;
                    output[index] = input[index] + bias[channel];
                }
            }
        }
        return output;
    }

    private static float[] biasAddNhwcOracle(
            float[] input,
            float[] bias,
            int batch,
            int width,
            int channels) {
        float[] output = new float[input.length];
        for (int b = 0; b < batch; b++) {
            for (int w = 0; w < width; w++) {
                for (int channel = 0; channel < channels; channel++) {
                    int index = (b * width + w) * channels + channel;
                    output[index] = input[index] + bias[channel];
                }
            }
        }
        return output;
    }

    private static float[] preluOracle(
            float[] input,
            float[] alpha,
            int batch,
            int channels,
            int width) {
        float[] output = new float[input.length];
        for (int b = 0; b < batch; b++) {
            for (int channel = 0; channel < channels; channel++) {
                for (int w = 0; w < width; w++) {
                    int index = (b * channels + channel) * width + w;
                    float value = input[index];
                    output[index] = value >= 0.0f
                            ? value
                            : value * alpha[channel * width + w];
                }
            }
        }
        return output;
    }

    private static float[] positiveVarianceValues(int step, int length) {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) {
            values[i] = 0.35f + 0.07f * Math.floorMod(i * 3 + step, 9);
        }
        return values;
    }

    private static float[] batchNormOracle(
            float[] input,
            float[] mean,
            float[] variance,
            float[] gamma,
            float[] beta,
            int batch,
            int channels,
            int width,
            double epsilon) {
        float[] output = new float[input.length];
        for (int b = 0; b < batch; b++) {
            for (int channel = 0; channel < channels; channel++) {
                for (int w = 0; w < width; w++) {
                    int index = (b * channels + channel) * width + w;
                    output[index] = (float) (gamma[w]
                            * ((input[index] - mean[w])
                            / Math.sqrt(variance[w] + epsilon))
                            + beta[w]);
                }
            }
        }
        return output;
    }

    private static float[] constantValues(int length, float value) {
        float[] output = new float[length];
        Arrays.fill(output, value);
        return output;
    }

    private static float[] oneHotIndexValues(int step) {
        float[] values = new float[6];
        for (int i = 0; i < values.length; i++) {
            int integral = Math.floorMod(step + i * 3, 7) - 1;
            values[i] = integral < 0
                    ? integral + 0.25f
                    : integral + (i % 2 == 0 ? 0.75f : 0.125f);
        }
        return values;
    }

    private static float[] oneHotOracle(
            float[] indices,
            int rows,
            int columns,
            int axis,
            int depth,
            float on,
            float off) {
        assertEquals(1, axis, "This strict oracle exercises axis=1");
        float[] output = new float[rows * depth * columns];
        for (int row = 0; row < rows; row++) {
            for (int category = 0; category < depth; category++) {
                for (int column = 0; column < columns; column++) {
                    int inputIndex = row * columns + column;
                    int outputIndex =
                            (row * depth + category) * columns + column;
                    output[outputIndex] =
                            category == (int) indices[inputIndex] ? on : off;
                }
            }
        }
        return output;
    }

    private static float[] eyeOracle(
            int batches, int rows, int columns) {
        float[] output = new float[batches * rows * columns];
        int diagonal = Math.min(rows, columns);
        for (int batch = 0; batch < batches; batch++) {
            for (int coordinate = 0; coordinate < diagonal; coordinate++) {
                int logicalIndex =
                        (batch * rows + coordinate) * columns + coordinate;
                output[logicalIndex] = 1.0f;
            }
        }
        return output;
    }

    private static float[] linSpaceOracle(
            double start, double end, int steps) {
        float[] output = new float[steps];
        double increment = steps == 1 ? 0.0 : (end - start) / (steps - 1.0);
        for (int i = 0; i < steps; i++) {
            output[i] = (float) (start + increment * i);
        }
        return output;
    }

    private static float[] rangeOracle(
            double start, double delta, int steps) {
        float[] output = new float[steps];
        for (int i = 0; i < steps; i++) {
            output[i] = (float) (start + delta * i);
        }
        return output;
    }

    /**
     * range.cpp's three-TArg form: start and delta become FLOAT32 scalars, the helper reads
     * them as T, and {@code s + i * d} runs through T's operators, each rounding its float
     * result to T.
     */
    private static float[] rangeStorageOracle(
            DataType type, double start, double delta, int steps) {
        float s = narrowToStorage(type, (float) start);
        float d = narrowToStorage(type, (float) delta);
        float[] output = new float[steps];
        for (int i = 0; i < steps; i++) {
            // helpers/range.h rangeElementValue<T>: static_cast<T>(i) * delta, so the index is
            // itself a T value (bfloat16(257) == 256) before the multiply rounds.
            float product = narrowToStorage(type, narrowToStorage(type, (float) i) * d);
            output[i] = narrowToStorage(type, s + product);
        }
        return output;
    }

    /**
     * NDArray::linspace: {@code start + step * e} in double, then static_cast&lt;T&gt;. FLOAT rounds
     * the double once; float16(double)/bfloat16(double) narrow through the float rounded to odd
     * (types/round_to_odd.h), so the 16-bit result is also the double's single rounding.
     */
    private static float[] linSpaceStorageOracle(
            DataType type, double start, double end, int steps) {
        float[] output = new float[steps];
        double increment = steps == 1 ? 0.0 : (end - start) / (steps - 1.0);
        for (int i = 0; i < steps; i++) {
            double value = start + increment * i;
            output[i] = type == DataType.FLOAT
                    ? (float) value
                    : narrowToStorage(type, HalfPrecisionRounding.floatRoundedToOdd(value));
        }
        return output;
    }

    /** The float16(float) / bfloat16(float) round-to-nearest-even narrowing; FLOAT is the identity. */
    private static float narrowToStorage(DataType type, float value) {
        switch (type) {
            case FLOAT:
                return value;
            case HALF:
                return roundToBinaryFormat(value, 10, -14, 15);
            case BFLOAT16:
                return roundToBinaryFormat(value, 7, -126, 127);
            default:
                throw new IllegalArgumentException("Not a floating storage type: " + type);
        }
    }

    /**
     * {@link #narrowToStorage(DataType, float)} applied element-wise, with DOUBLE treated
     * as an identity alongside FLOAT: widening a binary32 value to binary64 never loses
     * precision, so a raw-copy oracle (e.g. win_part/win_unpart) built from this sees the
     * same value DOUBLE storage actually holds.
     */
    private static float[] narrowStorageArray(DataType type, float[] values) {
        if (type == DataType.FLOAT || type == DataType.DOUBLE) {
            return values;
        }
        float[] narrowed = new float[values.length];
        for (int i = 0; i < values.length; i++) {
            narrowed[i] = narrowToStorage(type, values[i]);
        }
        return narrowed;
    }

    /**
     * Round {@code value} to nearest-even in a binary format with {@code mantissaBits}
     * explicit significand bits, minimum normal exponent {@code minExponent} (below it the
     * quantum stays fixed, giving subnormals) and maximum exponent {@code maxExponent}.
     */
    private static float roundToBinaryFormat(
            float value, int mantissaBits, int minExponent, int maxExponent) {
        if (value == 0.0f || Float.isNaN(value) || Float.isInfinite(value)) {
            return value;
        }
        int exponent = Math.max(Math.getExponent(value), minExponent);
        double quantum = Math.scalb(1.0, exponent - mantissaBits);
        // value / quantum and the product below are exact; Math.rint rounds half to even.
        double rounded = Math.rint(value / quantum) * quantum;
        if (Math.abs(rounded) >= Math.scalb(1.0, maxExponent + 1)) {
            return value > 0.0f ? Float.POSITIVE_INFINITY : Float.NEGATIVE_INFINITY;
        }
        return (float) rounded;
    }

    private static float[] triuOracle(
            float[] input,
            int batch,
            int rows,
            int columns,
            int diagonal) {
        float[] output = new float[input.length];
        for (int b = 0; b < batch; b++) {
            for (int row = 0; row < rows; row++) {
                for (int column = 0; column < columns; column++) {
                    int index = (b * rows + row) * columns + column;
                    output[index] = column - row >= diagonal ? input[index] : 0.0f;
                }
            }
        }
        return output;
    }

    private static float[] splitShardOracle(
            float[] input,
            int rows,
            int width,
            int shards,
            int selectedShard) {
        assertEquals(0, width % shards,
                "Split oracle requires equal shards");
        int shardWidth = width / shards;
        float[] output = new float[rows * shardWidth];
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < shardWidth; column++) {
                output[row * shardWidth + column] =
                        input[row * width + selectedShard * shardWidth + column];
            }
        }
        return output;
    }

    private static float[] unstackSliceOracle(
            float[] input,
            int batch,
            int slices,
            int width,
            int selectedSlice) {
        float[] output = new float[batch * width];
        for (int b = 0; b < batch; b++) {
            for (int column = 0; column < width; column++) {
                output[b * width + column] =
                        input[(b * slices + selectedSlice) * width + column];
            }
        }
        return output;
    }

    private static float[] batchedMatmulOracle(
            float[] left,
            float[] right,
            int batch,
            int rows,
            int inner,
            int columns) {
        float[] output = new float[batch * rows * columns];
        for (int b = 0; b < batch; b++) {
            for (int row = 0; row < rows; row++) {
                for (int column = 0; column < columns; column++) {
                    float sum = 0.0f;
                    for (int k = 0; k < inner; k++) {
                        sum += left[(b * rows + row) * inner + k]
                                * right[(b * inner + k) * columns + column];
                    }
                    output[(b * rows + row) * columns + column] = sum;
                }
            }
        }
        return output;
    }

    private static float[] batchedMatrixProductOracle(
            float[] left,
            float[] right,
            int rows,
            int inner,
            int columns,
            boolean transposeLeft,
            boolean transposeRight,
            float alpha) {
        assertEquals(rows * inner, left.length,
                "Batched matrix-list left operand length");
        assertEquals(inner * columns, right.length,
                "Batched matrix-list right operand length");
        float[] output = new float[rows * columns];
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < columns; column++) {
                float sum = 0.0f;
                for (int k = 0; k < inner; k++) {
                    int leftIndex = transposeLeft
                            ? k * rows + row
                            : row * inner + k;
                    int rightIndex = transposeRight
                            ? column * inner + k
                            : k * columns + column;
                    sum += left[leftIndex] * right[rightIndex];
                }
                output[row * columns + column] = alpha * sum;
            }
        }
        return output;
    }

    private static float[] attentionProjectionOracle(
            float[] attention,
            float[] weight,
            float[] bias,
            int batch,
            int sequence,
            int hidden,
            int outputSize) {
        float[] output = new float[batch * sequence * outputSize];
        for (int b = 0; b < batch; b++) {
            for (int token = 0; token < sequence; token++) {
                for (int column = 0; column < outputSize; column++) {
                    float sum = bias == null ? 0.0f : bias[column];
                    for (int k = 0; k < hidden; k++) {
                        sum += attention[(b * sequence + token) * hidden + k]
                                * weight[k * outputSize + column];
                    }
                    output[(b * sequence + token) * outputSize + column] = sum;
                }
            }
        }
        return output;
    }

    private static float[] logSoftmaxOracle(
            float[] input, int rows, int width) {
        float[] output = new float[input.length];
        for (int row = 0; row < rows; row++) {
            int offset = row * width;
            double maximum = Double.NEGATIVE_INFINITY;
            for (int column = 0; column < width; column++) {
                maximum = Math.max(maximum, input[offset + column]);
            }
            double exponentialSum = 0.0;
            for (int column = 0; column < width; column++) {
                exponentialSum += Math.exp(input[offset + column] - maximum);
            }
            double logDenominator = maximum + Math.log(exponentialSum);
            for (int column = 0; column < width; column++) {
                output[offset + column] =
                        (float) (input[offset + column] - logDenominator);
            }
        }
        return output;
    }

    private static float[] biasDropoutResidualOracle(
            float[] input,
            float[] bias,
            float[] residual,
            int rows,
            int width) {
        float[] output = new float[input.length];
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < width; column++) {
                int index = row * width + column;
                output[index] = input[index] + bias[column] + residual[index];
            }
        }
        return output;
    }

    private static float[] softplusExtremeValues(int step) {
        float[] values = {
                -120.0f, -100.0f, -88.0f, -50.0f,
                -20.0f, -2.0f, 0.0f, 2.0f,
                20.0f, 50.0f, 88.0f, 120.0f
        };
        float delta = (Math.floorMod(step, 5) - 2) * 0.125f;
        for (int i = 0; i < values.length; i++) {
            values[i] += delta;
        }
        return values;
    }

    private static float[] softplusOracle(float[] input) {
        float[] output = new float[input.length];
        for (int i = 0; i < input.length; i++) {
            double value = input[i];
            output[i] = (float) (Math.max(value, 0.0)
                    + Math.log1p(Math.exp(-Math.abs(value))));
            assertTrue(Float.isFinite(output[i]),
                    "Stable softplus oracle must remain finite for input " + value);
        }
        return output;
    }

    private static float[] mapValues(
            float[] input, DoubleUnaryOperator operation) {
        float[] output = new float[input.length];
        for (int i = 0; i < input.length; i++) {
            output[i] = (float) operation.applyAsDouble(input[i]);
        }
        return output;
    }

    private static double rationalTanh(double value) {
        double d = value * (2.0 / 3.0);
        double d2 = d * d;
        double denominator =
                1.0 + Math.abs(d) + d2 + 1.41645 * d2 * d2;
        double approximation = 1.0 - 1.0 / denominator;
        return 1.7159 * Math.signum(d) * approximation;
    }

    private static float[] roundingValues(int step) {
        float[] base = {
                -3.5f, -2.5f, -1.5f, -0.5f,
                0.5f, 1.5f, 2.5f, 3.5f,
                -4.25f, -0.25f, 0.25f, 4.25f
        };
        float[] values = new float[base.length];
        for (int i = 0; i < values.length; i++) {
            values[i] = base[Math.floorMod(i + step, base.length)];
        }
        return values;
    }

    private static float[] nonNegativeIntegerValues(int step, int length) {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) {
            values[i] = Math.floorMod(i * 3 + step, 9);
        }
        return values;
    }

    private static float[] signedIntegerValues(int step, int length) {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) {
            values[i] = Math.floorMod(i * 5 + step * 2, 11) - 5;
        }
        return values;
    }

    private static float[] divisorValues(int step, int rows) {
        float[] values = new float[rows];
        for (int row = 0; row < rows; row++) {
            float magnitude =
                    1.25f + 0.25f * Math.floorMod(row * 2 + step, 5);
            values[row] =
                    Math.floorMod(row + step, 2) == 0 ? magnitude : -magnitude;
        }
        return values;
    }

    private static float[] realDivisionOracle(
            float[] numerator,
            float[] denominatorByRow,
            int batch,
            int rows,
            int width) {
        float[] output = new float[numerator.length];
        for (int b = 0; b < batch; b++) {
            for (int row = 0; row < rows; row++) {
                for (int column = 0; column < width; column++) {
                    int index = (b * rows + row) * width + column;
                    output[index] =
                            numerator[index] / denominatorByRow[row];
                }
            }
        }
        return output;
    }

    private static float[] pairwiseOracle(
            float[] left,
            float[] right,
            DoubleBinaryOperator operation) {
        assertEquals(left.length, right.length, "Pairwise oracle lengths");
        float[] output = new float[left.length];
        for (int i = 0; i < left.length; i++) {
            output[i] =
                    (float) operation.applyAsDouble(left[i], right[i]);
        }
        return output;
    }

    private static float[] siluAndMulOracle(float[] gate, float[] up) {
        assertEquals(gate.length, up.length, "SiLU-and-mul oracle lengths");
        float[] output = new float[gate.length];
        for (int i = 0; i < gate.length; i++) {
            double value = gate[i];
            double sigmoid = 1.0 / (1.0 + Math.exp(-value));
            output[i] = (float) (value * sigmoid * up[i]);
        }
        return output;
    }

    private static float[] rankThreeNormOracle(
            float[] input,
            int batch,
            int rows,
            int width,
            boolean euclidean) {
        assertEquals(
                batch * rows * width,
                input.length,
                "Rank-three norm oracle input length");
        float[] output = new float[rows];
        for (int row = 0; row < rows; row++) {
            double accumulator = 0.0;
            for (int b = 0; b < batch; b++) {
                for (int column = 0; column < width; column++) {
                    double value = input[(b * rows + row) * width + column];
                    accumulator += euclidean
                            ? value * value
                            : Math.abs(value);
                }
            }
            output[row] = (float) (euclidean
                    ? Math.sqrt(accumulator)
                    : accumulator);
        }
        return output;
    }

    private static float[] groupedAttentionOracle(
            float[] query,
            float[] key,
            float[] value,
            int batch,
            int querySteps,
            int keySteps,
            int queryHeads,
            int keyValueHeads,
            int headDimension,
            double scale,
            boolean causal) {
        assertEquals(
                0,
                queryHeads % keyValueHeads,
                "Query heads must divide evenly into KV groups");
        assertEquals(
                batch * querySteps * queryHeads * headDimension,
                query.length,
                "Attention query length");
        assertEquals(
                batch * keySteps * keyValueHeads * headDimension,
                key.length,
                "Attention key length");
        assertEquals(key.length, value.length, "Attention key/value lengths");

        float[] output = new float[query.length];
        int headsPerGroup = queryHeads / keyValueHeads;
        int causalOffset = Math.max(keySteps - querySteps, 0);
        double[] scores = new double[keySteps];

        for (int b = 0; b < batch; b++) {
            for (int queryStep = 0; queryStep < querySteps; queryStep++) {
                int lastVisibleKey = causal
                        ? Math.min(keySteps - 1, queryStep + causalOffset)
                        : keySteps - 1;
                for (int queryHead = 0; queryHead < queryHeads; queryHead++) {
                    int keyValueHead = queryHead / headsPerGroup;
                    double maximum = Double.NEGATIVE_INFINITY;
                    for (int keyStep = 0; keyStep <= lastVisibleKey; keyStep++) {
                        double dot = 0.0;
                        for (int feature = 0;
                             feature < headDimension;
                             feature++) {
                            int queryIndex =
                                    (((b * querySteps + queryStep)
                                            * queryHeads + queryHead)
                                            * headDimension + feature);
                            int keyIndex =
                                    (((b * keySteps + keyStep)
                                            * keyValueHeads + keyValueHead)
                                            * headDimension + feature);
                            dot += query[queryIndex] * key[keyIndex];
                        }
                        scores[keyStep] = dot * scale;
                        maximum = Math.max(maximum, scores[keyStep]);
                    }

                    double denominator = 0.0;
                    for (int keyStep = 0; keyStep <= lastVisibleKey; keyStep++) {
                        denominator += Math.exp(scores[keyStep] - maximum);
                    }

                    for (int feature = 0;
                         feature < headDimension;
                         feature++) {
                        double weighted = 0.0;
                        for (int keyStep = 0;
                             keyStep <= lastVisibleKey;
                             keyStep++) {
                            double probability =
                                    Math.exp(scores[keyStep] - maximum)
                                            / denominator;
                            int valueIndex =
                                    (((b * keySteps + keyStep)
                                            * keyValueHeads + keyValueHead)
                                            * headDimension + feature);
                            weighted += probability * value[valueIndex];
                        }
                        int outputIndex =
                                (((b * querySteps + queryStep)
                                        * queryHeads + queryHead)
                                        * headDimension + feature);
                        output[outputIndex] = (float) weighted;
                    }
                }
            }
        }
        return output;
    }

    private static float[] positionValues(int step, int length, int offset) {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) {
            values[i] = Math.floorMod(i * 2 + step + offset, 11);
        }
        return values;
    }

    private static float[] mropeOracle(
            float[] input,
            float[] positionT,
            float[] positionH,
            float[] positionW,
            int batch,
            int sequence,
            int heads,
            int headDimension,
            int sectionT,
            int sectionH,
            int sectionW,
            boolean interleaved,
            double frequencyBase) {
        assertEquals(0, headDimension % 2,
                "M-RoPE head dimension must contain complete rotation pairs");
        int halfDimension = headDimension / 2;
        // HF mrope_section counts rotation pairs: the sections sum to head_dim / 2.
        assertEquals(halfDimension, sectionT + sectionH + sectionW,
                "M-RoPE sections must count the head's rotation pairs");

        // HF recomposition_frequencies: which position stream drives rotation pair j.
        // Contiguous (modeling_qwen2_vl.py): split(mrope_section) chunk i takes stream i.
        // Interleaved (modeling_qwen3_vl.py): temporal, overwritten on
        // slice(offset, mrope_section[offset] * 3, 3) by height (1) and width (2).
        int[] sections = {sectionT, sectionH, sectionW};
        int[] stream = new int[halfDimension];
        if (interleaved) {
            for (int offset = 1; offset <= 2; offset++) {
                for (int j = offset; j < Math.min(sections[offset] * 3, halfDimension); j += 3) {
                    stream[j] = offset;
                }
            }
        } else {
            int j = 0;
            for (int chunk = 0; chunk < 3; chunk++) {
                for (int k = 0; k < sections[chunk]; k++) {
                    stream[j++] = chunk;
                }
            }
        }
        float[][] positions = {positionT, positionH, positionW};

        float[] output = new float[input.length];
        for (int b = 0; b < batch; b++) {
            for (int token = 0; token < sequence; token++) {
                int positionIndex = b * sequence + token;
                for (int head = 0; head < heads; head++) {
                    int base = ((b * sequence + token) * heads + head) * headDimension;
                    for (int dimension = 0;
                         dimension < halfDimension;
                         dimension++) {
                        float position = positions[stream[dimension]][positionIndex];
                        // HF inv_freq: 1 / base^(arange(0, dim, 2) / dim), shared by every stream.
                        double exponent = 2.0 * dimension / headDimension;
                        double angle = position / Math.pow(frequencyBase, exponent);
                        double cosine = Math.cos(angle);
                        double sine = Math.sin(angle);
                        int firstIndex = base + dimension;
                        int secondIndex = firstIndex + halfDimension;
                        float first = input[firstIndex];
                        float second = input[secondIndex];
                        output[firstIndex] =
                                (float) (first * cosine - second * sine);
                        output[secondIndex] =
                                (float) (first * sine + second * cosine);
                    }
                }
            }
        }
        return output;
    }

    private static INDArray featureStridedInput(
            int step, int batch, int sequence, int headDimension) {
        INDArray storage = Nd4j.zeros(
                DataType.FLOAT, batch, sequence, headDimension * 2L);
        INDArray view = storage.get(
                NDArrayIndex.all(),
                NDArrayIndex.all(),
                NDArrayIndex.interval(0, 2, headDimension * 2L));
        view.assign(Nd4j.create(
                generalValues(
                        step,
                        batch * sequence * headDimension,
                        0.0375f,
                        -0.65f),
                new long[]{batch, sequence, headDimension}));
        assertTrue(view.isView(), "RoPE input must remain a real NDArray view");
        assertEquals(2L, view.stride(2),
                "RoPE feature dimension must have stride two");
        return view;
    }

    private static INDArray rankOneStridedInput(float[] values) {
        INDArray storage = Nd4j.zeros(DataType.FLOAT, values.length * 2L);
        INDArray view = storage.get(
                NDArrayIndex.interval(0, 2, values.length * 2L));
        view.assign(Nd4j.create(values, new long[]{values.length}));
        assertTrue(view.isView(), "Rank-one input must remain a real NDArray view");
        assertEquals(2L, view.stride(0),
                "Rank-one input must have stride two");
        return view;
    }

    private static float[] ropeOracle(
            float[] input,
            int batch,
            int sequence,
            int heads,
            int headDimension,
            int mode,
            int positionOffset,
            int requestedRotaryDimensions,
            double frequencyBase,
            double frequencyScale) {
        int rotaryDimensions = requestedRotaryDimensions > 0
                && requestedRotaryDimensions < headDimension
                ? requestedRotaryDimensions
                : headDimension;
        int half = rotaryDimensions / 2;
        float[] output = input.clone();
        for (int b = 0; b < batch; b++) {
            for (int token = 0; token < sequence; token++) {
                double position = positionOffset + token;
                for (int head = 0; head < heads; head++) {
                    int base = ((b * sequence + token) * heads + head)
                            * headDimension;
                    for (int pair = 0; pair < half; pair++) {
                        double inverseFrequency = frequencyScale
                                / Math.pow(
                                        frequencyBase,
                                        2.0 * pair / rotaryDimensions);
                        double angle = position * inverseFrequency;
                        int first = mode == 1 ? 2 * pair : pair;
                        int second = mode == 1 ? 2 * pair + 1 : pair + half;
                        float firstValue = input[base + first];
                        float secondValue = input[base + second];
                        double cosine = Math.cos(angle);
                        double sine = Math.sin(angle);
                        output[base + first] =
                                (float) (firstValue * cosine - secondValue * sine);
                        output[base + second] =
                                (float) (firstValue * sine + secondValue * cosine);
                    }
                }
            }
        }
        return output;
    }

    private static float[] ropeBackwardOracle(
            float[] gradient,
            int batch,
            int sequence,
            int heads,
            int headDimension,
            int mode,
            int positionOffset,
            int requestedRotaryDimensions,
            double frequencyBase,
            double frequencyScale) {
        int rotaryDimensions = requestedRotaryDimensions > 0
                && requestedRotaryDimensions < headDimension
                ? requestedRotaryDimensions
                : headDimension;
        int half = rotaryDimensions / 2;
        float[] output = gradient.clone();
        for (int b = 0; b < batch; b++) {
            for (int token = 0; token < sequence; token++) {
                double position = positionOffset + token;
                for (int head = 0; head < heads; head++) {
                    int base = ((b * sequence + token) * heads + head)
                            * headDimension;
                    for (int pair = 0; pair < half; pair++) {
                        double inverseFrequency = frequencyScale
                                / Math.pow(
                                        frequencyBase,
                                        2.0 * pair / rotaryDimensions);
                        double angle = position * inverseFrequency;
                        int first = mode == 1 ? 2 * pair : pair;
                        int second = mode == 1 ? 2 * pair + 1 : pair + half;
                        float firstGradient = gradient[base + first];
                        float secondGradient = gradient[base + second];
                        double cosine = Math.cos(angle);
                        double sine = Math.sin(angle);
                        output[base + first] = (float) (
                                firstGradient * cosine
                                        + secondGradient * sine);
                        output[base + second] = (float) (
                                -firstGradient * sine
                                        + secondGradient * cosine);
                    }
                }
            }
        }
        return output;
    }

    private static float[] alibiOracle(
            float[] input,
            int batch,
            int heads,
            int queries,
            int keys) {
        float[] output = input.clone();
        double base = Math.pow(2.0, -8.0 / heads);
        for (int b = 0; b < batch; b++) {
            for (int head = 0; head < heads; head++) {
                double slope = Math.pow(base, head + 1);
                for (int query = 0; query < queries; query++) {
                    for (int key = 0; key < keys; key++) {
                        int index =
                                ((b * heads + head) * queries + query) * keys + key;
                        output[index] = (float) (input[index]
                                - slope * Math.abs(query - key));
                    }
                }
            }
        }
        return output;
    }

    private static float[] visionTokenIds(
            int step, int batch, int sequence, int targetTokenId) {
        float[] tokenIds = new float[batch * sequence];
        for (int b = 0; b < batch; b++) {
            for (int token = 0; token < sequence; token++) {
                boolean target = Math.floorMod(token + b + step, 2) == 0;
                tokenIds[b * sequence + token] =
                        target ? targetTokenId : 10 + b * sequence + token;
            }
        }
        return tokenIds;
    }

    private static float[] visionMergeOracle(
            float[] text,
            float[] vision,
            float[] tokenIds,
            int batch,
            int sequence,
            int hidden,
            int visionTokens,
            int targetTokenId) {
        float[] output = text.clone();
        for (int b = 0; b < batch; b++) {
            int visionIndex = 0;
            for (int token = 0; token < sequence; token++) {
                boolean useVision =
                        (int) tokenIds[b * sequence + token] == targetTokenId
                                && visionIndex < visionTokens;
                if (useVision) {
                    System.arraycopy(
                            vision,
                            (b * visionTokens + visionIndex) * hidden,
                            output,
                            (b * sequence + token) * hidden,
                            hidden);
                    visionIndex++;
                }
            }
        }
        return output;
    }

    private static float[] gatherNdIndices(int step) {
        return new float[]{
                -3.0f,
                Math.floorMod(step, 3),
                Math.floorMod(step + 1, 3),
                7.0f
        };
    }

    private static float[] gatherNdOracle(
            float[] input, float[] indices, int rows, int columns) {
        float[] output = new float[indices.length * columns];
        for (int i = 0; i < indices.length; i++) {
            int row = (int) indices[i];
            if (row < 0 || row >= rows) {
                // ADR 0128 zero-fill: an out-of-range row index contributes zero for the whole
                // row it would have selected, instead of clamping to the nearest valid row.
                continue;
            }
            System.arraycopy(
                    input, row * columns,
                    output, i * columns,
                    columns);
        }
        return output;
    }

    private static float[] embeddingIndices(int step) {
        float[] indices = new float[4];
        for (int i = 0; i < indices.length; i++) {
            indices[i] = Math.floorMod(step + i * 2, 5);
        }
        return indices;
    }

    private static float[] embeddingLookupOracle(
            float[] table,
            float[] indices,
            int rows,
            int height,
            int width) {
        assertEquals(rows * height * width, table.length,
                "Embedding oracle table length");
        int rowWidth = height * width;
        float[] output = new float[indices.length * rowWidth];
        for (int i = 0; i < indices.length; i++) {
            int row = Math.max(0, Math.min(rows - 1, (int) indices[i]));
            System.arraycopy(
                    table, row * rowWidth,
                    output, i * rowWidth,
                    rowWidth);
        }
        return output;
    }

    private static float[] tileOracle(
            float[] input,
            int rows,
            int columns,
            int rowRepetitions,
            int columnRepetitions) {
        int outputRows = rows * rowRepetitions;
        int outputColumns = columns * columnRepetitions;
        float[] output = new float[outputRows * outputColumns];
        for (int row = 0; row < outputRows; row++) {
            for (int column = 0; column < outputColumns; column++) {
                output[row * outputColumns + column] =
                        input[(row % rows) * columns + column % columns];
            }
        }
        return output;
    }

    private static float[] repeatOracle(
            float[] input, int rows, int columns, int[] repetitions) {
        int outputColumns = 0;
        for (int repetition : repetitions) {
            outputColumns += repetition;
        }
        float[] output = new float[rows * outputColumns];
        for (int row = 0; row < rows; row++) {
            int outputColumn = 0;
            for (int column = 0; column < columns; column++) {
                for (int copy = 0; copy < repetitions[column]; copy++) {
                    output[row * outputColumns + outputColumn++] =
                            input[row * columns + column];
                }
            }
        }
        return output;
    }

    private static float[] reverseRankThreeOracle(
            float[] input, int first, int second, int third) {
        float[] output = new float[input.length];
        for (int i = 0; i < first; i++) {
            for (int j = 0; j < second; j++) {
                for (int k = 0; k < third; k++) {
                    int outputIndex = (i * second + j) * third + k;
                    int inputIndex =
                            (((first - 1 - i) * second + j) * third)
                                    + (third - 1 - k);
                    output[outputIndex] = input[inputIndex];
                }
            }
        }
        return output;
    }

    private static float[] rollLinearShift(int step) {
        switch (Math.floorMod(step, 3)) {
            case 0:
                return new float[]{-2.0f};
            case 1:
                return new float[]{1.0f};
            default:
                return new float[]{7.0f};
        }
    }

    private static float[] rollAxisShifts(int step) {
        switch (Math.floorMod(step, 3)) {
            case 0:
                return new float[]{1.0f, -1.0f, 2.0f};
            case 1:
                return new float[]{-2.0f, 1.0f, 3.0f};
            default:
                return new float[]{3.0f, -4.0f, -1.0f};
        }
    }

    private static float[] rollAxes(int step) {
        switch (Math.floorMod(step, 3)) {
            case 0:
                return new float[]{0.0f, 2.0f, 0.0f};
            case 1:
                return new float[]{1.0f, -1.0f, 1.0f};
            default:
                return new float[]{-3.0f, 0.0f, 2.0f};
        }
    }

    private static float[] rollLinearOracle(float[] input, int shift) {
        float[] output = new float[input.length];
        int normalizedShift = Math.floorMod(shift, input.length);
        for (int outputIndex = 0; outputIndex < input.length; outputIndex++) {
            output[outputIndex] =
                    input[Math.floorMod(outputIndex - normalizedShift,
                            input.length)];
        }
        return output;
    }

    private static float[] rollRankThreeOracle(
            float[] input,
            int first,
            int second,
            int third,
            float[] shifts,
            float[] axes) {
        assertEquals(first * second * third, input.length,
                "Roll oracle input length");
        assertEquals(shifts.length, axes.length,
                "Roll oracle shift/axis count");
        int[] dimensions = {first, second, third};
        float[] output = new float[input.length];
        for (int i = 0; i < first; i++) {
            for (int j = 0; j < second; j++) {
                for (int k = 0; k < third; k++) {
                    int[] source = {i, j, k};
                    for (int control = 0; control < shifts.length; control++) {
                        int axis = (int) axes[control];
                        if (axis < 0) axis += dimensions.length;
                        int dimension = dimensions[axis];
                        source[axis] = Math.floorMod(
                                source[axis] -
                                        Math.floorMod((int) shifts[control],
                                                dimension),
                                dimension);
                    }
                    int outputIndex = (i * second + j) * third + k;
                    int inputIndex =
                            (source[0] * second + source[1]) * third +
                                    source[2];
                    output[outputIndex] = input[inputIndex];
                }
            }
        }
        return output;
    }

    private static float[] sliceOracle(
            float[] input,
            int inputRows,
            int inputColumns,
            int beginRow,
            int beginColumn,
            int outputRows,
            int outputColumns) {
        assertEquals(inputRows * inputColumns, input.length,
                "Slice oracle input length");
        float[] output = new float[outputRows * outputColumns];
        for (int row = 0; row < outputRows; row++) {
            for (int column = 0; column < outputColumns; column++) {
                output[row * outputColumns + column] =
                        input[(beginRow + row) * inputColumns
                                + beginColumn + column];
            }
        }
        return output;
    }

    private static float[] stridedSliceOracle(
            float[] input, int batches, int rows, int columns) {
        assertEquals(batches * rows * columns, input.length,
                "Strided-slice oracle input length");
        float[] output = new float[batches * 2 * 2];
        for (int batch = 0; batch < batches; batch++) {
            for (int outputRow = 0; outputRow < 2; outputRow++) {
                for (int outputColumn = 0; outputColumn < 2; outputColumn++) {
                    int inputRow = 1 + outputRow * 2;
                    int inputColumn = outputColumn * 2;
                    output[(batch * 2 + outputRow) * 2 + outputColumn] =
                            input[(batch * rows + inputRow) * columns
                                    + inputColumn];
                }
            }
        }
        return output;
    }

    private static float[] stackAxisOneOracle(
            float[][] inputs, int rows, int columns) {
        float[] output = new float[rows * inputs.length * columns];
        for (int row = 0; row < rows; row++) {
            for (int input = 0; input < inputs.length; input++) {
                for (int column = 0; column < columns; column++) {
                    output[(row * inputs.length + input) * columns + column] =
                            inputs[input][row * columns + column];
                }
            }
        }
        return output;
    }

    private static float[] windowPartitionOracle(
            float[] input,
            int batch,
            int height,
            int width,
            int channels,
            int window) {
        int heightBlocks = height / window;
        int widthBlocks = width / window;
        float[] output = new float[input.length];
        for (int b = 0; b < batch; b++) {
            for (int hb = 0; hb < heightBlocks; hb++) {
                for (int wb = 0; wb < widthBlocks; wb++) {
                    int flatWindow = (b * heightBlocks + hb) * widthBlocks + wb;
                    for (int localHeight = 0; localHeight < window; localHeight++) {
                        for (int localWidth = 0; localWidth < window; localWidth++) {
                            for (int channel = 0; channel < channels; channel++) {
                                int inputIndex =
                                        (((b * height + hb * window + localHeight)
                                                * width + wb * window + localWidth)
                                                * channels + channel);
                                int outputIndex =
                                        (((flatWindow * window + localHeight)
                                                * window + localWidth)
                                                * channels + channel);
                                output[outputIndex] = input[inputIndex];
                            }
                        }
                    }
                }
            }
        }
        return output;
    }

    private static float[] windowUnpartitionOracle(
            float[] input,
            int batch,
            int height,
            int width,
            int channels,
            int window) {
        int heightBlocks = height / window;
        int widthBlocks = width / window;
        float[] output = new float[input.length];
        for (int b = 0; b < batch; b++) {
            for (int row = 0; row < height; row++) {
                for (int column = 0; column < width; column++) {
                    int flatWindow =
                            (b * heightBlocks + row / window) * widthBlocks
                                    + column / window;
                    for (int channel = 0; channel < channels; channel++) {
                        int inputIndex =
                                (((flatWindow * window + row % window)
                                        * window + column % window)
                                        * channels + channel);
                        int outputIndex =
                                (((b * height + row) * width + column)
                                        * channels + channel);
                        output[outputIndex] = input[inputIndex];
                    }
                }
            }
        }
        return output;
    }

    private static float[] rmsNormOracle(
            float[] input,
            float[] gamma,
            int rows,
            int hidden,
            double epsilon) {
        float[] output = new float[rows * hidden];
        for (int row = 0; row < rows; row++) {
            double sumSquares = 0.0;
            int rowOffset = row * hidden;
            for (int column = 0; column < hidden; column++) {
                double value = input[rowOffset + column];
                sumSquares += value * value;
            }
            double inverseRootMeanSquare =
                    1.0 / Math.sqrt(sumSquares / hidden + epsilon);
            for (int column = 0; column < hidden; column++) {
                output[rowOffset + column] = (float) (
                        input[rowOffset + column]
                                * inverseRootMeanSquare
                                * gamma[column]);
            }
        }
        return output;
    }

    private static float[] skipRmsNormOracle(
            float[] input,
            float[] skip,
            float[] gamma,
            int rows,
            int hidden,
            double epsilon) {
        float[] residual = new float[rows * hidden];
        for (int index = 0; index < residual.length; index++) {
            residual[index] = input[index] + skip[index];
        }
        return rmsNormOracle(residual, gamma, rows, hidden, epsilon);
    }

    private static float[] rmsNormLinearOracle(
            float[] input,
            float[] gamma,
            float[] weight,
            int rows,
            int hidden,
            int projected,
            double epsilon) {
        float[] normalized = rmsNormOracle(input, gamma, rows, hidden, epsilon);
        return matrixProjectionOracle(normalized, weight, rows, hidden, projected);
    }

    private static float[] matrixProjectionOracle(
            float[] input,
            float[] weight,
            int rows,
            int hidden,
            int projected) {
        float[] output = new float[rows * projected];
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < projected; column++) {
                double sum = 0.0;
                for (int inner = 0; inner < hidden; inner++) {
                    sum += input[row * hidden + inner]
                            * weight[inner * projected + column];
                }
                output[row * projected + column] = (float) sum;
            }
        }
        return output;
    }

    private static float[] fusedGemmSwiGluOracle(
            float[] input,
            float[] gateWeight,
            float[] upWeight,
            int rows,
            int hidden,
            int projected) {
        float[] output = new float[rows * projected];
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < projected; column++) {
                double gate = 0.0;
                double up = 0.0;
                for (int inner = 0; inner < hidden; inner++) {
                    double value = input[row * hidden + inner];
                    gate += value * gateWeight[inner * projected + column];
                    up += value * upWeight[inner * projected + column];
                }
                double swish = gate / (1.0 + Math.exp(-gate));
                output[row * projected + column] = (float) (swish * up);
            }
        }
        return output;
    }

    private static float[] fusedRmsNormSwiGluOracle(
            float[] input,
            float[] gamma,
            float[] gateWeight,
            float[] upWeight,
            int rows,
            int hidden,
            int projected,
            double epsilon) {
        float[] normalized = rmsNormOracle(input, gamma, rows, hidden, epsilon);
        return fusedGemmSwiGluOracle(
                normalized, gateWeight, upWeight, rows, hidden, projected);
    }

    private static float[] rotaryCacheValues(
            int step, int length, boolean cosine) {
        float[] values = new float[length];
        for (int index = 0; index < length; index++) {
            double angle = 0.09 * (step + index + 1);
            values[index] = (float) (cosine ? Math.cos(angle) : Math.sin(angle));
        }
        return values;
    }

    private static float[] cachedRopeOracle(
            float[] input,
            float[] cosine,
            float[] sine,
            int batch,
            int sequence,
            int heads,
            int headDimension) {
        int pairs = headDimension / 2;
        float[] output = new float[input.length];
        for (int batchIndex = 0; batchIndex < batch; batchIndex++) {
            for (int sequenceIndex = 0;
                    sequenceIndex < sequence;
                    sequenceIndex++) {
                for (int head = 0; head < heads; head++) {
                    int vectorOffset =
                            ((batchIndex * sequence + sequenceIndex) * heads + head)
                                    * headDimension;
                    int cacheOffset = sequenceIndex * pairs;
                    for (int pair = 0; pair < pairs; pair++) {
                        int valueOffset = vectorOffset + pair * 2;
                        double even = input[valueOffset];
                        double odd = input[valueOffset + 1];
                        double cos = cosine[cacheOffset + pair];
                        double sin = sine[cacheOffset + pair];
                        output[valueOffset] = (float) (even * cos - odd * sin);
                        output[valueOffset + 1] = (float) (even * sin + odd * cos);
                    }
                }
            }
        }
        return output;
    }

    private static float[] dotProductAttentionOracle(
            float[] query,
            float[] key,
            float[] value,
            int batch,
            int queryFeatures,
            int querySteps,
            int keySteps,
            int valueFeatures,
            boolean normalize) {
        float[] output = new float[batch * valueFeatures * querySteps];
        double[] scores = new double[keySteps];
        double scale = normalize ? 1.0 / Math.sqrt(queryFeatures) : 1.0;
        for (int batchIndex = 0; batchIndex < batch; batchIndex++) {
            for (int queryStep = 0; queryStep < querySteps; queryStep++) {
                double maximum = Double.NEGATIVE_INFINITY;
                for (int keyStep = 0; keyStep < keySteps; keyStep++) {
                    double score = 0.0;
                    for (int feature = 0; feature < queryFeatures; feature++) {
                        int queryOffset =
                                (batchIndex * queryFeatures + feature) * querySteps
                                        + queryStep;
                        int keyOffset =
                                (batchIndex * queryFeatures + feature) * keySteps
                                        + keyStep;
                        score += query[queryOffset] * key[keyOffset];
                    }
                    scores[keyStep] = score * scale;
                    maximum = Math.max(maximum, scores[keyStep]);
                }

                double denominator = 0.0;
                for (int keyStep = 0; keyStep < keySteps; keyStep++) {
                    scores[keyStep] = Math.exp(scores[keyStep] - maximum);
                    denominator += scores[keyStep];
                }

                for (int valueFeature = 0;
                        valueFeature < valueFeatures;
                        valueFeature++) {
                    double sum = 0.0;
                    for (int keyStep = 0; keyStep < keySteps; keyStep++) {
                        int valueOffset =
                                (batchIndex * valueFeatures + valueFeature) * keySteps
                                        + keyStep;
                        sum += scores[keyStep] / denominator * value[valueOffset];
                    }
                    int outputOffset =
                            (batchIndex * valueFeatures + valueFeature) * querySteps
                                    + queryStep;
                    output[outputOffset] = (float) sum;
                }
            }
        }
        return output;
    }

    private static float[] layerNormOracle(
            float[] input,
            float[] gain,
            float[] bias,
            int rows,
            int width,
            double epsilon) {
        float[] output = new float[rows * width];
        for (int row = 0; row < rows; row++) {
            int rowOffset = row * width;
            double mean = 0.0;
            for (int column = 0; column < width; column++) {
                mean += input[rowOffset + column];
            }
            mean /= width;

            double variance = 0.0;
            for (int column = 0; column < width; column++) {
                double centered = input[rowOffset + column] - mean;
                variance += centered * centered;
            }
            variance /= width;
            double inverseStandardDeviation = 1.0 / Math.sqrt(variance + epsilon);
            for (int column = 0; column < width; column++) {
                output[rowOffset + column] = (float) (
                        (input[rowOffset + column] - mean)
                                        * inverseStandardDeviation
                                        * gain[column]
                                + bias[column]);
            }
        }
        return output;
    }

    private static float[] gatherAxisZeroOracle(
            float[] input,
            int[] indices,
            int inputRows,
            int width) {
        float[] output = new float[indices.length * width];
        for (int outputRow = 0; outputRow < indices.length; outputRow++) {
            int inputRow = indices[outputRow];
            if (inputRow < 0) {
                inputRow += inputRows;
            }
            System.arraycopy(
                    input,
                    inputRow * width,
                    output,
                    outputRow * width,
                    width);
        }
        return output;
    }

    private static float[] concatAxisOneOracle(
            float[] left,
            float[] right,
            int rows,
            int leftWidth,
            int rightWidth) {
        int outputWidth = leftWidth + rightWidth;
        float[] output = new float[rows * outputWidth];
        for (int row = 0; row < rows; row++) {
            System.arraycopy(
                    left,
                    row * leftWidth,
                    output,
                    row * outputWidth,
                    leftWidth);
            System.arraycopy(
                    right,
                    row * rightWidth,
                    output,
                    row * outputWidth + leftWidth,
                    rightWidth);
        }
        return output;
    }

    private static float[] permuteOracle(
            float[] input, long[] inputShape, int[] permutation) {
        int rank = inputShape.length;
        long[] outputShape = new long[rank];
        for (int outputAxis = 0; outputAxis < rank; outputAxis++) {
            outputShape[outputAxis] = inputShape[permutation[outputAxis]];
        }

        float[] output = new float[input.length];
        long[] outputCoordinates = new long[rank];
        long[] inputCoordinates = new long[rank];
        for (int outputIndex = 0; outputIndex < output.length; outputIndex++) {
            long remainder = outputIndex;
            for (int axis = rank - 1; axis >= 0; axis--) {
                outputCoordinates[axis] = remainder % outputShape[axis];
                remainder /= outputShape[axis];
            }
            for (int outputAxis = 0; outputAxis < rank; outputAxis++) {
                inputCoordinates[permutation[outputAxis]] =
                        outputCoordinates[outputAxis];
            }

            long inputIndex = 0;
            for (int axis = 0; axis < rank; axis++) {
                inputIndex = inputIndex * inputShape[axis] + inputCoordinates[axis];
            }
            output[outputIndex] = input[(int) inputIndex];
        }
        return output;
    }

    @FunctionalInterface
    private interface GraphBuilder {
        SDVariable build(SameDiff sameDiff, Map<String, SDVariable> variables);
    }

    @FunctionalInterface
    private interface MultiOutputGraphBuilder {
        SDVariable[] build(
                SameDiff sameDiff, Map<String, SDVariable> variables);
    }

    private static final class OutputSpec {
        private final DataType dataType;
        private final long[] shape;
        private final IntFunction<float[]> oracle;
        private final float absoluteTolerance;
        private final float relativeTolerance;

        private OutputSpec(
                DataType dataType,
                long[] shape,
                IntFunction<float[]> oracle,
                float absoluteTolerance,
                float relativeTolerance) {
            this.dataType = dataType;
            this.shape = shape;
            this.oracle = oracle;
            this.absoluteTolerance = absoluteTolerance;
            this.relativeTolerance = relativeTolerance;
        }
    }

    /**
     * INT32 regression lock for the integer-domain binary ops
     * whose former Vulkan recipe arms are gone: each op's KernelSpec
     * row proves {@code kernelspec::isKexprCoveredRow} ({@code row->hasBody &&
     * row->indexSpaceInput < 0 && isPerElementCategory(row->category)}) --
     * the same canonical op names {@link #cataloguedBinaryEmittersCreateSinglePipelinesAndReplay}
     * already exercises in FLOAT above, rerun here on INT32 inputs so the
     * integer-dtype path is proven to come from the row, not from the
     * removed {@code emitIntegerBinary} fallback that unconditionally returned an empty value.
     *
     * <p>Extended with every other cluster that
     * {@code binaryCallbackFor}/{@code emitIntegerBinary}'s retirement, the
     * {@code vulkanLegacySemanticRecipe} deletion, and the
     * {@code computeOptimizerUpdaterCoefficients} -&gt;
     * {@code OptimizerUpdaterContract.h:49} consolidation left needing a direct
     * regression lock: INT32-&gt;BOOL comparisons (equals/not_equals/less/greater/
     * less_equal/greater_equal), BOOL boolean_and/or/xor on real boolean storage,
     * the four bit-shift broadcasts (shift_bits/rshift_bits/cyclic_shift_bits/
     * cyclic_rshift_bits), the legacy REDUCE3 EqualsWithEps path (which runs
     * outside SameDiff graph dispatch entirely), the SGD/AdaGrad updater rows,
     * and the standalone zeta op (polygamma's own two-stage coverage lives in
     * {@link #polygammaReplaysChangedOrdersThroughTwoRealStages()} below and is
     * cross-referenced rather than duplicated here).
     */
    @Test
    @DisplayName("integer binary recipes: KernelSpec row covers the retired emitIntegerBinary arms")
    void integerBinaryRecipeRetirementRowParity() {
        final long[] shape = {3, 5};
        final int length = 15;
        final IntFunction<float[]> leftValues = step -> {
            float[] values = new float[length];
            for (int i = 0; i < length; i++) {
                values[i] = (float) (((i + step) % 11) - 5);
            }
            return values;
        };
        final IntFunction<float[]> rightValues = step -> {
            float[] values = new float[length];
            for (int i = 0; i < length; i++) {
                values[i] = (float) (1 + ((i * 3 + step) % 6));
            }
            return values;
        };
        final List<InputSpec> intInputs = List.of(
                new InputSpec("left", DataType.INT32, shape, leftValues),
                new InputSpec("right", DataType.INT32, shape, rightValues));
        final List<BinaryForwardSpec> intSpecs = List.of(
                new BinaryForwardSpec("add", (left, right) -> left + right),
                new BinaryForwardSpec("subtract", (left, right) -> left - right),
                new BinaryForwardSpec("multiply", (left, right) -> left * right),
                new BinaryForwardSpec("minimum", Math::min),
                new BinaryForwardSpec("maximum", Math::max));
        for (BinaryForwardSpec spec : intSpecs) {
            final String expectedPlanOpName = "minimum".equals(spec.opName) ? "min_pairwise"
                    : "maximum".equals(spec.opName) ? "max_pairwise" : spec.opName;
            runStrictSingleDispatch(
                    spec.opName + " INT32 regression lock",
                    expectedPlanOpName,
                    intInputs,
                    (sd, variables) -> createCanonicalBinaryOp(
                            spec.opName, sd,
                            variables.get("left"),
                            variables.get("right")).outputVariable(),
                    step -> pairwiseOracle(
                            leftValues.apply(step),
                            rightValues.apply(step),
                            spec.function),
                    DataType.INT32,
                    shape,
                    0.0f,
                    0.0f);
        }

        // EQUAL/NOT_EQUAL/LESS/GREATER/LESS_EQUAL/GREATER_EQUAL: same
        // binaryCallbackFor retirement, now asserting BOOL output on the INT32
        // generators above (isKexprCoveredRow admits every BOOL-output comparison
        // row domain-agnostically, same as the arithmetic ops looped above).
        {
            final List<BinaryForwardSpec> comparisonSpecs = List.of(
                    new BinaryForwardSpec("equals", (left, right) -> left == right ? 1.0 : 0.0),
                    new BinaryForwardSpec("not_equals", (left, right) -> left != right ? 1.0 : 0.0),
                    new BinaryForwardSpec("less", (left, right) -> left < right ? 1.0 : 0.0),
                    new BinaryForwardSpec("greater", (left, right) -> left > right ? 1.0 : 0.0),
                    new BinaryForwardSpec("less_equal", (left, right) -> left <= right ? 1.0 : 0.0),
                    new BinaryForwardSpec("greater_equal", (left, right) -> left >= right ? 1.0 : 0.0));
            for (BinaryForwardSpec spec : comparisonSpecs) {
                runStrictSingleDispatch(
                        spec.opName + " INT32->BOOL regression lock",
                        spec.opName,
                        intInputs,
                        (sd, variables) -> createCanonicalBinaryOp(
                                spec.opName, sd,
                                variables.get("left"),
                                variables.get("right")).outputVariable(),
                        step -> pairwiseOracle(
                                leftValues.apply(step),
                                rightValues.apply(step),
                                spec.function),
                        DataType.BOOL,
                        shape,
                        0.0f,
                        0.0f);
            }
        }

        // BOOLEAN_AND/BOOLEAN_OR/BOOLEAN_XOR (broadcastable.h: inputs ANY, output
        // forced BOOL) on real BOOL-dtype tensors, not comparison outputs, so the
        // row is proven for raw boolean storage rather than only downstream of a
        // comparison/cast.
        {
            final IntFunction<float[]> aBits = step -> {
                float[] values = new float[length];
                for (int i = 0; i < length; i++) {
                    values[i] = (float) ((i + step) % 2);
                }
                return values;
            };
            final IntFunction<float[]> bBits = step -> {
                float[] values = new float[length];
                for (int i = 0; i < length; i++) {
                    values[i] = (float) ((i / 3 + step) % 2);
                }
                return values;
            };
            final List<InputSpec> boolInputs = List.of(
                    new InputSpec("a", DataType.BOOL, shape, aBits),
                    new InputSpec("b", DataType.BOOL, shape, bBits));
            final List<BinaryForwardSpec> booleanSpecs = List.of(
                    new BinaryForwardSpec("boolean_and", (left, right) -> (left != 0 && right != 0) ? 1.0 : 0.0),
                    new BinaryForwardSpec("boolean_or", (left, right) -> (left != 0 || right != 0) ? 1.0 : 0.0),
                    new BinaryForwardSpec("boolean_xor", (left, right) -> ((left != 0) ^ (right != 0)) ? 1.0 : 0.0));
            for (BinaryForwardSpec spec : booleanSpecs) {
                runStrictSingleDispatch(
                        spec.opName + " BOOL regression lock",
                        spec.opName,
                        boolInputs,
                        (sd, variables) -> createCanonicalBinaryOp(
                                spec.opName, sd,
                                variables.get("a"),
                                variables.get("b")).outputVariable(),
                        step -> pairwiseOracle(aBits.apply(step), bBits.apply(step), spec.function),
                        DataType.BOOL,
                        shape,
                        0.0f,
                        0.0f);
            }
        }

        // SHIFT_LEFT/SHIFT_RIGHT/CYCLIC_SHIFT_LEFT/CYCLIC_SHIFT_RIGHT: true-broadcast
        // INT ops (bitwise/shift.cpp, bitwise/cyclic_shift.cpp --
        // BroadcastIntOpsTuple ShiftLeft/ShiftRight/CyclicShiftLeft/
        // CyclicShiftRight), another binaryCallbackFor-retired cluster. Base
        // values stay non-negative and shift counts stay in [1,3] so neither the
        // plain nor the cyclic form (whose native formula is
        // `x << s | x >> (width - s)`) depends on shift-by->=width or
        // negative-operand corners that C++/GLSL leave implementation-defined --
        // the point here is proving row dispatch, not auditing UB corners.
        {
            final int bitWidth = 32;
            final IntFunction<float[]> shiftBase = step -> {
                float[] values = new float[length];
                for (int i = 0; i < length; i++) {
                    values[i] = (float) ((i * 13 + step * 7) % 1000);
                }
                return values;
            };
            final IntFunction<float[]> shiftAmount = step -> {
                float[] values = new float[length];
                for (int i = 0; i < length; i++) {
                    values[i] = (float) (1 + ((i + step) % 3));
                }
                return values;
            };
            final List<InputSpec> shiftInputs = List.of(
                    new InputSpec("base", DataType.INT32, shape, shiftBase),
                    new InputSpec("amount", DataType.INT32, shape, shiftAmount));
            final List<BinaryForwardSpec> shiftSpecs = List.of(
                    new BinaryForwardSpec("shift_bits",
                            (base, amount) -> (double) (((int) base) << ((int) amount))),
                    new BinaryForwardSpec("rshift_bits",
                            (base, amount) -> (double) (((int) base) >> ((int) amount))),
                    new BinaryForwardSpec("cyclic_shift_bits", (base, amount) -> {
                        int x = (int) base;
                        int s = (int) amount;
                        return (double) ((x << s) | (x >> (bitWidth - s)));
                    }),
                    new BinaryForwardSpec("cyclic_rshift_bits", (base, amount) -> {
                        int x = (int) base;
                        int s = (int) amount;
                        return (double) ((x >> s) | (x << (bitWidth - s)));
                    }));
            for (BinaryForwardSpec spec : shiftSpecs) {
                runStrictSingleDispatch(
                        spec.opName + " INT32 regression lock",
                        spec.opName,
                        shiftInputs,
                        (sd, variables) -> createCanonicalBinaryOp(
                                spec.opName, sd,
                                variables.get("base"),
                                variables.get("amount")).outputVariable(),
                        step -> pairwiseOracle(
                                shiftBase.apply(step),
                                shiftAmount.apply(step),
                                spec.function),
                        DataType.INT32,
                        shape,
                        0.0f,
                        0.0f);
            }
        }

        // EqualsWithEps is a legacy REDUCE3 scalar op (ops.h:608,
        // DECLARE_BOOLEAN_OP_WITH_TYPE_SAFETY), not a SameDiff graph op -- it runs
        // through NativeOpExecutioner::execReduce3Scalar / the Vulkan
        // VulkanLegacyExecutor consumer directly from INDArray.equalsWithEps(), so
        // it cannot go through runStrictSingleDispatch's graph-dispatch harness.
        // Proven here as a direct call on the activated Vulkan device instead.
        {
            activateSelectedDevice();
            INDArray base = Nd4j.create(new float[]{1.0f, 2.0f, 3.0f, 4.0f}, new long[]{2, 2}, DataType.FLOAT);
            INDArray withinEps = Nd4j.create(
                    new float[]{1.0f + 5e-5f, 2.0f - 5e-5f, 3.0f, 4.0f}, new long[]{2, 2}, DataType.FLOAT);
            INDArray outsideEps = Nd4j.create(
                    new float[]{1.0f, 2.0f, 3.0f, 4.5f}, new long[]{2, 2}, DataType.FLOAT);
            assertTrue(base.equalsWithEps(withinEps, 1e-3),
                    "EqualsWithEps: within-epsilon arrays must match");
            assertFalse(base.equalsWithEps(outsideEps, 1e-3),
                    "EqualsWithEps: outside-epsilon arrays must not match");
        }

        // Updater rows: VulkanSegmentRecorder.cpp's computeOptimizerUpdaterCoefficients
        // duplicate was retired in favor of the shared
        // kernelspec::OptimizerUpdaterContract.h:49 describeOptimizerUpdater().
        // SGD (operands=1,tArgs=1) locks the single-state arm; ADA_GRAD
        // (operands=2,tArgs=2) locks the two-input/two-output arm so both ends of
        // the contract's operand-count spread are covered.
        {
            final long[] updaterShape = {2, 3};
            final int updaterLength = 6;
            final double learningRate = 0.05;
            final IntFunction<float[]> gradientValues = step -> {
                float[] values = new float[updaterLength];
                for (int i = 0; i < updaterLength; i++) {
                    values[i] = (float) (((i + step) % 9) - 4) * 0.1f;
                }
                return values;
            };
            runStrictSingleDispatch(
                    "sgd_updater regression lock",
                    "sgd_updater",
                    List.of(new InputSpec("gradient", updaterShape, gradientValues)),
                    (sd, variables) -> new SgdUpdater(sd, variables.get("gradient"), learningRate).outputVariable(),
                    step -> {
                        float[] gradient = gradientValues.apply(step);
                        float[] expected = new float[gradient.length];
                        for (int i = 0; i < gradient.length; i++) {
                            expected[i] = (float) (gradient[i] * learningRate);
                        }
                        return expected;
                    },
                    ABS_TOL,
                    REL_TOL);

            final double epsilon = 1e-6;
            final IntFunction<float[]> initStateValues = step -> {
                float[] values = new float[updaterLength];
                for (int i = 0; i < updaterLength; i++) {
                    values[i] = (float) (((i * 3 + step) % 5)) * 0.2f;
                }
                return values;
            };
            final List<InputSpec> adaGradInputs = List.of(
                    new InputSpec("gradient", updaterShape, gradientValues),
                    new InputSpec("initState", updaterShape, initStateValues));
            for (int outputIndex = 0; outputIndex < 2; outputIndex++) {
                final int observed = outputIndex;
                runStrictSingleDispatch(
                        "ada_grad_updater observe " + (observed == 0 ? "update" : "stateH"),
                        "ada_grad_updater",
                        adaGradInputs,
                        (sd, variables) -> {
                            DynamicCustomOp op = new AdaGradUpdater(sd,
                                    variables.get("gradient"), variables.get("initState"), learningRate, epsilon);
                            return op.outputVariables()[observed];
                        },
                        step -> {
                            float[] gradient = gradientValues.apply(step);
                            float[] initState = initStateValues.apply(step);
                            float[] expected = new float[gradient.length];
                            for (int i = 0; i < gradient.length; i++) {
                                double stateH = initState[i] + (double) gradient[i] * gradient[i];
                                expected[i] = observed == 0
                                        ? (float) ((learningRate * gradient[i]) / (Math.sqrt(stateH) + epsilon))
                                        : (float) stateH;
                            }
                            return expected;
                        },
                        ABS_TOL,
                        REL_TOL);
            }
        }

        // ZETA: the standalone Hurwitz zeta op (parity_ops.h:566,
        // DECLARE_CONFIGURABLE_OP(zeta, 2, 1, ...), x REQUIRE'd > 1) composes
        // through composeZeta (KernelExprMath.cpp) -- the same primitive
        // polygammaReplaysChangedOrdersThroughTwoRealStages already exercises
        // indirectly via polygamma(n,1) = (-1)^(n+1) n! zeta(n+1) for n=1..3.
        // Locked directly here on the op itself, q=1 (the Riemann-zeta
        // specialization), at x=2,3,4 against their closed forms.
        {
            final float[] zetaX = {2.0f, 3.0f, 4.0f};
            final float[] zetaQ = {1.0f, 1.0f, 1.0f};
            final float[] zetaExpected = {
                    (float) (Math.PI * Math.PI / 6.0),
                    1.2020569031595942854f,
                    (float) (Math.pow(Math.PI, 4) / 90.0)};
            runStrictSingleDispatch(
                    "zeta(x,1) Riemann-zeta regression lock",
                    "zeta",
                    List.of(new InputSpec("x", new long[]{3}, step -> zetaX),
                            new InputSpec("q", new long[]{3}, step -> zetaQ)),
                    (sd, variables) -> new Zeta(sd, variables.get("x"), variables.get("q")).outputVariable(),
                    step -> zetaExpected,
                    ABS_TOL,
                    REL_TOL);
        }
    }

    private static final class UnaryForwardSpec {
        private final String opName;
        private final double[] tArguments;
        private final DoubleUnaryOperator function;

        private UnaryForwardSpec(
                String opName,
                double[] tArguments,
                DoubleUnaryOperator function) {
            this.opName = opName;
            this.tArguments = tArguments;
            this.function = function;
        }
    }

    private static final class BinaryForwardSpec {
        private final String opName;
        private final DoubleBinaryOperator function;

        private BinaryForwardSpec(
                String opName, DoubleBinaryOperator function) {
            this.opName = opName;
            this.function = function;
        }
    }

    private static final class ActivationBackwardSpec {
        private final String opName;
        private final double[] tArguments;
        private final DoubleUnaryOperator derivative;

        private ActivationBackwardSpec(
                String opName,
                double[] tArguments,
                DoubleUnaryOperator derivative) {
            this.opName = opName;
            this.tArguments = tArguments;
            this.derivative = derivative;
        }
    }

    private static final class InputSpec {
        private final String name;
        private final DataType dataType;
        private final long[] shape;
        private final IntFunction<float[]> values;
        private final IntFunction<INDArray> arrays;

        private InputSpec(
                String name, long[] shape, IntFunction<float[]> values) {
            this(name, DataType.FLOAT, shape, values);
        }

        private InputSpec(
                String name,
                DataType dataType,
                long[] shape,
                IntFunction<float[]> values) {
            this.name = name;
            this.dataType = dataType;
            this.shape = shape;
            this.values = values;
            this.arrays = null;
        }

        private InputSpec(
                String name,
                DataType dataType,
                long[] shape,
                IntFunction<INDArray> arrays,
                boolean preserveLayout) {
            assertTrue(preserveLayout,
                    "Layout-preserving InputSpec constructor requires preserveLayout=true");
            this.name = name;
            this.dataType = dataType;
            this.shape = shape;
            this.values = null;
            this.arrays = arrays;
        }

        private INDArray arrayAt(int step) {
            INDArray result = arrays == null
                    ? Nd4j.create(values.apply(step), shape, dataType)
                    : arrays.apply(step);
            assertEquals(dataType, result.dataType(),
                    name + ": generated input dtype");
            assertArrayEquals(shape, result.shape(),
                    name + ": generated input shape");
            return result;
        }
    }

    /**
     * Canonical forward-activation dispatch for {@link #forwardActivationEmittersCreateSinglePipelinesAndReplay}-style
     * UnaryForwardSpec loops. Every branch is a real op-codegen-backed class.
     */
    private static DifferentialFunction createCanonicalUnaryOp(
            String opName, double[] tArguments, SameDiff sd, SDVariable x) {
        switch (opName) {
            case "silu": return new SiLU(sd, x);
            case "fused_gelu": return new FusedGELU(sd, x);
            case "tanh": return new Tanh(sd, x);
            case "sigmoid": return new Sigmoid(sd, x);
            case "relu": return new RectifiedLinear(sd, x, tArguments[0]);
            case "square": return new Square(sd, x);
            case "squared_relu": return new SquaredReLU(sd, x);
            case "hardsigmoid": return new HardSigmoid(sd, x);
            case "hardtanh": return new HardTanh(sd, x);
            case "relu6": return new Relu6(sd, x, tArguments[0]);
            case "lrelu": return new LRelu(sd, x, tArguments[0]);
            case "elu": return new ELU(sd, x, tArguments[0]);
            case "selu": return new SELU(sd, x);
            case "softsign": return new SoftSign(sd, x);
            case "ClipByValue": return new ClipByValue(sd, x, tArguments[0], tArguments[1]);
            case "thresholdedrelu": return new ThresholdRelu(sd, x, tArguments[0]);
            default: throw new IllegalArgumentException("Unknown canonical unary op: " + opName);
        }
    }

    /** Canonical backward-activation dispatch for ActivationBackwardSpec loops. */
    private static DifferentialFunction createCanonicalActivationBackwardOp(
            String opName, double[] tArguments, SameDiff sd, SDVariable x, SDVariable gradient) {
        switch (opName) {
            case "relu_bp": return new RectifiedLinearDerivative(sd, x, gradient);
            case "relu6_bp": return new Relu6Derivative(sd, x, gradient, tArguments.length != 0 ? tArguments[0] : 0.0);
            case "thresholdedrelu_bp": return new ThresholdReluBp(sd, x, gradient, tArguments[0]);
            case "sigmoid_bp": return new SigmoidDerivative(sd, x, gradient);
            case "tanh_bp": return new TanhDerivative(sd, x, gradient);
            case "elu_bp": return new EluBp(sd, x, gradient, tArguments[0]);
            case "selu_bp": return new SeluBp(sd, x, gradient);
            case "lrelu_bp": return new LeakyReLUBp(sd, x, gradient, tArguments[0]);
            case "softplus_bp": return new SoftPlusBp(sd, x, gradient);
            case "softsign_bp": return new SoftSignBp(sd, x, gradient);
            case "hardsigmoid_bp": return new HardSigmoidBp(sd, x, gradient);
            case "hardtanh_bp": return new HardTanhBp(sd, x, gradient);
            case "silu_bp": return new SiLUBp(sd, x, gradient);
            case "fused_gelu_bp": return new FusedGELUBp(sd, x, gradient);
            case "squared_relu_bp": return new SquaredReLUBp(sd, x, gradient);
            case "rectifiedtanh_bp": return new RectifiedTanhBp(sd, x, gradient);
            default: throw new IllegalArgumentException("Unknown canonical activation-backward op: " + opName);
        }
    }

    /** Canonical pairwise/comparison/boolean/bit-shift dispatch for every BinaryForwardSpec list. */
    private static DifferentialFunction createCanonicalBinaryOp(
            String opName, SameDiff sd, SDVariable left, SDVariable right) {
        switch (opName) {
            case "add": return new AddOp(sd, left, right);
            case "subtract": return new SubOp(sd, left, right);
            case "multiply": return new MulOp(sd, left, right);
            case "divide": return new DivOp(sd, left, right);
            case "minimum": return new Min(sd, left, right);
            case "maximum": return new Max(sd, left, right);
            case "floormod": return new FloorModOp(sd, left, right);
            case "mod": return new ModOp(sd, left, right);
            case "floordiv": return new FloorDivOp(sd, left, right);
            case "reversedivide": return new RDivOp(sd, left, right);
            case "reversesubtract": return new RSubOp(sd, left, right);
            case "squaredsubtract": return new SquaredDifferenceOp(sd, left, right);
            case "Pow": return new Pow(sd, left, right);
            case "tf_atan2": return new ATan2(sd, left, right);
            case "swish_mul": return new SwishMul(sd, left, right);
            case "assign": return new Assign(sd, left, right);
            case "equals": return new EqualTo(sd, left, right);
            case "not_equals": return new NotEqualTo(sd, left, right);
            case "less": return new LessThan(sd, left, right);
            case "greater": return new GreaterThan(sd, left, right);
            case "less_equal": return new LessThanOrEqual(sd, left, right);
            case "greater_equal": return new GreaterThanOrEqual(sd, left, right);
            case "boolean_and": return new LogicalAnd(sd, left, right);
            case "boolean_or": return new LogicalOr(sd, left, right);
            case "boolean_xor": return new LogicalXor(sd, left, right);
            case "shift_bits": return new ShiftBits(sd, left, right);
            case "rshift_bits": return new RShiftBits(sd, left, right);
            case "cyclic_shift_bits": return new CyclicShiftBits(sd, left, right);
            case "cyclic_rshift_bits": return new CyclicRShiftBits(sd, left, right);
            default: throw new IllegalArgumentException("Unknown canonical binary op: " + opName);
        }
    }

    /**
     * Canonical sum/mean/max/min/prod dispatch (axis=-1, keepDims=false,
     * matching the original raw wiring), routed through the SDBaseOps facades rather than direct
     * construction: reduce.same.Max/Min's simple names collide with transforms.same.Max/Min (used
     * by {@link #createCanonicalBinaryOp}), and sd.max/sd.min wire the exact same reduce.same
     * class with the same keepDims/dimensions, so the dispatched op is unchanged.
     */
    private static SDVariable createCanonicalBaseReduction(String opName, SameDiff sd, SDVariable x) {
        switch (opName) {
            case "reduce_sum": return sd.sum(x, false, -1L);
            case "reduce_mean": return sd.mean(x, false, -1L);
            case "reduce_max": return sd.max(x, false, -1L);
            case "reduce_min": return sd.min(x, false, -1L);
            case "reduce_prod": return sd.prod(x, false, -1L);
            default: throw new IllegalArgumentException("Unknown canonical base reduction op: " + opName);
        }
    }

    /** Canonical scatter_add/sub/mul/div/max/min/upd dispatch (3-input, no extra args). */
    private static SDVariable createCanonicalScatterOp(
            String scatterOp, SameDiff sd, SDVariable input, SDVariable indices, SDVariable updates) {
        switch (scatterOp) {
            case "scatter_add": return new ScatterAdd(sd, input, indices, updates).outputVariable();
            case "scatter_sub": return new ScatterSub(sd, input, indices, updates).outputVariable();
            case "scatter_mul": return new ScatterMul(sd, input, indices, updates).outputVariable();
            case "scatter_div": return new ScatterDiv(sd, input, indices, updates).outputVariable();
            case "scatter_max": return new ScatterMax(sd, input, indices, updates).outputVariable();
            case "scatter_min": return new ScatterMin(sd, input, indices, updates).outputVariable();
            case "scatter_upd": return new ScatterUpdate(sd, input, indices, updates).outputVariable();
            default: throw new IllegalArgumentException("Unknown canonical scatter op: " + scatterOp);
        }
    }

    /** Canonical dynamic-shape-input random distribution dispatch. */
    private static SDVariable createCanonicalShapeRandomOp(
            String name, double[] parameters, SameDiff sd, SDVariable shape) {
        switch (name) {
            case "random_normal": return new RandomNormal(sd, shape, parameters[0], parameters[1]).outputVariable();
            case "random_exponential": return new RandomExponential(sd, shape, parameters[0]).outputVariable();
            case "random_bernoulli": return new RandomBernoulli(sd, shape, parameters[0]).outputVariable();
            case "randomuniform": return new DistributionUniform(sd, shape, parameters[0], parameters[1]).outputVariable();
            default: throw new IllegalArgumentException("Unknown canonical shape-random op: " + name);
        }
    }
}
