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

package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspDebugger;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.api.ops.impl.scalar.LeakyReLU;
import org.nd4j.linalg.api.ops.impl.scalar.RectifiedLinear;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarMax;
import org.nd4j.linalg.api.ops.impl.transforms.same.NativeTransformSameOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LRelu;
import org.nd4j.linalg.api.ops.impl.transforms.ReluLayer;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CReLU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Fp8Dequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Fp8Quantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GeGLU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheDequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ReGLU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SwiGLU;
import org.eclipse.deeplearning4j.nd4j.NativeKernelReference;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * A fused elementwise run is made of same-position members: each publishes exactly one output laid out like its
 * input ({@code FusionPass.cpp}'s {@code isElementwiseSlot}). These ops look elementwise to a planner that reads a
 * trait or an output shape, and are not:
 * <ul>
 *   <li>{@code fp8_quantize} publishes two values, the FP8 codes and the per-row scales;</li>
 *   <li>{@code crelu} doubles the last extent;</li>
 *   <li>{@code swiglu}, {@code geglu} and {@code reglu} halve the last extent and read two input elements (the gate
 *       and the up half) for each output element;</li>
 *   <li>{@code bitcast} appends or folds the trailing axis when it changes the element width;</li>
 *   <li>{@code fp8_dequantize} and {@code kv_cache_dequantize} take a second operand, one scale per row, and an INT4
 *       code holds two elements;</li>
 *   <li>{@code relu_layer} is a GEMM with an activation epilogue: three operands, and each output element reads a
 *       whole row of its input, even when a square weight gives the output that input's shape.</li>
 * </ul>
 * Their op-local traits do not claim {@code UNARY_ELEMENTWISE} (see {@code UnaryElementwiseTraitContractTest}), which
 * is the first thing that keeps them out of a run. This test pins the end-to-end outcome, so a trait that over-claims
 * fails here for the ops a fused run would actually flag: absorbed into the run beside its neighbour
 * ({@code swiglu}/{@code geglu}/{@code reglu}, {@code crelu}, {@code fp8_quantize}, the INT32 {@code bitcast}),
 * flagged to run over its predecessor's output (the chain-member and in-place flag paths -- both need a one-input
 * slot, so a multi-input op can never reach them), or changed in what the plan publishes. {@code relu_layer},
 * {@code fp8_dequantize} and {@code kv_cache_dequantize} are end-to-end bit-for-bit pins, not flag discriminators:
 * every one has two or three inputs, so {@code canChainAfter}'s unary branch (one input), the epilogue rules, the
 * in-place pass (a head is never flagged) and the binary code table (which their non-member inputs fall through at
 * -1) all leave them out of a run and its flags whatever their trait claims; their trait guard is the contract
 * test's {@code contractBreakers()}, and this test holds their values. Run through emulated replay, a plan must
 * publish what the same graph publishes op by op without a plan, bit for bit (a NaN's payload and the sign of a zero
 * included), while the members that are same-position still fuse.
 */
@NativeTag
@Tag("dsp")
public class FusedElementwiseChainMembershipDspTest extends BaseNd4jTestWithBackends {

    /** Enough steps to freeze the plan and execute it frozen. */
    private static final int STEPS = 12;

    /**
     * The ops whose slots are never a fused head or tail and never run over their predecessor's output, in whatever
     * graph they appear.
     */
    private static final Set<String> NOT_CHAIN_MEMBERS = Collections.unmodifiableSet(new HashSet<>(Arrays.asList(
            "fp8_quantize", "crelu", "relu_layer", "swiglu", "geglu", "reglu", "bitcast", "kv_cache_dequantize",
            "fp8_dequantize")));

    /** The non-member ops a graph names as planned, for a graph that names none. */
    private static final String[] NO_OPS = new String[0];

    private boolean dynamicShapePlanWasEnabled;

    @FunctionalInterface
    private interface Graph {
        void build(SameDiff sd, SDVariable x);
    }

    @BeforeEach
    public void enableDynamicShapePlan() {
        dynamicShapePlanWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    @AfterEach
    public void restoreDynamicShapePlan() {
        Nd4j.getExecutioner().commit();
        InferenceSession.setDynamicShapePlanEnabled(dynamicShapePlanWasEnabled);
    }

    @Override
    public char ordering() {
        return 'c';
    }

    /**
     * tanh and sigmoid fuse into one run; the two-output quantizer that follows reads the run's value, and its
     * codes and scales are both published exactly as the unfused graph publishes them.
     */
    @Test
    public void testTwoOutputQuantizerIsNotAChainMember() {
        for (int format : new int[]{Fp8Quantize.FORMAT_E4M3, Fp8Quantize.FORMAT_E5M2}) {
            for (int mode : new int[]{Fp8Quantize.MODE_PER_TOKEN, Fp8Quantize.MODE_PER_GROUP}) {
                assertDspMatchesEager("fp8_quantize format " + format + " mode " + mode, new long[]{-1, 32},
                        steps(0, STEPS, 4, 32), (sd, x) -> {
                            SDVariable run = sd.nn.sigmoid(sd.math.tanh(x));
                            SDVariable[] quantized = new Fp8Quantize(sd, run, mode, 16, format).outputVariables();
                            assertEquals(2, quantized.length, "the quantizer publishes codes and scales");
                            quantized[0].rename("codes");
                            quantized[1].rename("scales");
                        }, new int[]{1, 1}, "codes", "scales");
            }
        }
    }

    /**
     * The run's value is read by the quantizer and by a second run: the first run ends at it, and both runs
     * fuse (one head each, every other member a tail: 2 heads, 1 + 2 tails) without the quantizer in either.
     */
    @Test
    public void testQuantizerBesideTwoRunsKeepsBothRuns() {
        assertDspMatchesEager("run, quantizer, run", new long[]{-1, 32}, steps(0, STEPS, 4, 32), (sd, x) -> {
            SDVariable run = sd.nn.sigmoid(sd.math.tanh(x));
            SDVariable[] quantized = new Fp8Quantize(sd, run, Fp8Quantize.MODE_PER_TOKEN, 128,
                    Fp8Quantize.FORMAT_E4M3).outputVariables();
            quantized[0].rename("codes");
            quantized[1].rename("scales");
            sd.math.exp("after", sd.math.abs(sd.math.neg(run)));
        }, new int[]{2, 3}, "codes", "scales", "after");
    }

    /**
     * A one-output member whose output is not its input's shape ends the run: crelu doubles the last extent, so the
     * run is the two members before it and the member after it starts nothing.
     */
    @Test
    public void testReshapingMemberIsNotAChainMember() {
        assertDspMatchesEager("crelu after a run", new long[]{-1, 16}, steps(0, STEPS, 3, 16), (sd, x) -> {
            SDVariable run = sd.nn.sigmoid(sd.math.tanh(x));
            SDVariable doubled = new CReLU(sd, run).outputVariable();
            sd.math.exp("out", doubled);
        }, new int[]{1, 1}, "out");

        assertDspMatchesEager("crelu heading a run", new long[]{-1, 16}, steps(0, STEPS, 3, 16), (sd, x) -> {
            SDVariable doubled = new CReLU(sd, x).outputVariable();
            sd.math.exp("out", sd.nn.sigmoid(sd.math.tanh(doubled)));
        }, new int[]{1, 2}, "out");
    }

    /** The run that remains a run: members of the same shape still fuse, a changing batch included. */
    @Test
    public void testSameShapeMembersStillFuse() {
        List<INDArray> inputs = new ArrayList<>(steps(0, STEPS, 3, 16));
        inputs.addAll(steps(STEPS, 4, 5, 16));
        assertDspMatchesEager("same-shape run", new long[]{-1, 16}, inputs,
                (sd, x) -> sd.math.exp("out", sd.nn.sigmoid(sd.math.tanh(x))), new int[]{1, 2}, "out");
    }

    /**
     * clipbyvalue's bounds are its call's tArgs, bound to the row's scalar-bound inputs 1 and 2
     * ({@code KernelSpecFusedMembers.cpp}'s FUSED_CLIP binding). FusionPass must capture them into the member: a run
     * that reaches execution without them is refused by {@code fusedChainUnsupportedReason} ("FUSED_CLIP at member m
     * needs clipMin and clipMax") and defused ({@code FUSED_CHAIN_DEFUSE}), which clears its head and tail flags for
     * good. The flags counted after the last step are therefore only there if every step ran the run fused. Two clips
     * with the same bounds share the run's one bound pair; two different pairs split it into two runs.
     */
    @Test
    public void testClipByValueRunsFusedWithItsBounds() {
        assertDspMatchesEager("tanh, clip, exp", new long[]{-1, 16}, steps(0, STEPS, 3, 16),
                (sd, x) -> sd.math.exp("out", sd.math.clipByValue(sd.math.tanh(x), -0.5, 0.5)),
                new int[]{1, 2}, "out");
        assertDspMatchesEager("clip heading a run", new long[]{-1, 16}, steps(0, STEPS, 3, 16),
                (sd, x) -> sd.math.exp("out", sd.math.clipByValue(x, -2.0, 3.0)), new int[]{1, 1}, "out");
        assertDspMatchesEager("two clips, one bound pair", new long[]{-1, 16}, steps(0, STEPS, 3, 16),
                (sd, x) -> sd.math.exp("out",
                        sd.math.clipByValue(sd.math.clipByValue(sd.math.tanh(x), -0.5, 0.5), -0.5, 0.5)),
                new int[]{1, 3}, "out");
        // buildFusedRuns ends the run at a clip whose bounds differ from an earlier member's; the second clip starts
        // the next run: [tanh, clip] and [clip, exp].
        assertDspMatchesEager("two clips, two bound pairs", new long[]{-1, 16}, steps(0, STEPS, 3, 16),
                (sd, x) -> sd.math.exp("out",
                        sd.math.clipByValue(sd.math.clipByValue(sd.math.tanh(x), -0.5, 0.5), -0.25, 0.75)),
                new int[]{2, 2}, "out");
    }

    /**
     * The lrelu declarable is FUSED_LEAKY_RELU's extraTarget (registerFusedExtraTargetKernelSpecs, proven equal to
     * scalar/LeakyRELU's body at registration). Its alpha is the member's SECONDARY operand, read through the row's own
     * binding ({@code metaFusedOperandTArgValue}): tArg 0 when the call carries it, else the row's default 0.01, the
     * value lrelu.cpp applies when {@code block.numT() == 0}. A one-input member has no wired secondary, so FusionPass
     * captures the value as the member's FUSED_SECONDARY_CONSTANT. Both forms must run fused through the last step and
     * publish the unplanned graph's bits.
     */
    @Test
    public void testLreluRunsFusedWithItsAlpha() {
        assertDspMatchesEager("lrelu alpha 0.25 heading a run", new long[]{-1, 16}, steps(0, STEPS, 3, 16),
                (sd, x) -> sd.math.exp("out", new LRelu(sd, x, 0.25).outputVariable()), new int[]{1, 1}, "out");
        assertDspMatchesEager("lrelu with no tArg (row default 0.01) heading a run", new long[]{-1, 16},
                steps(0, STEPS, 3, 16), (sd, x) -> sd.math.exp("out", new LRelu(sd, x).outputVariable()),
                new int[]{1, 1}, "out");
    }

    /**
     * A legacy slot resolves its FUSED code from its KernelSpec row (KernelSpecRegistry::findLegacy, then the row's
     * FusedBindingProfile, as a declarable does), never from an opNum table:
     * <ul>
     *   <li>the legacy TRANSFORM_SAME ClipByValue (19, transform_same/ClipByValue, FUSED_CLIP's extraTarget) captures
     *       its bounds from its extraParams;</li>
     *   <li>the one-input legacy SCALAR ScalarMax (6, scalar/MaxPairwise) and LeakyReLU (35, scalar/LeakyRELU) read
     *       their scalar operand from tArg 0 (kernelExprTArgInputCount) and capture it as the member's
     *       FUSED_SECONDARY_CONSTANT, so each heads a run;</li>
     *   <li>RectifiedLinear (39, scalar/RELU) is FUSED_RELU only at its FIXED threshold +0: at 0.5 it stays its own
     *       slot and the run behind it is [tanh, exp].</li>
     * </ul>
     * Every step must publish the unplanned graph's bits and the runs must stay fused through the last step.
     */
    @Test
    public void testLegacyRowsResolveTheirFusedCodeFromTheirRow() {
        assertDspMatchesEager("tanh, legacy ClipByValue, exp", new long[]{-1, 16}, steps(0, STEPS, 3, 16),
                (sd, x) -> sd.math.exp("out", new NativeTransformSameOp(sd, sd.math.tanh(x),
                        new Object[]{-0.5, 0.5}, 19).outputVariable()),
                new int[]{1, 2}, "out");
        assertDspMatchesEager("ScalarMax heading a run", new long[]{-1, 16}, steps(0, STEPS, 3, 16),
                (sd, x) -> sd.math.exp("out", sd.math.tanh(new ScalarMax(sd, x, 0.25).outputVariable())),
                new int[]{1, 2}, "out");
        assertDspMatchesEager("legacy LeakyReLU heading a run", new long[]{-1, 16}, steps(0, STEPS, 3, 16),
                (sd, x) -> sd.math.exp("out", sd.math.tanh(new LeakyReLU(sd, x, 0.2).outputVariable())),
                new int[]{1, 2}, "out");
        assertDspMatchesEager("RectifiedLinear at 0 heading a run", new long[]{-1, 16}, steps(0, STEPS, 3, 16),
                (sd, x) -> sd.math.exp("out", sd.math.tanh(new RectifiedLinear(sd, x, 0.0).outputVariable())),
                new int[]{1, 2}, "out");
        assertDspMatchesEager("RectifiedLinear at 0.5 stays its own slot", new long[]{-1, 16},
                steps(0, STEPS, 3, 16),
                (sd, x) -> sd.math.exp("out", sd.math.tanh(new RectifiedLinear(sd, x, 0.5).outputVariable())),
                new int[]{1, 1}, "out");
    }

    /**
     * A HALF / BFLOAT16 run of clip, hardtanh and neg built by FusionPass, over exact storage words: the words enter as
     * INT16 and are bitcast to the narrow float, so signed zeros, subnormals, infinities and normals reach the run
     * exactly, and the result is bitcast back to its words. The fused run must publish the words the unplanned graph
     * publishes, bit for bit, and must stay fused through the last step. The catalog holds no NaN: under ADR-0154's
     * Rule 1 a NaN result of a VALUE_COMPUTE member is any NaN, its payload and sign no contract, so its bits are no
     * bitwise pin (the parity oracle, KernelCatalogComparison#specialValueParity, holds NaN propagation).
     */
    @Test
    public void testClipRunKeepsNarrowFloatFiniteWords() {
        for (DataType narrow : new DataType[]{DataType.HALF, DataType.BFLOAT16}) {
            assertDspMatchesEager("clip, hardtanh, neg over " + narrow + " words", DataType.INT16, new long[]{-1, 16},
                    wordSteps(narrow, 0, STEPS, 3, 16), (sd, words) -> {
                        SDVariable x = new BitCast(sd, words, narrow).outputVariable();
                        SDVariable run = sd.math.neg(sd.nn.hardTanh(sd.math.clipByValue(x, -0.5, 0.5)));
                        new BitCast(sd, run, DataType.INT16).outputVariable().rename("out");
                    }, new int[]{1, 2}, new String[]{"bitcast"}, "out");
        }
    }

    /**
     * relu_layer is relu(x * w + b): a GEMM with an activation epilogue. A square w gives the output x's shape, yet
     * each output element reads a whole row of x, so it is not a same-position member. Behind a normalisation the
     * plan must publish the unfused graph's bits, and with three inputs relu_layer can never reach a fused-run flag
     * path at all (a head or tail needs one input; the binary table leaves its operands at -1), so this is an
     * end-to-end bit-for-bit pin whose trait guard is {@code UnaryElementwiseTraitContractTest.contractBreakers()}:
     * a GEMM product written over its own operand reads values it has already overwritten, and the fused form would
     * differ bit for bit from the unfused graph.
     */
    @Test
    public void testGemmEpilogueMemberIsNotAChainMember() {
        assertDspMatchesEager("layer_norm, relu_layer, exp", new long[]{-1, 16}, steps(0, STEPS, 3, 16), (sd, x) -> {
            SDVariable normalized = sd.nn.layerNorm(x, sd.var("gain", Nd4j.ones(DataType.FLOAT, 16)), false, 1);
            SDVariable activated = new ReluLayer(sd, normalized, sd.var("w", cyclicShift(16)),
                    sd.var("b", eighths(16))).outputVariable();
            sd.math.exp("out", activated);
        }, new int[]{0, 0}, new String[]{"relu_layer"}, "out");
    }

    /**
     * A gated activation halves the last extent and reads two input elements for each output element. It sits
     * between two runs: both fuse (a head and a tail each) without it, and it is not flagged to write over the
     * output of the run it reads.
     */
    @Test
    public void testGatedActivationIsNotAChainMember() {
        for (String op : new String[]{"swiglu", "geglu", "reglu"}) {
            assertDspMatchesEager(op + " between two runs", new long[]{-1, 32}, steps(0, STEPS, 4, 32), (sd, x) -> {
                SDVariable run = sd.nn.sigmoid(sd.math.tanh(x));
                sd.math.exp("out", sd.math.neg(gated(sd, op, run)));
            }, new int[]{2, 2}, new String[]{op}, "out");
        }
    }

    /**
     * A bitcast keeps the bytes and changes the element type. To a type of the same width the shape is kept, to a
     * narrower one a trailing axis is appended, and the cast back folds that axis away. Neither cast joins the run
     * before it or the run after it, and the round trip hands the second run the first run's bits unchanged.
     */
    @Test
    public void testBitcastIsNotAChainMember() {
        for (DataType through : new DataType[]{DataType.INT32, DataType.INT16}) {
            assertDspMatchesEager("bitcast through " + through, new long[]{-1, 16}, steps(0, STEPS, 3, 16),
                    (sd, x) -> {
                        SDVariable run = sd.nn.sigmoid(sd.math.tanh(x));
                        SDVariable bits = new BitCast(sd, run, through).outputVariable();
                        SDVariable back = new BitCast(sd, bits, DataType.FLOAT).outputVariable();
                        sd.math.exp("out", sd.math.neg(back));
                    }, new int[]{2, 2}, new String[]{"bitcast"}, "out");
        }
    }

    /**
     * fp8_dequantize reads the codes and a second operand, the scale of each row, so it is not a same-position map
     * of its codes. It sits behind the quantizer that feeds it and ahead of a run: the run before the quantizer and
     * the run after the dequantizer both fuse, and neither op joins one. With two inputs it can never reach a
     * fused-run flag path (a head or tail needs one input; the binary table leaves its operands at -1), so this is
     * an end-to-end bit-for-bit pin whose trait guard is {@code UnaryElementwiseTraitContractTest.contractBreakers()}.
     */
    @Test
    public void testFp8DequantizeIsNotAChainMember() {
        for (int format : new int[]{Fp8Quantize.FORMAT_E4M3, Fp8Quantize.FORMAT_E5M2}) {
            assertDspMatchesEager("fp8_dequantize format " + format, new long[]{-1, 32}, steps(0, STEPS, 4, 32),
                    (sd, x) -> {
                        SDVariable run = sd.nn.sigmoid(sd.math.tanh(x));
                        SDVariable[] quantized = new Fp8Quantize(sd, run, Fp8Quantize.MODE_PER_TOKEN, 128, format)
                                .outputVariables();
                        SDVariable dequantized = new Fp8Dequantize(sd, quantized[0], quantized[1],
                                Fp8Dequantize.OUTPUT_FLOAT32, format).outputVariable();
                        sd.math.exp("out", sd.math.neg(dequantized));
                    }, new int[]{2, 2}, new String[]{"fp8_quantize", "fp8_dequantize"}, "out");
        }
    }

    /**
     * kv_cache_dequantize reads the codes and one scale for each row, and an INT4 code holds two elements, so the
     * output is not a same-position map of the codes (for INT4 it is not even their shape). It sits between two
     * runs: both fuse, and the dequantizer joins neither. With two inputs it can never reach a fused-run flag path
     * (a head or tail needs one input; the binary table leaves its operands at -1), so this is an end-to-end
     * bit-for-bit pin whose trait guard is {@code UnaryElementwiseTraitContractTest.contractBreakers()}.
     */
    @Test
    public void testKvCacheDequantizeIsNotAChainMember() {
        for (int format : new int[]{KVCacheQuantize.FORMAT_INT8, KVCacheQuantize.FORMAT_INT4}) {
            assertDspMatchesEager("kv_cache_dequantize format " + format, new long[]{-1, 32},
                    steps(0, STEPS, 4, 32), (sd, x) -> {
                        SDVariable run = sd.nn.sigmoid(sd.math.tanh(x));
                        SDVariable[] quantized = new KVCacheQuantize(sd, run, format).outputVariables();
                        SDVariable dequantized = new KVCacheDequantize(sd, quantized[0], quantized[1], format, 32)
                                .outputVariable();
                        sd.math.exp("out", sd.math.neg(dequantized));
                    }, new int[]{2, 2}, new String[]{"kv_cache_dequantize"}, "out");
        }
    }

    /**
     * Builds the graph twice: a reference that runs op by op without a plan, and a plan run through emulated
     * replay. Every step's outputs must match bit for bit.
     *
     * @param fusedRuns the expected number of fused heads and tails after the last step
     */
    private static void assertDspMatchesEager(String context, long[] placeholderShape, List<INDArray> inputs,
                                              Graph graph, int[] fusedRuns, String... outputs) {
        assertDspMatchesEager(context, placeholderShape, inputs, graph, fusedRuns, NO_OPS, outputs);
    }

    /**
     * As above, for a graph that holds ops of {@link #NOT_CHAIN_MEMBERS}.
     *
     * @param planned the ops of {@link #NOT_CHAIN_MEMBERS} the graph holds: each must appear as a slot of the plan,
     *                so the check that no such slot is a head, a tail or flagged in place cannot pass for want of one
     */
    private static void assertDspMatchesEager(String context, long[] placeholderShape, List<INDArray> inputs,
                                              Graph graph, int[] fusedRuns, String[] planned, String... outputs) {
        assertDspMatchesEager(context, DataType.FLOAT, placeholderShape, inputs, graph, fusedRuns, planned, outputs);
    }

    /** As above, with a placeholder of {@code placeholderType}. */
    private static void assertDspMatchesEager(String context, DataType placeholderType, long[] placeholderShape,
                                              List<INDArray> inputs, Graph graph, int[] fusedRuns, String[] planned,
                                              String... outputs) {
        // Both sides on the native kernels (helpers off). A fused member is the native chain kernel, and a slot the
        // plan runs on its own takes the same eager dispatch the reference takes. With helpers on, that dispatch
        // serves exp/sigmoid with oneDNN's eltwise polynomials, which no fused kernel computes.
        NativeKernelReference.run(() -> assertDspMatchesEagerOnNativeKernels(context, placeholderType,
                placeholderShape, inputs, graph, fusedRuns, planned, outputs));
    }

    private static void assertDspMatchesEagerOnNativeKernels(String context, DataType placeholderType,
                                                             long[] placeholderShape, List<INDArray> inputs,
                                                             Graph graph, int[] fusedRuns, String[] planned,
                                                             String... outputs) {
        try (SameDiff reference = SameDiff.create(); SameDiff dsp = SameDiff.create()) {
            graph.build(reference, reference.placeHolder("x", placeholderType, placeholderShape));
            graph.build(dsp, dsp.placeHolder("x", placeholderType, placeholderShape));
            reference.setDspAutoCompileEnabled(false);
            reference.setDspNativeAutoCompileEnabled(false);
            DspDebugger debugger = DspDebugger.attach(dsp);
            dsp.setGraphExecutionMode(GraphExecutionMode.EMULATED_REPLAY);
            // Fusion never spans a device boundary, and default placement can split even a small plan across GPUs
            // by the free memory each has left. Keep the plan on one device.
            dsp.compileDynamicShapePlan(outputs).assignDevices(Collections.singletonMap(
                    Nd4j.getAffinityManager().getDeviceForCurrentThread(), 1L));

            for (int step = 0; step < inputs.size(); step++) {
                INDArray input = inputs.get(step);
                INDArray original = input.dup();
                Map<String, INDArray> placeholders = Collections.singletonMap("x", input);
                Map<String, INDArray> expected = reference.output(placeholders, outputs);
                Map<String, INDArray> actual = dsp.output(placeholders, outputs);
                String stepContext = context + " step " + step + " " + Arrays.toString(input.shape());
                for (String name : outputs) {
                    assertNotNull(actual.get(name), stepContext + ": no " + name);
                    assertBitwise(stepContext + " " + name, expected.get(name), actual.get(name));
                }
                assertBitwise(stepContext + ": placeholder unchanged", original, input);
            }

            DspPlanAssertions.assertPhaseReached(dsp, PlanPhase.SHAPES_FROZEN, context);
            DspPlanAssertions.assertNoPhaseContractViolations(dsp, context);
            DspPlanAssertions.assertNoSegmentFailures(dsp, context);
            DspPlanAssertions.assertNoFusionDanglingTails(dsp, context);
            DspDebugger.PlanReport report = debugger.analyzePlan();
            assertNull(report.errorMessage, context);
            long heads = report.slots.stream().filter(DspDebugger.SlotInfo::isFusedChainHead).count();
            long tails = report.slots.stream().filter(DspDebugger.SlotInfo::isFusedChainTail).count();
            assertEquals(fusedRuns[0], heads, context + ": fused heads\n" + report);
            assertEquals(fusedRuns[1], tails, context + ": fused tails\n" + report);
            // Whatever else is fused, a non-member is never a head or a tail of a run, and no slot of it is flagged to
            // write over its predecessor's output.
            for (String op : planned) {
                assertTrue(NOT_CHAIN_MEMBERS.contains(op), context + ": " + op + " is not a listed non-member");
                assertTrue(report.slots.stream().anyMatch(slot -> op.equals(slot.opName)),
                        context + ": the plan holds no " + op + " slot\n" + report);
            }
            for (DspDebugger.SlotInfo slot : report.slots) {
                if (NOT_CHAIN_MEMBERS.contains(slot.opName)) {
                    assertFalse(slot.isFusedChainHead() || slot.isFusedChainTail() || slot.isInPlaceFused(),
                            context + ": " + slot.opName + " is not a same-position member\n" + report);
                }
            }
        }
    }

    /** Inputs of one shape for steps first..first+count-1: a ramp that shifts with the step. */
    private static List<INDArray> steps(int first, int count, long... shape) {
        long length = 1;
        for (long d : shape) length *= d;
        List<INDArray> inputs = new ArrayList<>();
        for (int step = first; step < first + count; step++) {
            double[] values = new double[(int) length];
            for (int i = 0; i < values.length; i++) values[i] = ((i * 37L + step * 11L) % 97 - 48) / 8.0;
            inputs.add(Nd4j.createFromArray(values).castTo(DataType.FLOAT).reshape(shape));
        }
        return inputs;
    }

    /** HALF words: +-0, the least subnormal, infinities, and normals. */
    private static final short[] HALF_WORDS = {
            (short) 0x0000, (short) 0x8000, (short) 0x0001, (short) 0x8001, (short) 0x7C00, (short) 0xFC00,
            (short) 0x3800, (short) 0xB800, (short) 0x3400, (short) 0xB400, (short) 0x4000, (short) 0xC000};

    /** The same word classes in BFLOAT16. */
    private static final short[] BFLOAT16_WORDS = {
            (short) 0x0000, (short) 0x8000, (short) 0x0001, (short) 0x8001, (short) 0x7F80, (short) 0xFF80,
            (short) 0x3F00, (short) 0xBF00, (short) 0x3E80, (short) 0xBE80, (short) 0x4000, (short) 0xC000};

    /** INT16 words of {@code narrow} for steps first..first+count-1, cycling its word catalog by the step. */
    private static List<INDArray> wordSteps(DataType narrow, int first, int count, long... shape) {
        short[] catalog = narrow == DataType.HALF ? HALF_WORDS : BFLOAT16_WORDS;
        long length = 1;
        for (long d : shape) length *= d;
        List<INDArray> inputs = new ArrayList<>();
        for (int step = first; step < first + count; step++) {
            short[] words = new short[(int) length];
            for (int i = 0; i < words.length; i++) words[i] = catalog[(i * 7 + step * 3) % catalog.length];
            inputs.add(Nd4j.createFromArray(words).reshape(shape));
        }
        return inputs;
    }

    /** The gated activation {@code op} over {@code x}. */
    private static SDVariable gated(SameDiff sd, String op, SDVariable x) {
        switch (op) {
            case "swiglu":
                return new SwiGLU(sd, x).outputVariable();
            case "geglu":
                return new GeGLU(sd, x).outputVariable();
            case "reglu":
                return new ReGLU(sd, x).outputVariable();
            default:
                throw new IllegalArgumentException("not a gated activation: " + op);
        }
    }

    /**
     * A square 0/1 matrix that moves every column one place to the right: {@code x * w} is each row of {@code x}
     * rotated by one. Every product reads exactly one operand element, so the result is exact in any summation order
     * and in FP16, and the element it reads is never the one it writes.
     */
    private static INDArray cyclicShift(int size) {
        float[][] w = new float[size][size];
        for (int row = 0; row < size; row++) w[row][(row + 1) % size] = 1f;
        return Nd4j.createFromArray(w);
    }

    /** A vector of small exact multiples of 1/8, the same on every call. */
    private static INDArray eighths(int size) {
        float[] values = new float[size];
        for (int i = 0; i < size; i++) values[i] = ((i % 5) - 2) / 8f;
        return Nd4j.createFromArray(values);
    }

    /**
     * Bit-for-bit equality. Each element is read as a double and compared by its raw bits, so nothing is narrowed or
     * canonicalised: the sign of a zero and the payload of a NaN count. A FLOAT or DOUBLE element widens exactly, and
     * FP8 codes are compared as the bytes they hold.
     */
    private static void assertBitwise(String context, INDArray expected, INDArray actual) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        if (expected.isEmpty()) {
            assertTrue(actual.isEmpty(), context + ": empty");
            return;
        }
        double[] e = expected.dup('c').data().asDouble();
        double[] a = actual.dup('c').data().asDouble();
        StringBuilder mismatches = new StringBuilder();
        int count = 0;
        for (int i = 0; i < e.length; i++) {
            long expectedBits = Double.doubleToRawLongBits(e[i]);
            long actualBits = Double.doubleToRawLongBits(a[i]);
            if (expectedBits == actualBits) continue;
            if (count++ < 8) {
                mismatches.append("\n  [").append(i).append("] expected=").append(e[i]).append(" (0x")
                        .append(Long.toHexString(expectedBits)).append(") actual=").append(a[i]).append(" (0x")
                        .append(Long.toHexString(actualBits)).append(')');
            }
        }
        if (count > 0) fail(context + ": " + count + " of " + e.length + " elements differ" + mismatches);
    }
}
