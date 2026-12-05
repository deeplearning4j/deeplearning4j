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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.frameworks.samediff.dsp;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.MatmulContractionBound;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * matmul -&gt; add(bias[N]) -&gt; optional activation is FusionPass pass 5's
 * {@code MATMUL_BIAS_ACTIVATION} candidate ({@code FusionPass.cpp}). The pass classifies the
 * chain with the central epilogue ledger ({@code kernelspec/EpilogueDescriptor.h}) and records the
 * offer on the matmul slot and its chain members ({@code NativeSlot.flags.ltEpilogueType} /
 * {@code ltEpilogueBiasSourceIdx}, NativeDynamicShapePlan.h). The consumers of an offer are the
 * native matmul paths: cuBLASLt on CUDA and the already-registered {@code xw_plus_b}/{@code relu}
 * ops on Vulkan. A consumer that applies a member elides that member's slot (the slot aliases the
 * matmul's own output) through the {@code isInPlaceFused()} slot machinery, keyed on
 * {@code ltEpilogueType > 0 &amp;&amp; isInPlaceFused()} -- a matmul slot itself can never be
 * in-place-fused, so this discriminator cannot collide with the matmul slot that owns the
 * epilogue. A delegation backend is a vendor op list (ADR-0184), so oneDNN and every other
 * delegation backend applies no cross-region epilogue, and the generic CPU GEMM claims none: on a
 * CPU backend no member is elided and every chain member runs as its own op. When the chain is not
 * offered (a dtype the consumer does not fuse, or an add whose other operand is not a rank-1
 * external bias -- e.g. a rank-2 residual add), the plain {@code enableChainInPlace} chain runs;
 * this is correct unfused execution, not a fallback.
 *
 * <p>This class is backend-agnostic by design: it never branches on which backend is on the
 * classpath. Whether the fusion pass offered the chain is observed from the DSP FUSION diagnostics
 * the fusion pass itself emits ("applied MATMUL_BIAS_ACTIVATION epilogue offer" vs. "... in-place
 * fusion (no fused epilogue)"), not asserted ahead of time from a hardcoded backend name. Whichever
 * way the fusion pass decided, the final numeric result must match a plain, independent eager
 * reference computed directly from {@link INDArray} arithmetic (never through SameDiff/DSP), and on
 * a CPU backend no {@code EPILOGUE_ELIDED_SKIP} diagnostic may fire, because no consumer exists
 * there (the skip branch in {@code NativeDynamicShapePlan_slotexec.cpp} runs only for a member a
 * consumer applied).
 *
 * <p>The CONSTANT bias case exercises the frozen-constant path through DSP's frozen-phase slot
 * execution branch as well as the warmup/normal path.
 */
@Tag("dsp")
@DisplayName("Matmul bias/activation epilogue offer: every case matches the eager unfused "
        + "reference, and a CPU backend, which has no epilogue consumer, elides no member")
class DspMatmulEpilogueFusionParityTest {

    private static final int M = 4;
    private static final int K = 6;
    private static final int N = 5;

    /** Comfortably covers warmup, freeze, and several replays. */
    private static final int EXECUTIONS = 8;

    /**
     * K and N of the cuBLASLt cases. The cuBLASLt consumer (helpers/cuda/MmulHelper.cu, claimCublasLtEpilogue)
     * claims an offer only when C itself is the Lt output; mmulMxM hands dense row-major operands to Lt before
     * it copies a c-order C to f-order, so both the row vector (1 row, the decode step) and 4 rows reach it.
     */
    private static final int LT_K = 64;
    private static final int LT_N = 48;

    /** The relu edge cases' columns: a NaN bias, and a -0 weight column plus a -0 bias. */
    private static final int NAN_COLUMN = 0;
    private static final int NEGATIVE_ZERO_COLUMN = 1;

    /** Values per execution of the exhaustive FLOAT GELU leaf probe: 2^22, so 1024 executions cover 2^32. */
    private static final int GELU_FLOAT_CHUNK = 1 << 22;

    enum LtActivation { NONE, RELU, PRECISE_GELU }

    enum Activation { NONE, RELU, GELU }

    enum BiasKind { PLACEHOLDER, CONSTANT }

    static Stream<Arguments> eligibleCases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            for (Activation activation : Activation.values()) {
                for (BiasKind biasKind : BiasKind.values()) {
                    cases.add(Arguments.of(dtype, activation, biasKind));
                }
            }
        }
        return cases.build();
    }

    @ParameterizedTest(name = "{0}_{1}_{2}")
    @MethodSource("eligibleCases")
    void matmulBiasActivationMatchesEagerReference(DataType dtype, Activation activation, BiasKind biasKind) {
        String ctx = dtype + "/" + activation + "/" + biasKind;
        DspDiagnostics.clear();
        DspDiagnostics.setCategories(DspDiagnostics.FUSION);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable xVar = sd.placeHolder("x", dtype, M, K);
            SDVariable wVar = sd.placeHolder("w", dtype, K, N);
            INDArray constantBias = Nd4j.rand(dtype, N).subi(0.5);
            SDVariable biasVar = biasKind == BiasKind.PLACEHOLDER
                    ? sd.placeHolder("bias", dtype, N)
                    : sd.constant("bias", constantBias);

            SDVariable mm = xVar.mmul("mm", wVar);
            SDVariable added = mm.add("added", biasVar);
            SDVariable out;
            switch (activation) {
                case RELU:
                    out = sd.nn().relu("out", added, 0.0);
                    break;
                case GELU:
                    out = sd.nn().gelu("out", added);
                    break;
                default:
                    out = added;
                    break;
            }
            sd.setOutputs(out.name());
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            for (int step = 0; step < EXECUTIONS; step++) {
                INDArray xArr = Nd4j.rand(dtype, M, K).subi(0.5);
                INDArray wArr = Nd4j.rand(dtype, K, N).subi(0.5);
                INDArray biasArr = biasKind == BiasKind.PLACEHOLDER ? Nd4j.rand(dtype, N).subi(0.5) : constantBias;

                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("x", xArr);
                feeds.put("w", wArr);
                if (biasKind == BiasKind.PLACEHOLDER) {
                    feeds.put("bias", biasArr);
                }

                // Activation.NONE never renames the add's output to "out" (see the switch
                // above: out = added, so out.name() is "added"), so the lookup key must be
                // the variable's own name, not a hardcoded "out" -- that mismatch previously
                // threw "Requested output variable 'out' does not exist" for every NONE case.
                INDArray actual = sd.output(feeds, out.name()).get(out.name());
                INDArray expected = eagerReference(xArr, wArr, biasArr, activation);

                assertTrue(expected.equalsWithEps(actual, toleranceFor(dtype)),
                        ctx + " step=" + step + " expected=" + expected + " actual=" + actual);
            }

            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING, ctx);

            String report = DspDiagnostics.getJsonReport();
            boolean fused = report.contains("applied MATMUL_BIAS_ACTIVATION epilogue offer");
            boolean unfused = report.contains("applied MATMUL_BIAS_ACTIVATION in-place fusion (no fused epilogue)");
            assertTrue(fused || unfused,
                    ctx + " FusionPass never reached the MATMUL_BIAS_ACTIVATION case: " + report);
            // Which lane finally runs "mm" is not pinned: a lowering backend (OpenVINO on CPU) may
            // compile the matmul slot once its plan seals. The epilogue ledger
            // (MatmulEpilogueBinding.h) elides a member only after a native consumer claimed and
            // applied it in that same execution, so the eager-reference comparison at every step
            // above is the authoritative proof that no member was dropped or applied twice.
            assertNoCpuElision(ctx, report);
            // cuBLASLt fuses FLOAT32 storage; mmulMxM hands this dense row-major [M,K] x [K,N] to Lt before any
            // f-order copy of C, so at least the bias member is applied and elided (DOUBLE runs every member).
            if (isCuda() && dtype == DataType.FLOAT) {
                assertTrue(fused, ctx + " FusionPass did not offer the chain to cuBLASLt: " + report);
                assertTrue(report.contains("EPILOGUE_ELIDED_SKIP"),
                        ctx + " cuBLASLt never applied the offered chain for " + M + " rows: " + report);
            }
        }
    }

    @Test
    @DisplayName("A rank-2 residual add is never admitted as a bias operand by FusionPass pass 5 "
            + "(bias must be a rank-1 external input), so the chain stays the plain unfused "
            + "execution from before this change and must still match the eager reference.")
    void ineligibleResidualBiasStaysUnfusedAndMatches() {
        String ctx = "ineligibleResidualBias";
        DspDiagnostics.clear();
        DspDiagnostics.setCategories(DspDiagnostics.FUSION);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable xVar = sd.placeHolder("x", DataType.FLOAT, M, K);
            SDVariable wVar = sd.placeHolder("w", DataType.FLOAT, K, N);
            SDVariable residualVar = sd.placeHolder("residual", DataType.FLOAT, M, N);

            SDVariable mm = xVar.mmul("mm", wVar);
            SDVariable added = mm.add("added", residualVar);
            SDVariable out = sd.nn().relu("out", added, 0.0);
            sd.setOutputs(out.name());
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            for (int step = 0; step < EXECUTIONS; step++) {
                INDArray xArr = Nd4j.rand(DataType.FLOAT, M, K).subi(0.5);
                INDArray wArr = Nd4j.rand(DataType.FLOAT, K, N).subi(0.5);
                INDArray residualArr = Nd4j.rand(DataType.FLOAT, M, N).subi(0.5);

                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("x", xArr);
                feeds.put("w", wArr);
                feeds.put("residual", residualArr);

                INDArray actual = sd.output(feeds, "out").get("out");
                INDArray expected = Transforms.relu(xArr.mmul(wArr).add(residualArr), true);

                assertTrue(expected.equalsWithEps(actual, toleranceFor(DataType.FLOAT)),
                        ctx + " step=" + step + " expected=" + expected + " actual=" + actual);
            }

            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING, ctx);

            String report = DspDiagnostics.getJsonReport();
            assertTrue(!report.contains("MATMUL_BIAS_ACTIVATION"),
                    ctx + " a rank-2 residual add must never be treated as a bias epilogue "
                            + "candidate at all: " + report);
        }
    }

    @Test
    @DisplayName("FLOAT and DOUBLE each apply the bias/activation exactly once -- a double-apply "
            + "would double the bias and fail the reference comparison. Where a dtype is not an "
            + "eligible epilogue dtype the plain unfused chain runs instead, which must also "
            + "apply the bias exactly once.")
    void noDoubleApplyAcrossDtypes() {
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            String ctx = "noDoubleApply/" + dtype;
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(DspDiagnostics.FUSION);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
            try (SameDiff sd = SameDiff.create()) {
                SDVariable xVar = sd.placeHolder("x", dtype, M, K);
                SDVariable wVar = sd.placeHolder("w", dtype, K, N);
                SDVariable biasVar = sd.placeHolder("bias", dtype, N);

                SDVariable mm = xVar.mmul("mm", wVar);
                SDVariable added = mm.add("added", biasVar);
                SDVariable out = sd.nn().relu("out", added, 0.0);
                sd.setOutputs(out.name());
                sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

                for (int step = 0; step < EXECUTIONS; step++) {
                    INDArray xArr = Nd4j.rand(dtype, M, K).subi(0.5);
                    INDArray wArr = Nd4j.rand(dtype, K, N).subi(0.5);
                    // Large-magnitude negative bias: doubling it flips the sign of enough
                    // post-matmul entries that relu's output pattern cannot be confused with
                    // the correct single-apply result by coincidence.
                    INDArray biasArr = Nd4j.valueArrayOf(new long[]{N}, -50.0, dtype);

                    Map<String, INDArray> feeds = new HashMap<>();
                    feeds.put("x", xArr);
                    feeds.put("w", wArr);
                    feeds.put("bias", biasArr);

                    INDArray actual = sd.output(feeds, "out").get("out");
                    INDArray expected = Transforms.relu(xArr.mmul(wArr).addRowVector(biasArr), true);

                    assertTrue(expected.equalsWithEps(actual, toleranceFor(dtype)),
                            ctx + " step=" + step + " -- a mismatch here means the bias (or "
                                    + "activation) was applied more than once: expected=" + expected
                                    + " actual=" + actual);
                }

                DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING, ctx);
            }
        }
    }

    /**
     * The activations the central epilogue ledger ({@code kernelspec/EpilogueDescriptor.h}) classifies
     * beyond relu / sigmoid-gelu, each with the family the offer must carry, the parameter text the
     * descriptor must print and the native op name its slot reports (EPILOGUE_ELIDED_SKIP's op=):
     * SIGMOID, TANH, LEAKY_RELU (alpha &gt; 0), precise GELU (GELU_TANH), swish (SILU), ELU and the
     * CLAMP forms (relu6, hardtanh, clip_by_value).
     * Every reference is computed from INDArray arithmetic primitives, never through the op itself.
     */
    enum ExtendedActivation {
        SIGMOID("SIGMOID", "act=SIGMOID", "sigmoid", 1.0),
        TANH("TANH", "act=TANH", "tanh", 1.0),
        LEAKY_RELU("LEAKY_RELU", "actAlpha=0.1", "leakyrelu", 1.0),
        ELU("ELU", "actAlpha=1", "elu", 1.0),
        PRECISE_GELU("GELU_TANH", "act=GELU_TANH", "precise_gelu", 1.0),
        SWISH("SILU", "scale=1", "swish", 1.0),
        RELU6("CLAMP", "lo=0,hi=6", "relu6", 8.0),
        HARD_TANH("CLAMP", "lo=-1,hi=1", "hardtanh", 2.0),
        CLIP_BY_VALUE("CLAMP", "lo=-0.25,hi=0.3", "clipbyvalue", 1.0);

        static final double LEAKY_ALPHA = 0.1;
        static final double CLIP_LOW = -0.25;
        static final double CLIP_HIGH = 0.3;

        /** Family without the bias prefix (EpilogueDescriptor.cpp epilogueFamilyName). */
        final String family;
        /** A fragment of epilogueDescriptorText the offer must contain. */
        final String parameterText;
        /** The native op name of the activation slot (EPILOGUE_ELIDED_SKIP's op=). */
        final String opName;
        /** Input scale that makes the clamp bounds bite. */
        final double inputScale;

        ExtendedActivation(String family, String parameterText, String opName, double inputScale) {
            this.family = family;
            this.parameterText = parameterText;
            this.opName = opName;
            this.inputScale = inputScale;
        }

        SDVariable apply(SameDiff sd, String name, SDVariable in) {
            switch (this) {
                case SIGMOID:
                    return sd.nn().sigmoid(name, in);
                case TANH:
                    return sd.nn().tanh(name, in);
                case LEAKY_RELU:
                    return sd.nn().leakyRelu(name, in, LEAKY_ALPHA);
                case ELU:
                    return sd.nn().elu(name, in);
                case PRECISE_GELU:
                    return sd.nn().preciseGelu(name, in);
                case SWISH:
                    return sd.nn().swish(name, in);
                case RELU6:
                    return sd.nn().relu6(name, in, 0.0);
                case HARD_TANH:
                    return sd.nn().hardTanh(name, in);
                default:
                    return sd.math().clipByValue(name, in, CLIP_LOW, CLIP_HIGH);
            }
        }

        INDArray reference(INDArray v) {
            switch (this) {
                case SIGMOID:
                    return logistic(v);
                case TANH:
                    return tanhOf(v);
                case LEAKY_RELU:
                    return Transforms.max(v, 0.0, true).addi(Transforms.min(v, 0.0, true).muli(LEAKY_ALPHA));
                case ELU:
                    // alpha 1: x for x >= 0, expm1(x) below (expm1 <= 0 exactly there).
                    return Transforms.max(v, 0.0, true).addi(Transforms.min(Transforms.expm1(v, true), 0.0, false));
                case PRECISE_GELU: {
                    INDArray inner = v.add(v.mul(v).muli(v).muli(0.044715)).muli(Math.sqrt(2.0 / Math.PI));
                    return v.mul(0.5).muli(tanhOf(inner).addi(1.0));
                }
                case SWISH:
                    return v.mul(logistic(v));
                case RELU6:
                    return Transforms.min(Transforms.max(v, 0.0, true), 6.0, false);
                case HARD_TANH:
                    return Transforms.min(Transforms.max(v, -1.0, true), 1.0, false);
                default:
                    return Transforms.min(Transforms.max(v, CLIP_LOW, true), CLIP_HIGH, false);
            }
        }

        private static INDArray logistic(INDArray v) {
            return Transforms.exp(v.neg(), false).addi(1.0).rdivi(1.0);
        }

        private static INDArray tanhOf(INDArray v) {
            INDArray e2 = Transforms.exp(v.mul(2.0), false);
            return e2.sub(1.0).divi(e2.add(1.0));
        }
    }

    static Stream<Arguments> extendedActivationCases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            for (ExtendedActivation activation : ExtendedActivation.values()) {
                cases.add(Arguments.of(dtype, activation, false));
                cases.add(Arguments.of(dtype, activation, true));
            }
        }
        return cases.build();
    }

    /**
     * matmul -&gt; add(bias) -&gt; activation and xw_plus_b -&gt; activation (an
     * {@code EpilogueProducer::BIASED_MATMUL} producer whose chain starts after its own bias) for
     * every extended activation. Parity against the eager reference at every step; when the fusion
     * pass offered the chain, the offer must carry exactly the activation's family and parameters
     * (a member the ledger cannot describe would shorten the offer to BIAS / no offer); on a CPU
     * backend, which has no epilogue consumer, no slot is elided.
     */
    @ParameterizedTest(name = "{0}_{1}_xwPlusB={2}")
    @MethodSource("extendedActivationCases")
    void extendedActivationEpilogueMatchesEagerReference(DataType dtype, ExtendedActivation activation,
                                                         boolean xwPlusB) {
        String ctx = dtype + "/" + activation + (xwPlusB ? "/xw_plus_b" : "/matmul+add");
        DspDiagnostics.clear();
        DspDiagnostics.setCategories(DspDiagnostics.FUSION);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable xVar = sd.placeHolder("x", dtype, M, K);
            SDVariable wVar = sd.placeHolder("w", dtype, K, N);
            SDVariable biasVar = sd.placeHolder("bias", dtype, N);
            SDVariable produced = xwPlusB
                    ? sd.nn().linear("lin", xVar, wVar, biasVar)
                    : xVar.mmul("mm", wVar).add("added", biasVar);
            SDVariable out = activation.apply(sd, "out", produced);
            sd.setOutputs(out.name());
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            for (int step = 0; step < EXECUTIONS; step++) {
                INDArray xArr = Nd4j.rand(dtype, M, K).subi(0.5).muli(activation.inputScale);
                INDArray wArr = Nd4j.rand(dtype, K, N).subi(0.5);
                INDArray biasArr = Nd4j.rand(dtype, N).subi(0.5);
                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("x", xArr);
                feeds.put("w", wArr);
                feeds.put("bias", biasArr);

                INDArray actual = sd.output(feeds, out.name()).get(out.name());
                INDArray expected = activation.reference(xArr.mmul(wArr).addRowVector(biasArr));
                assertTrue(expected.equalsWithEps(actual, toleranceFor(dtype)),
                        ctx + " step=" + step + " expected=" + expected + " actual=" + actual);
            }
            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING, ctx);

            String report = DspDiagnostics.getJsonReport();
            boolean offered = report.contains("applied MATMUL_BIAS_ACTIVATION epilogue offer");
            boolean formed = offered
                    || report.contains("applied MATMUL_BIAS_ACTIVATION in-place fusion (no fused epilogue)");
            assertTrue(formed, ctx + " FusionPass never formed the MATMUL_BIAS_ACTIVATION chain: " + report);
            assertNoCpuElision(ctx, report);
            if (!offered) return;
            String family = (xwPlusB ? "" : "BIAS_") + activation.family;
            assertTrue(report.contains("epilogue offer family=" + family + " " + family + "{"),
                    ctx + " the offer does not carry family " + family + ": " + report);
            assertTrue(report.contains(activation.parameterText),
                    ctx + " the offer does not carry " + activation.parameterText + ": " + report);
        }
    }

    /** Residual chains: the central RESIDUAL stage in the order the matched pattern places it. */
    enum ResidualChain {
        /** matmul -&gt; add(bias) -&gt; add(residual): residual BEFORE_ACTIVATION, no activation. */
        BIAS_RESIDUAL("BIAS", "residual=BEFORE_ACTIVATION", false),
        /** matmul -&gt; add(bias) -&gt; add(residual) -&gt; sigmoid. */
        BIAS_RESIDUAL_SIGMOID("BIAS_SIGMOID", "residual=BEFORE_ACTIVATION", false),
        /** matmul -&gt; add(bias) -&gt; sigmoid -&gt; add(residual). */
        BIAS_SIGMOID_RESIDUAL("BIAS_SIGMOID", "residual=AFTER_ACTIVATION", false),
        /** xw_plus_b -&gt; add(residual). */
        XW_PLUS_B_RESIDUAL("RESIDUAL", "residual=BEFORE_ACTIVATION", true),
        /** xw_plus_b -&gt; tanh -&gt; add(residual). */
        XW_PLUS_B_TANH_RESIDUAL("TANH", "residual=AFTER_ACTIVATION", true);

        final String family;
        final String residualText;
        final boolean xwPlusB;

        ResidualChain(String family, String residualText, boolean xwPlusB) {
            this.family = family;
            this.residualText = residualText;
            this.xwPlusB = xwPlusB;
        }
    }

    static Stream<Arguments> residualCases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            for (ResidualChain chain : ResidualChain.values()) {
                cases.add(Arguments.of(dtype, chain));
            }
        }
        return cases.build();
    }

    /**
     * A rank-2 residual add that follows the bias (or the biased GEMM) joins the offer as the
     * central RESIDUAL stage, before or after the activation exactly as the graph orders it. A
     * residual applied in the wrong order or twice fails the reference comparison, and a CPU
     * backend, which has no epilogue consumer, elides no slot.
     */
    @ParameterizedTest(name = "{0}_{1}")
    @MethodSource("residualCases")
    void residualEpilogueMatchesEagerReference(DataType dtype, ResidualChain chain) {
        String ctx = dtype + "/" + chain;
        DspDiagnostics.clear();
        DspDiagnostics.setCategories(DspDiagnostics.FUSION);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable xVar = sd.placeHolder("x", dtype, M, K);
            SDVariable wVar = sd.placeHolder("w", dtype, K, N);
            SDVariable biasVar = sd.placeHolder("bias", dtype, N);
            SDVariable residualVar = sd.placeHolder("residual", dtype, M, N);
            SDVariable produced = chain.xwPlusB
                    ? sd.nn().linear("lin", xVar, wVar, biasVar)
                    : xVar.mmul("mm", wVar).add("added", biasVar);
            SDVariable out;
            switch (chain) {
                case BIAS_RESIDUAL:
                case XW_PLUS_B_RESIDUAL:
                    out = produced.add("out", residualVar);
                    break;
                case BIAS_RESIDUAL_SIGMOID:
                    out = sd.nn().sigmoid("out", produced.add("withResidual", residualVar));
                    break;
                case BIAS_SIGMOID_RESIDUAL:
                    out = sd.nn().sigmoid("activated", produced).add("out", residualVar);
                    break;
                default:
                    out = sd.nn().tanh("activated", produced).add("out", residualVar);
                    break;
            }
            sd.setOutputs(out.name());
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            for (int step = 0; step < EXECUTIONS; step++) {
                INDArray xArr = Nd4j.rand(dtype, M, K).subi(0.5);
                INDArray wArr = Nd4j.rand(dtype, K, N).subi(0.5);
                INDArray biasArr = Nd4j.rand(dtype, N).subi(0.5);
                INDArray residualArr = Nd4j.rand(dtype, M, N).subi(0.5);
                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("x", xArr);
                feeds.put("w", wArr);
                feeds.put("bias", biasArr);
                feeds.put("residual", residualArr);

                INDArray actual = sd.output(feeds, out.name()).get(out.name());
                INDArray linear = xArr.mmul(wArr).addRowVector(biasArr);
                INDArray expected;
                switch (chain) {
                    case BIAS_RESIDUAL:
                    case XW_PLUS_B_RESIDUAL:
                        expected = linear.add(residualArr);
                        break;
                    case BIAS_RESIDUAL_SIGMOID:
                        expected = ExtendedActivation.SIGMOID.reference(linear.add(residualArr));
                        break;
                    case BIAS_SIGMOID_RESIDUAL:
                        expected = ExtendedActivation.SIGMOID.reference(linear).addi(residualArr);
                        break;
                    default:
                        expected = ExtendedActivation.TANH.reference(linear).addi(residualArr);
                        break;
                }
                assertTrue(expected.equalsWithEps(actual, toleranceFor(dtype)),
                        ctx + " step=" + step + " expected=" + expected + " actual=" + actual);
            }
            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING, ctx);

            String report = DspDiagnostics.getJsonReport();
            boolean offered = report.contains("applied MATMUL_BIAS_ACTIVATION epilogue offer");
            boolean formed = offered
                    || report.contains("applied MATMUL_BIAS_ACTIVATION in-place fusion (no fused epilogue)");
            assertTrue(formed, ctx + " FusionPass never formed the MATMUL_BIAS_ACTIVATION chain: " + report);
            assertNoCpuElision(ctx, report);
            if (!offered) return;
            assertTrue(report.contains("epilogue offer family=" + chain.family + " " + chain.family + "{"),
                    ctx + " the offer does not carry family " + chain.family + ": " + report);
            assertTrue(report.contains(chain.residualText),
                    ctx + " the offer does not carry " + chain.residualText + ": " + report);
        }
    }

    static Stream<Arguments> cublasLtCases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
            for (LtActivation activation : LtActivation.values()) {
                for (BiasKind biasKind : BiasKind.values()) {
                    for (int rows : new int[]{1, 4}) {
                        cases.add(Arguments.of(dtype, activation, biasKind, rows));
                    }
                }
            }
        }
        return cases.build();
    }

    /**
     * matmul[rows,K] -&gt; add(bias[N]) -&gt; relu / preciseGelu, the activations the cuBLASLt consumer fuses
     * (CUBLASLT_EPILOGUE_BIAS / RELU_BIAS / GELU_BIAS over FLOAT32, HALF and BFLOAT16), against the same chain
     * run as eager native ops on the same backend. Lt adds the bias on its fp32 accumulator with one conversion
     * to storage; native stores the product before the bias add. NONE and RELU are held to MatmulContractionBound
     * at the storage's unit roundoff with the bias as an addend (ruling (a): a vendor-GEMM cell); relu is exact
     * on its input, so the linear bound carries through it (its NaN and -0 conventions are asserted exactly by
     * {@link #reluNanAndNegativeZeroPreActivationsKeepNativeOutcome}). PRECISE_GELU is DELEGATED-UNTESTED until
     * cuBLASLt's GELU_TANH bound is declared from the exhaustive leaf probes ({@link
     * #cublasLtGeluLeafHalfTypesExhaustive}, {@link #cublasLtGeluLeafFloatExhaustive}): its rows print the
     * measured deviation from native and assert only that the chain ran. On CUDA the chain must be offered and at
     * least one execution must elide a member cuBLASLt applied (EPILOGUE_ELIDED_SKIP); the Lt path is skipped
     * during CUDA graph capture, so the warmup executions are the ones that run it.
     */
    @ParameterizedTest(name = "{0}_{1}_{2}_rows{3}")
    @MethodSource("cublasLtCases")
    void chainMatchesNativeThroughCublasLt(DataType dtype, LtActivation activation, BiasKind biasKind, int rows) {
        String ctx = "cuBLASLt " + dtype + "/" + activation + "/" + biasKind + "/rows=" + rows;
        DspDiagnostics.clear();
        DspDiagnostics.setCategories(DspDiagnostics.FUSION);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable xVar = sd.placeHolder("x", dtype, rows, LT_K);
            SDVariable wVar = sd.placeHolder("w", dtype, LT_K, LT_N);
            INDArray constantBias = Nd4j.rand(dtype, LT_N).subi(0.5);
            SDVariable biasVar = biasKind == BiasKind.PLACEHOLDER
                    ? sd.placeHolder("bias", dtype, LT_N)
                    : sd.constant("bias", constantBias);

            SDVariable added = xVar.mmul("mm", wVar).add("added", biasVar);
            SDVariable out;
            switch (activation) {
                case RELU:
                    out = sd.nn().relu("out", added, 0.0);
                    break;
                case PRECISE_GELU:
                    out = sd.nn().preciseGelu("out", added);
                    break;
                default:
                    out = added;
                    break;
            }
            sd.setOutputs(out.name());
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            double u = MatmulContractionBound.unitRoundoff(dtype);
            UlpStats geluDeviation = new UlpStats(dtype);

            for (int step = 0; step < EXECUTIONS; step++) {
                INDArray xArr = Nd4j.rand(dtype, rows, LT_K).subi(0.5);
                INDArray wArr = Nd4j.rand(dtype, LT_K, LT_N).subi(0.5);
                INDArray biasArr = biasKind == BiasKind.PLACEHOLDER ? Nd4j.rand(dtype, LT_N).subi(0.5) : constantBias;

                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("x", xArr);
                feeds.put("w", wArr);
                if (biasKind == BiasKind.PLACEHOLDER) {
                    feeds.put("bias", biasArr);
                }

                INDArray actual = sd.output(feeds, out.name()).get(out.name());
                // Native: the unfused ops, eagerly, on this backend (no DSP offer exists outside a plan).
                INDArray linear = xArr.mmul(wArr).addRowVector(biasArr);
                INDArray bound = MatmulContractionBound.bound(xArr, wArr, false, false, false, 1.0, u,
                        biasArr.reshape(1, LT_N));
                INDArray expected;
                switch (activation) {
                    case RELU:
                        expected = Transforms.relu(linear, true);
                        break;
                    case PRECISE_GELU:
                        // On a copy: the single-array PreciseGELU may run in place.
                        expected = Nd4j.nn().preciseGelu(linear.dup());
                        break;
                    default:
                        expected = linear;
                        break;
                }
                if (activation == LtActivation.PRECISE_GELU) {
                    geluDeviation.add(rawBits(expected), rawBits(actual), null);
                } else {
                    MatmulContractionBound.assertWithin(ctx + " step=" + step, expected, actual, bound);
                }
            }

            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING, ctx);

            String report = DspDiagnostics.getJsonReport();
            boolean offered = report.contains("applied MATMUL_BIAS_ACTIVATION epilogue offer");
            boolean formed = offered
                    || report.contains("applied MATMUL_BIAS_ACTIVATION in-place fusion (no fused epilogue)");
            assertTrue(formed, ctx + " FusionPass never formed the MATMUL_BIAS_ACTIVATION chain: " + report);
            assertNoCpuElision(ctx, report);
            if (isCuda()) {
                assertTrue(offered, ctx + " FusionPass did not offer the chain to cuBLASLt: " + report);
                assertTrue(report.contains("EPILOGUE_ELIDED_SKIP"),
                        ctx + " cuBLASLt never applied the offered chain: " + report);
            }
            if (activation == LtActivation.PRECISE_GELU) {
                System.out.println("DELEGATED-UNTESTED " + ctx + " GELU_TANH chain vs native preciseGelu over "
                        + EXECUTIONS + " executions: " + geluDeviation);
            }
        }
    }

    static Stream<Arguments> cublasLtReplayCases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
            for (LtActivation activation : LtActivation.values()) {
                for (int rows : new int[]{1, 4}) {
                    cases.add(Arguments.of(dtype, activation, rows));
                }
            }
        }
        return cases.build();
    }

    /**
     * One plan with fixed inputs, from warmup through capture into REPLAYING. cuBLASLt is configured
     * deterministically (no split-K, pedantic FP32 compute, no workspace, a regime-free algorithm key: MmulHelper.cu
     * tryLtMatmul), so the fused-epilogue call warmup runs is the call capture records and replay repeats. Every
     * execution's output must be bit-identical to the first, at least one execution must replay a captured graph,
     * and at least one live execution must elide a member cuBLASLt applied. A replayed graph runs no host slot code,
     * so its steps carry no EPILOGUE_ELIDED_SKIP line of their own; bit identity with the fused warmup is their
     * evidence (HALF and BFLOAT16 above all, where a separate bias add rounds twice). ZLUDA (JZludaBackend) has no
     * CUDA graphs: there the same executions check run-to-run bit identity of hipBLASLt's pinned algorithm, with no
     * replay requirement (ruling 2026-11-25).
     */
    @ParameterizedTest(name = "{0}_{1}_rows{2}")
    @MethodSource("cublasLtReplayCases")
    void cublasLtEpilogueReplaysTheWarmupBits(DataType dtype, LtActivation activation, int rows) {
        assumeTrue(isCuda(), "cuBLASLt is the CUDA epilogue consumer");
        String ctx = "cuBLASLt replay " + dtype + "/" + activation + "/rows=" + rows;
        Random random = new Random(20261125L + 31L * rows + activation.ordinal());
        float[] x = new float[rows * LT_K];
        float[] w = new float[LT_K * LT_N];
        float[] bias = new float[LT_N];
        for (int i = 0; i < x.length; i++) x[i] = random.nextFloat() - 0.5f;
        for (int i = 0; i < w.length; i++) w[i] = random.nextFloat() - 0.5f;
        for (int i = 0; i < bias.length; i++) bias[i] = random.nextFloat() - 0.5f;
        Map<String, INDArray> feeds = new HashMap<>();
        feeds.put("x", Nd4j.create(x, new long[]{rows, LT_K}, 'c').castTo(dtype));
        feeds.put("w", Nd4j.create(w, new long[]{LT_K, LT_N}, 'c').castTo(dtype));
        feeds.put("bias", Nd4j.create(bias, new long[]{LT_N}, 'c').castTo(dtype));
        try (SameDiff sd = SameDiff.create()) {
            SDVariable xVar = sd.placeHolder("x", dtype, rows, LT_K);
            SDVariable wVar = sd.placeHolder("w", dtype, LT_K, LT_N);
            SDVariable biasVar = sd.placeHolder("bias", dtype, LT_N);
            SDVariable added = xVar.mmul("mm", wVar).add("added", biasVar);
            SDVariable out;
            switch (activation) {
                case RELU:
                    out = sd.nn().relu("out", added, 0.0);
                    break;
                case PRECISE_GELU:
                    out = sd.nn().preciseGelu("out", added);
                    break;
                default:
                    out = added;
                    break;
            }
            sd.setOutputs(out.name());
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            long[] first = null;
            int replays = 0;
            int replaySteps = 0;
            boolean elided = false;
            for (int step = 0; step < 2 * EXECUTIONS; step++) {
                DspDiagnostics.clear();
                DspDiagnostics.setCategories(DspDiagnostics.FUSION);
                DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
                INDArray actual = sd.output(feeds, out.name()).get(out.name());
                int replaysNow = DspPlanAssertions.getTotalGraphReplays(sd);
                boolean replayed = replaysNow > replays;
                replays = replaysNow;
                if (replayed) {
                    replaySteps++;
                } else {
                    elided |= DspDiagnostics.getJsonReport().contains("EPILOGUE_ELIDED_SKIP");
                }
                long[] bits = rawBits(actual);
                if (first == null) {
                    first = bits;
                } else {
                    assertArrayEquals(first, bits, ctx + " step=" + step + (replayed ? " (replay)" : " (live)")
                            + " differs from step 0's bits");
                }
            }
            if (!isZluda()) {
                DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING, ctx);
                assertTrue(replaySteps > 0, ctx + ": no execution replayed a captured graph");
            }
            assertTrue(elided, ctx + ": cuBLASLt applied the chain in no live execution");
        }
    }

    static Stream<Arguments> reluEdgeCases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
            for (int rows : new int[]{1, 4}) {
                cases.add(Arguments.of(dtype, rows));
            }
        }
        return cases.build();
    }

    /**
     * NaN and -0 pre-activations through the relu chain. Native's outcome at those cells is a convention, never
     * inside a bound, so the chain must reproduce it exactly: NaN where native returns NaN, otherwise native's
     * own bits (a zero's sign included). Column {@link #NAN_COLUMN}'s bias is NaN, so its pre-activation is NaN
     * in every row. Column {@link #NEGATIVE_ZERO_COLUMN} multiplies positive x by a weight column of -0 (every
     * product -0) and adds a -0 bias; native's own pre-activation there is printed, because whether a GEMM
     * seeds its accumulator with +0 decides whether that sum is -0 or +0, and the outcome is asserted against
     * native either way. Every other cell is held to the contraction bound. On CUDA cuBLASLt must have applied
     * the chain in at least one execution.
     */
    @ParameterizedTest(name = "{0}_rows{1}")
    @MethodSource("reluEdgeCases")
    void reluNanAndNegativeZeroPreActivationsKeepNativeOutcome(DataType dtype, int rows) {
        String ctx = "cuBLASLt relu edges " + dtype + "/rows=" + rows;
        DspDiagnostics.clear();
        DspDiagnostics.setCategories(DspDiagnostics.FUSION);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable xVar = sd.placeHolder("x", dtype, rows, LT_K);
            SDVariable wVar = sd.placeHolder("w", dtype, LT_K, LT_N);
            SDVariable biasVar = sd.placeHolder("bias", dtype, LT_N);
            SDVariable out = sd.nn().relu("out", xVar.mmul("mm", wVar).add("added", biasVar), 0.0);
            sd.setOutputs(out.name());
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            double u = MatmulContractionBound.unitRoundoff(dtype);
            Random random = new Random(20261125L + rows);

            for (int step = 0; step < EXECUTIONS; step++) {
                float[] x = new float[rows * LT_K];
                float[] w = new float[LT_K * LT_N];
                float[] bias = new float[LT_N];
                for (int i = 0; i < x.length; i++) x[i] = 0.5f + 0.5f * random.nextFloat();
                for (int i = 0; i < w.length; i++) w[i] = random.nextFloat() - 0.5f;
                for (int i = 0; i < bias.length; i++) bias[i] = random.nextFloat() - 0.5f;
                for (int k = 0; k < LT_K; k++) w[k * LT_N + NEGATIVE_ZERO_COLUMN] = -0.0f;
                bias[NAN_COLUMN] = Float.NaN;
                bias[NEGATIVE_ZERO_COLUMN] = -0.0f;
                INDArray xArr = Nd4j.create(x, new long[]{rows, LT_K}, 'c').castTo(dtype);
                INDArray wArr = Nd4j.create(w, new long[]{LT_K, LT_N}, 'c').castTo(dtype);
                INDArray biasArr = Nd4j.create(bias, new long[]{LT_N}, 'c').castTo(dtype);

                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("x", xArr);
                feeds.put("w", wArr);
                feeds.put("bias", biasArr);
                INDArray actual = sd.output(feeds, out.name()).get(out.name());
                INDArray linear = xArr.mmul(wArr).addRowVector(biasArr);
                INDArray expected = Transforms.relu(linear, true);
                String at = ctx + " step=" + step;

                double[] e = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
                double[] a = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
                double[] l = linear.castTo(DataType.DOUBLE).dup('c').data().asDouble();
                if (step == 0) {
                    System.out.println(ctx + ": native pre-activation column " + NEGATIVE_ZERO_COLUMN + " = "
                            + signed(l[NEGATIVE_ZERO_COLUMN]) + ", relu " + signed(e[NEGATIVE_ZERO_COLUMN])
                            + "; column " + NAN_COLUMN + " relu " + signed(e[NAN_COLUMN]));
                }
                for (int r = 0; r < rows; r++) {
                    for (int column : new int[]{NAN_COLUMN, NEGATIVE_ZERO_COLUMN}) {
                        int i = r * LT_N + column;
                        String cell = at + " [" + r + "," + column + "] native pre-activation " + signed(l[i])
                                + ", native relu " + signed(e[i]) + ", actual " + signed(a[i]);
                        if (Double.isNaN(e[i])) {
                            assertTrue(Double.isNaN(a[i]), cell + ": native returns NaN");
                        } else {
                            assertEquals(Double.doubleToRawLongBits(e[i]), Double.doubleToRawLongBits(a[i]),
                                    cell + ": native's value, zero sign included");
                        }
                    }
                }
                // The NaN bias column states no magnitude; its cells are held exactly above.
                INDArray boundBias = biasArr.dup();
                boundBias.putScalar(NAN_COLUMN, 0.0);
                INDArray bound = MatmulContractionBound.bound(xArr, wArr, false, false, false, 1.0, u,
                        boundBias.reshape(1, LT_N));
                MatmulContractionBound.assertWithin(at, expected, actual, bound);
            }

            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING, ctx);

            String report = DspDiagnostics.getJsonReport();
            boolean offered = report.contains("applied MATMUL_BIAS_ACTIVATION epilogue offer");
            boolean formed = offered
                    || report.contains("applied MATMUL_BIAS_ACTIVATION in-place fusion (no fused epilogue)");
            assertTrue(formed, ctx + " FusionPass never formed the MATMUL_BIAS_ACTIVATION chain: " + report);
            assertNoCpuElision(ctx, report);
            if (isCuda()) {
                assertTrue(offered, ctx + " FusionPass did not offer the chain to cuBLASLt: " + report);
                assertTrue(report.contains("EPILOGUE_ELIDED_SKIP"),
                        ctx + " cuBLASLt never applied the offered chain: " + report);
            }
        }
    }

    static Stream<Arguments> geluLeafHalfTypes() {
        return Stream.of(Arguments.of(DataType.HALF), Arguments.of(DataType.BFLOAT16));
    }

    /**
     * cuBLASLt's GELU_TANH leaf measured directly against native preciseGelu on every HALF / BFLOAT16 value
     * ({@link #probeGeluLeaf}). DELEGATED-UNTESTED: the measured figures are printed for the bound to be declared
     * (TranscendentalUlpBounds), and nothing but cuBLASLt having run is asserted.
     */
    @ParameterizedTest(name = "cuBLASLt GELU_TANH leaf {0}, every value")
    @MethodSource("geluLeafHalfTypes")
    void cublasLtGeluLeafHalfTypesExhaustive(DataType dtype) {
        assumeTrue(isCuda(), "the GELU_TANH leaf probe measures cuBLASLt, the CUDA epilogue consumer");
        short[] bits = new short[1 << 16];
        for (int i = 0; i < bits.length; i++) bits[i] = (short) i;
        INDArray values = Nd4j.exec(new BitCast(Nd4j.createFromArray(bits), dtype))[0];
        UlpStats stats = new UlpStats(dtype);
        probeGeluLeaf(values, stats, "GELU_TANH leaf " + dtype);
        System.out.println("DELEGATED-UNTESTED cuBLASLt GELU_TANH " + dtype + ", every value, vs native preciseGelu: "
                + stats);
    }

    /** {@link #cublasLtGeluLeafHalfTypesExhaustive} for all 2^32 FLOAT bit patterns, {@link #GELU_FLOAT_CHUNK} per plan. */
    @Test
    void cublasLtGeluLeafFloatExhaustive() {
        assumeTrue(isCuda(), "the GELU_TANH leaf probe measures cuBLASLt, the CUDA epilogue consumer");
        UlpStats stats = new UlpStats(DataType.FLOAT);
        int[] bits = new int[GELU_FLOAT_CHUNK];
        for (long start = 0; start < (1L << 32); start += GELU_FLOAT_CHUNK) {
            for (int i = 0; i < bits.length; i++) bits[i] = (int) (start + i);
            INDArray values = Nd4j.exec(new BitCast(Nd4j.createFromArray(bits), DataType.FLOAT))[0];
            probeGeluLeaf(values, stats, "GELU_TANH leaf FLOAT chunk 0x" + Long.toHexString(start));
        }
        System.out.println("DELEGATED-UNTESTED cuBLASLt GELU_TANH FLOAT, every value, vs native preciseGelu: " + stats);
    }

    /**
     * One exact-linear GELU leaf measurement: a[1,2] = [1, -0] times b[2,n] (row 0 the values, row 1 +0) plus a
     * -0 bias, so the pre-activation is each value itself, 1*x + (-0)*(+0) + (-0) = x for every x, -0 included --
     * unless the vendor seeds its accumulator with +0, which turns -0 into +0 (the report's x=-0 entry shows what
     * the consumer returned there; it is never assumed). K is 2 because
     * mmulMxM computes a K == 1 product with usualGemm (needsZeroSeededOuterProduct), which never reaches cuBLASLt;
     * one row is the shape the decode step claims. cuBLASLt runs only before CUDA graph capture, so each value set
     * gets a fresh plan and only an execution in which Lt applied both members -- the bias and the GELU, with no
     * partial-admission report -- is measured. A value set no execution measured fails.
     */
    private static void probeGeluLeaf(INDArray values, UlpStats stats, String ctx) {
        DataType dtype = values.dataType();
        int n = (int) values.length();
        INDArray b = Nd4j.concat(0, values.reshape(1, n), Nd4j.zeros(dtype, 1, n));
        // On a copy: the single-array PreciseGELU may run in place.
        INDArray expected = Nd4j.nn().preciseGelu(values.dup());
        try (SameDiff sd = SameDiff.create()) {
            SDVariable a = sd.constant("a", Nd4j.createFromArray(1.0f, -0.0f).castTo(dtype).reshape(1, 2));
            SDVariable bVar = sd.placeHolder("b", dtype, 2, n);
            SDVariable bias = sd.constant("bias", negativeZeros(dtype, n));
            SDVariable out = sd.nn().preciseGelu("out", a.mmul("mm", bVar).add("added", bias));
            sd.setOutputs(out.name());
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            Map<String, INDArray> feeds = new HashMap<>();
            feeds.put("b", b);
            for (int step = 0; step < EXECUTIONS; step++) {
                DspDiagnostics.clear();
                DspDiagnostics.setCategories(DspDiagnostics.FUSION | DspDiagnostics.BACKEND);
                DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
                INDArray actual = sd.output(feeds, out.name()).get(out.name());
                String report = DspDiagnostics.getJsonReport();
                if (report.contains("EPILOGUE_ELIDED_SKIP") && !report.contains("cuBLASLt epilogue applies")) {
                    long[] inputBits = rawBits(values);
                    long[] expectedBits = rawBits(expected);
                    long[] actualBits = rawBits(actual.reshape(n));
                    stats.add(expectedBits, actualBits, inputBits);
                    stats.noteNegativeZero(inputBits, expectedBits, actualBits);
                    return;
                }
            }
        }
        fail(ctx + ": cuBLASLt applied the bias and GELU epilogue in none of " + EXECUTIONS + " executions");
    }

    private static INDArray negativeZeros(DataType dtype, int n) {
        float[] values = new float[n];
        Arrays.fill(values, -0.0f);
        return Nd4j.createFromArray(values).castTo(dtype);
    }

    private static boolean isCuda() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA;
    }

    /** ZLUDA's backend reports a CUDA executioner (LinalgRegionParityTest's precedent tells it apart by class). */
    private static boolean isZluda() {
        return "JZludaBackend".equals(Nd4j.getBackend().getClass().getSimpleName());
    }

    private static String signed(double v) {
        if (Double.isNaN(v)) return "NaN";
        if (v == 0.0) return Double.doubleToRawLongBits(v) < 0 ? "-0" : "+0";
        return Double.toString(v);
    }

    /** The stored bits of every element: 16-bit floats through INT16, FLOAT through INT32 (sign-extended). */
    private static long[] rawBits(INDArray array) {
        INDArray dense = array.dup('c');
        switch (dense.dataType()) {
            case HALF:
            case BFLOAT16:
                return Nd4j.exec(new BitCast(dense, DataType.INT16))[0].data().asLong();
            case FLOAT:
                return Nd4j.exec(new BitCast(dense, DataType.INT32))[0].data().asLong();
            default:
                throw new IllegalArgumentException("no bit view for " + dense.dataType());
        }
    }

    /**
     * The distance between native's and a consumer's stored results over one storage type's bit patterns: the
     * largest ULP gap where both are finite (+0 and -0 are one point), and every NaN, infinity and zero-sign
     * outcome that differs, counted separately because no ULP figure covers a convention.
     */
    static final class UlpStats {
        private final int width;
        private final long exponentMask;
        private final long mantissaMask;
        private final long signBit;
        private long cells;
        private long maxUlp;
        private long maxUlpInput = -1;
        private long nanMismatches;
        private long infMismatches;
        private long signedZeroMismatches;
        private long negativeZeroExpected = -1;
        private long negativeZeroActual = -1;

        UlpStats(DataType dtype) {
            switch (dtype) {
                case HALF:
                    width = 16;
                    exponentMask = 0x7C00L;
                    mantissaMask = 0x03FFL;
                    break;
                case BFLOAT16:
                    width = 16;
                    exponentMask = 0x7F80L;
                    mantissaMask = 0x007FL;
                    break;
                case FLOAT:
                    width = 32;
                    exponentMask = 0x7F800000L;
                    mantissaMask = 0x007FFFFFL;
                    break;
                default:
                    throw new IllegalArgumentException("no ULP measure for " + dtype);
            }
            signBit = 1L << (width - 1);
        }

        private boolean isNan(long bits) {
            return (bits & exponentMask) == exponentMask && (bits & mantissaMask) != 0;
        }

        private boolean isInf(long bits) {
            return (bits & exponentMask) == exponentMask && (bits & mantissaMask) == 0;
        }

        private boolean isZero(long bits) {
            return (bits & ~signBit) == 0;
        }

        /** Sign-magnitude to a monotonic integer line on which +0 and -0 coincide. */
        private long ordered(long bits) {
            return (bits & signBit) == 0 ? bits : -(bits & ~signBit);
        }

        /** {@code inputs} (may be null) names the value behind the largest gap in the report. */
        void add(long[] expected, long[] actual, long[] inputs) {
            assertEquals(expected.length, actual.length, "element count");
            long mask = (1L << width) - 1;
            for (int i = 0; i < expected.length; i++) {
                long e = expected[i] & mask;
                long a = actual[i] & mask;
                cells++;
                if (isNan(e) || isNan(a)) {
                    if (isNan(e) != isNan(a)) nanMismatches++;
                    continue;
                }
                if (isInf(e) || isInf(a)) {
                    if (e != a) infMismatches++;
                    continue;
                }
                if (isZero(e) && isZero(a)) {
                    if (e != a) signedZeroMismatches++;
                    continue;
                }
                long ulp = Math.abs(ordered(a) - ordered(e));
                if (ulp > maxUlp) {
                    maxUlp = ulp;
                    maxUlpInput = inputs == null ? -1 : inputs[i] & mask;
                }
            }
        }

        /** Records native's and the consumer's result for the input -0, when {@code inputs} holds it. */
        void noteNegativeZero(long[] inputs, long[] expected, long[] actual) {
            long mask = (1L << width) - 1;
            for (int i = 0; i < inputs.length; i++) {
                if ((inputs[i] & mask) == signBit) {
                    negativeZeroExpected = expected[i] & mask;
                    negativeZeroActual = actual[i] & mask;
                }
            }
        }

        @Override
        public String toString() {
            return "cells=" + cells + " maxUlp=" + maxUlp
                    + (maxUlpInput >= 0 ? " at input bits 0x" + Long.toHexString(maxUlpInput) : "")
                    + " nanMismatches=" + nanMismatches + " infMismatches=" + infMismatches
                    + " signedZeroMismatches=" + signedZeroMismatches
                    + (negativeZeroExpected >= 0 ? " x=-0: native 0x" + Long.toHexString(negativeZeroExpected)
                            + " consumer 0x" + Long.toHexString(negativeZeroActual) : "");
        }
    }

    /**
     * A CPU backend has no matmul-epilogue consumer: delegation backends (oneDNN included) apply no
     * cross-region epilogue (ADR-0184) and the generic CPU GEMM claims none, so no chain member is
     * ever elided and every one executes as its own op. The other backends' consumers (cuBLASLt,
     * Vulkan) elide the members they apply, which the eager-reference comparison covers.
     */
    static void assertNoCpuElision(String ctx, String report) {
        if (!Nd4j.getEnvironment().isCPU()) return;
        assertFalse(report.contains("EPILOGUE_ELIDED_SKIP"),
                ctx + " a CPU backend has no epilogue consumer, yet a chain member was elided: " + report);
    }

    private static INDArray eagerReference(INDArray x, INDArray w, INDArray bias, Activation activation) {
        INDArray withBias = x.mmul(w).addRowVector(bias);
        switch (activation) {
            case RELU:
                return Transforms.relu(withBias, true);
            case GELU:
                // transform::GELU's own formula (ops.h DECLARE_UNARY_SIMD_SAFE_OP(GELU)):
                // x * sigmoid(k * x), where k is math/KernelMathConstants.h's kFastGeluScaleF32 --
                // 1.702 rounded to float, widened unchanged for a DOUBLE x. The decimal 1.702
                // differs from it by 2.2e-8, which a DOUBLE comparison at 1e-9 resolves.
                // Computed here directly from INDArray arithmetic, never through the "gelu" op
                // itself, so this reference cannot share a bug with it.
                return withBias.mul(Transforms.sigmoid(withBias.mul((double) 1.702f), true));
            default:
                return withBias;
        }
    }

    private static double toleranceFor(DataType dtype) {
        switch (dtype) {
            case DOUBLE:
                return 1e-9;
            case FLOAT:
                return 1e-3;
            default:
                return 1e-2;
        }
    }
}
