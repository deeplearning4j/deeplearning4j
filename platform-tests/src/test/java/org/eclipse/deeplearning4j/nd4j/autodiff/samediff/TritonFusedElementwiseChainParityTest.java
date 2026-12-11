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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.eclipse.deeplearning4j.nd4j.NativeKernelReference;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Triton lane parity for {@code fused_elementwise_chain} (ADR-0141).
 *
 * <p>The DSP plan compiler rewrites a run of consecutive, fusible elementwise members into one
 * {@code fused_elementwise_chain} native slot (see {@code FusedElementwiseChainDspParityTest} for
 * the CPU/generic-DSP side of this contract -- this class exercises the identical chain shape
 * through the Triton lane specifically). The central dispatcher decodes that slot's row through
 * {@code kernelspec::describeFusedElementwiseChain} (RowDispatchSelect.cpp:256-279) and plans the
 * synthesized {@code KernelSpec} as an ordinary MAP, the same mechanism every other per-element
 * row uses -- so the chain is keyed on the row's elementwise body
 * ({@code kernelspec::hasKernelExprMapProgram}, KernelSpecFusedMembers.cpp:591), never on the
 * op's name. The Triton lane only translates the MAP's primitives.
 *
 * <p>Every other {@code FUSED_LLM} row ({@code fused_rms_norm_swiglu}, {@code mamba2_ssm},
 * {@code gated_delta_rule}) has no elementwise body, so {@code hasKernelExprMapProgram} is false
 * for them; whether they compile in this lane is their own central coverage verdict
 * ({@code LaneUnderTest.TRITON.coverageVerdict}), not something this class asserts.
 * {@code fused_bias_dropout_residual} is NOT in that list: its row is
 * {@code KernelCategory::TERNARY_ELEMENTWISE} with a {@code stochasticBiasSum} body, and
 * {@code kernelspec::kernelExprMapRowOf} (MetaOpTable.h:238) resolves it for every call -- the
 * central RANDOM_GENERATION program (RowDispatchSelect.cpp:825, describeRandomRowLocal) when
 * {@code describeStochasticBiasSumProgram(...).applyDropout} is true, otherwise
 * {@code metaArgumentBodyRow(row)}'s plain {@code x+bias+residual} MAP program. See
 * {@code RandomFamilyRawBitParityTest}'s {@code fused_bias_dropout_residual} sections (both the
 * dropout-applying and the INFERENCE/training=false/p==0 tests) for that coverage.
 */
class TritonFusedElementwiseChainParityTest {

    private static final int ITERATIONS = 8;
    private static final int ROWS = 4;
    private static final int COLS = 33;

    private static final Pattern COMPILE_DECISION = LaneUnderTest.TRITON.compileDecisionPattern();

    private static boolean isTritonAvailable() {
        try {
            return Nd4j.getNativeOps().isTritonAvailable();
        } catch (Throwable t) {
            return false;
        }
    }

    /**
     * {@code tanh(w - sigmoid(x * y)) / y}: a proven five-member fusible run (mul, sigmoid, sub,
     * tanh, div) -- the exact expression {@code FusedElementwiseChainDspParityTest#testMixedChain}
     * uses to force the DSP plan compiler to synthesize one {@code fused_elementwise_chain} head
     * for the whole run, with {@code y} and {@code w} held as constants so the run has a single
     * placeholder operand.
     */
    private static SDVariable buildChain(SameDiff sd, SDVariable x, DataType dtype) {
        SDVariable y = sd.constant("y", ramp(dtype, COLS, 0.75, -0.046875));
        SDVariable w = sd.constant("w", ramp(dtype, COLS, -1.25, 0.078125));
        return sd.math().tanh(w.sub(sd.nn().sigmoid(x.mul(y)))).div("out", y);
    }

    private static INDArray ramp(DataType dtype, int length, double start, double step) {
        double[] values = new double[length];
        for (int i = 0; i < length; i++) values[i] = start + i * step;
        return Nd4j.createFromArray(values).castTo(dtype);
    }

    /** Ordinary ramp values plus a few specials (NaN/Inf/-0) at shifting positions per step. */
    private static INDArray stepInput(DataType dtype, int step) {
        double[] specials = {Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, -0.0, 0.0};
        double[] values = new double[ROWS * COLS];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 37L + step * 11L) % 97 - 48) / 8.0;
        for (int k = 0; k < specials.length; k++) values[(k * 7 + step) % values.length] = specials[k];
        return Nd4j.createFromArray(values).castTo(dtype).reshape(ROWS, COLS);
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    void fusedChainCompilesThroughTritonAndIsBitExact(DataType dtype) {
        assumeTrue(isTritonAvailable(), "CUDA backend with Triton JIT unavailable on this build");

        NativeOps nativeOps = Nd4j.getNativeOps();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        final boolean previousSectionFusion = Nd4j.getEnvironment().tritonSectionFusion();
        final boolean previousFusionScoring = Nd4j.getEnvironment().tritonFusionScoring();
        final boolean previousTf32 = Nd4j.getEnvironment().tritonTf32Enabled();
        final int previousMask = nativeOps.dspDiagGetEnabledMask();
        final int previousLevel = nativeOps.dspDiagGetLevel();
        try (SameDiff reference = SameDiff.create(); SameDiff sd = SameDiff.create()) {
            // The eager reference never compiles a plan: ground truth is the op-by-op native path,
            // never another DSP/Triton path, so a shared bug in both sides cannot hide itself.
            reference.setDspAutoCompileEnabled(false);
            reference.setDspNativeAutoCompileEnabled(false);
            SDVariable refX = reference.placeHolder("x", dtype, ROWS, COLS);
            buildChain(reference, refX, dtype);

            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getEnvironment().allowHelpers(false);
            Nd4j.getEnvironment().setTritonSectionFusion(true);
            Nd4j.getEnvironment().setTritonFusionScoring(false);
            Nd4j.getEnvironment().setTritonTf32Enabled(false);
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(DspDiagnostics.COMPILE | DspDiagnostics.FUSION);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            SDVariable x = sd.placeHolder("x", dtype, ROWS, COLS);
            buildChain(sd, x, dtype);
            sd.setOutputs("out");
            sd.setGraphExecutionMode(GraphExecutionMode.TRITON);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                String context = dtype + " iteration=" + iteration;
                try (INDArray input = stepInput(dtype, iteration)) {
                    // The op-by-op native kernels (helpers off): with helpers on, sigmoid is oneDNN's eltwise_logistic.
                    INDArray expected = NativeKernelReference.compute(
                            () -> reference.output(Map.of("x", input), "out").get("out"));
                    INDArray actual = sd.output(Map.of("x", input), "out").get("out");
                    assertEquals(dtype, actual.dataType(), context + ": dtype");
                    double[] e = expected.castTo(DataType.DOUBLE).data().asDouble();
                    double[] a = actual.castTo(DataType.DOUBLE).data().asDouble();
                    for (int i = 0; i < e.length; i++) {
                        assertEquals(Double.doubleToLongBits(e[i]), Double.doubleToLongBits(a[i]),
                                context + ": fused chain is not bit-exact at " + i);
                    }
                }
            }
            assertTritonExecution(sd.dsp(), dtype + " fused chain", "fused_elementwise_chain",
                    DspDiagnostics.getJsonReport());
        } finally {
            DspDiagnostics.setLevel(previousLevel);
            DspDiagnostics.setCategories(previousMask);
            Nd4j.getEnvironment().setTritonTf32Enabled(previousTf32);
            Nd4j.getEnvironment().setTritonFusionScoring(previousFusionScoring);
            Nd4j.getEnvironment().setTritonSectionFusion(previousSectionFusion);
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * Unlike {@code TritonMixedPrecisionParityTest#assertTritonExecution}'s {@code opUnderTest}
     * (a literal single op that really does appear verbatim as an {@code opName} in the audit),
     * {@code "fused_elementwise_chain"} is a conceptual/diagnostic label for the DSP's op-fusion
     * pass (FusionPass.cpp's {@code commitFusedRun}), which marks the chain's head slot in-place
     * via {@code fusedChain.isFusedChainHead=true} -- it never renames any slot's {@code opName}.
     * The compilation audit always lists each chain member under its own original op name
     * (multiply/sigmoid/subtract/tanh/divide for {@link #buildChain}'s expression) on every
     * backend, CPU/OneDnn/OpenVino included; {@code FusedElementwiseChainDspParityTest} (the
     * CPU/generic-DSP sibling of this contract) never attempts an {@code opName=="fused_elementwise_chain"}
     * match either, for the same reason. So this asserts that every member of the known chain
     * shape is present and Triton-compiled, instead of searching an audit for a literal op name
     * that structurally never exists there.
     */
    private static final String[] CHAIN_MEMBER_OPS = {"multiply", "sigmoid", "subtract", "tanh", "divide"};

    private static void assertTritonExecution(DspHandle handle, String context, String opUnderTest,
                                               String diagnosticJson) {
        assertTrue(handle.isCompiled(), context + ": plan never compiled");
        assertEquals(0, handle.lastExecSegmentsFailed(), context);
        Map<String, Boolean> chainMemberCompiled = new HashMap<>();
        for (String member : CHAIN_MEMBER_OPS) chainMemberCompiled.put(member, false);
        List<String> audits = new ArrayList<>();
        for (int i = 0; i < handle.numSegments(); i++) {
            assertFalse(handle.isSegmentCaptureFailed(i), context + " segment " + i);
            String audit = handle.segmentCompilationAudit(i);
            audits.add(audit);
            for (String member : CHAIN_MEMBER_OPS) {
                Pattern auditEntry = Pattern.compile(
                        "\"opName\":\"" + Pattern.quote(member) + "\",\"wasCompiled\":(true|false)");
                Matcher matcher = auditEntry.matcher(audit);
                while (matcher.find()) {
                    assertTrue(handle.segmentCompiledBackend(i).contains("Triton")
                                    && Boolean.parseBoolean(matcher.group(1)),
                            context + ": " + member + " in segment " + i + " was not compiled by Triton. Audit: "
                                    + audit + " Compile decisions: " + compileDecisions(diagnosticJson));
                    chainMemberCompiled.put(member, true);
                }
            }
        }
        for (String member : CHAIN_MEMBER_OPS) {
            assertTrue(chainMemberCompiled.get(member), context + ": " + member
                    + " (expected member of the " + opUnderTest + " chain) has no Triton compilation audit entry."
                    + " Audits: " + audits + " Compile decisions: " + compileDecisions(diagnosticJson));
        }
    }

    private static List<String> compileDecisions(String diagnosticJson) {
        List<String> decisions = new ArrayList<>();
        if (diagnosticJson == null) return decisions;
        Matcher matcher = COMPILE_DECISION.matcher(diagnosticJson);
        while (matcher.find()) {
            decisions.add(matcher.group());
        }
        return decisions;
    }
}
