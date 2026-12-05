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
package org.nd4j.autodiff.samediff.dsp;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.DspPlanCompilation;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.FoldMagnitude;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.FoldUlp;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.LaneUnderTest;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.MatmulContractionBound;
import org.eclipse.deeplearning4j.tests.extensions.DiagnosticsProperties;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.api.ops.impl.shape.Concat;
import org.nd4j.linalg.api.ops.impl.layers.convolution.BatchNorm;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2D.Divisor;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2D.Pooling2DType;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv3DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv3DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.linalg.api.ops.impl.transforms.Pad;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FModOp;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Environment;
import org.eclipse.deeplearning4j.nd4j.NativeKernelReference;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * DSP + OpenVINO accuracy isolation tests.
 *
 * Builds small self-contained SameDiff graphs, runs them with DSP+OpenVINO
 * (AUTO mode) and without DSP (EAGER mode), and compares outputs numerically.
 * Each test isolates a single op pattern to pinpoint where accuracy diverges.
 *
 * <p>ADR-0184: OpenVINO is a delegation lane. It takes an operation by translating it onto an opset op, or it
 * declines the operation; it computes nothing itself and hosts no native region. A test of an operation the lane
 * takes asserts that OpenVINO owns the segment and that every operation compiled into its island
 * ({@link #assertHostedByOpenVino}). A test of an operation the opset has no exact op for (a floating product, the
 * coupled variance fold, expm1, atan2, erfc, an unmapped pooling), or whose opset op is not native's function (round
 * and fmod, which the plugin computes with formulas other than roundf and fmodf, and erf, an absolute-error
 * polynomial), asserts that the lane declined it: AUTO
 * places the range natively ({@link #assertNativeRangeDeclined}), a pin of it is refused with the lane's stated
 * reason ({@link #assertPinRefused}), and the value is native's, bit for bit. {@code exp} and {@code tanh} are named
 * opset ops the lane always admits; no ULP bound is declared yet for the plugin's JIT polynomial emitters, so their
 * ordinary-range values are held to native's bits until one is, and their clamp-edge differences are reported
 * ({@link #reportEdgeDifferences}).
 *
 * <p>Run a single test:
 * <pre>
 * cd platform-tests && mvn test \
 *   -Dtest=DspOpenVinoAccuracyTest#testMatmulChain \
 *   -Dbackend.artifactId=nd4j-native \
 *   2>&1 | tee /tmp/ov-accuracy.log
 * </pre>
 */
@Slf4j
@DisplayName("DSP OpenVINO Accuracy Isolation Tests")
@Tag("dsp")
public class DspOpenVinoAccuracyTest {

    // Warm up + freeze iterations: 2 warmup + multiple frozen to catch drift
    private static final int WARMUP_ITERS = 2;
    private static final int FROZEN_ITERS = 5;
    private static final String OPENVINO = "OpenVINO";

    private DiagnosticsProperties diagnosticsProperties;

    /**
     * The refusal the last {@link #runDspPinnedToOpenVino} pin was answered with, or {@code null} when every segment
     * was pinned. A segment that holds nothing the lane takes holds no island, so its pin is refused ("does not admit
     * the segment", never a profitability refusal) and the segment keeps running wherever else it is admitted.
     */
    private String pinRefusal;

    private static boolean isNativeBackend() {
        return Nd4j.getBackend().getClass().getName().toLowerCase().contains("native")
            || Nd4j.getBackend().getClass().getName().toLowerCase().contains("cpu");
    }

    @BeforeEach
    void setUp() {
        assumeTrue(isNativeBackend(), "OpenVINO tests require the CPU/native backend");
        // Only supply defaults: a caller diagnosing admission/compile with
        // -Dnd4j.dsp.diagnostics(.level)=... on the command line must have that
        // value survive into the test JVM. Unconditionally overwriting it here
        // silently downgraded every explicit "full" request back to "summary",
        // which suppresses real-time DSP_DIAG output (summary only dumps a ring
        // buffer at plan end) and made every requested diagnostic run silent.
        // tearDown clears only what this set, so an operator's value also survives later classes (INC-c5fa1c56be30).
        diagnosticsProperties = DiagnosticsProperties.defaults()
                .ifAbsent(ND4JSystemProperties.DSP_DIAGNOSTICS, "ALL")
                .ifAbsent(ND4JSystemProperties.DSP_DIAGNOSTICS_LEVEL, "summary");
    }

    @AfterEach
    void tearDown() {
        pinRefusal = null;
        if (diagnosticsProperties != null) {
            diagnosticsProperties.close();
            diagnosticsProperties = null;
        }
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    // ── Helpers ─────────────────────────────────────────────────────────────

    /**
     * Run the graph in EAGER mode (no DSP) to get the reference output: native's own op bodies, with vendor helpers
     * off as every lane parity test computes native (CpuMlirKernelExprLaneParityTest, MomentsCompiledLaneParityTest).
     * With helpers on, a derived delegation helper (DerivedDelegationHelper.cpp) serves the eager call instead --
     * oneDNN's batch_normalization rounds (x - mean) * invStd and then fmadds gamma and beta, which is not
     * batchnorm.cpp's order -- and the island would be held to that vendor, not to native.
     */
    private Map<String, INDArray> runEager(SameDiff sd, Map<String, INDArray> inputs, String... outputs) {
        sd.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
        InferenceSession.setDynamicShapePlanEnabled(false);
        Environment env = Nd4j.getEnvironment();
        boolean helpersWereAllowed = env.helpersAllowed();
        env.allowHelpers(false);
        try {
            return sd.output(inputs, outputs);
        } finally {
            env.allowHelpers(helpersWereAllowed);
            InferenceSession.setDynamicShapePlanEnabled(true);
        }
    }

    /** Run the graph in AUTO mode (DSP + OpenVINO) for WARMUP_ITERS + FROZEN_ITERS, return last output. */
    private Map<String, INDArray> runDsp(SameDiff sd, Map<String, INDArray> inputs, String... outputs) {
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        InferenceSession.setDynamicShapePlanEnabled(true);

        Map<String, INDArray> result = null;
        for (int i = 0; i < WARMUP_ITERS + FROZEN_ITERS; i++) {
            result = sd.output(inputs, outputs);
        }
        return result;
    }

    /**
     * OpenVINO's output against native's, held to the one rule ADR-0184 decision 5 states: native's bits, or the
     * bound the central catalog declares for {@code rows} on the OpenVINO lane. A row with no declared bound (every
     * row the opset computes exactly, and every transcendental the catalog declares no OpenVINO bound for) is
     * compared bit for bit; no tolerance is stated here. A vendor contraction goes to {@link #assertOutputWithinMatmul}
     * or {@link #assertOutputWithinContraction} instead.
     */
    private void assertOutputsMatch(String testName,
                                    Map<String, INDArray> expected,
                                    Map<String, INDArray> actual,
                                    String... rows) {
        for (String key : expected.keySet()) {
            INDArray act = actual.get(key);
            assertNotNull(act, testName + ": missing output '" + key + "' from DSP run");
            KernelCatalogComparison.assertLaneMatchesNative(LaneUnderTest.OPENVINO, List.of(rows),
                    testName + " output '" + key + "'", expected.get(key), act);
        }
    }

    /**
     * An attention output the lane computed against native's. Attention is two contractions around a softmax and the
     * vendor keeps its own K order and sum order, so the central attention bound over the operands the lane was fed
     * applies ({@link MatmulContractionBound#attentionBound}, with the lane's declared share of {@code exp}, {@link
     * MatmulContractionBound#vendorExpUlp}) -- the rule OpenVinoAttentionParityTest holds the fused form to. Q, K and
     * V are fed as {@code q}, {@code k}, {@code v} in BSHD; the bound takes them head-major.
     */
    private static void assertOutputsWithinAttentionBound(String testName, String row, Map<String, INDArray> inputs,
                                                          double scale, Map<String, INDArray> expected,
                                                          Map<String, INDArray> actual) {
        final INDArray q = inputs.get("q");
        final double applied = scale > 0.0 ? scale : 1.0 / Math.sqrt(q.size(3));
        for (String key : expected.keySet()) {
            INDArray exp = expected.get(key);
            INDArray act = actual.get(key);
            assertNotNull(act, testName + ": missing output '" + key + "' from DSP run");
            INDArray bound = MatmulContractionBound.attentionBound(headMajor(q), headMajor(inputs.get("k")),
                    headMajor(inputs.get("v")), null, applied, MatmulContractionBound.unitRoundoff(q.dataType()),
                    MatmulContractionBound.vendorExpUlp(LaneUnderTest.OPENVINO, row, q.dataType()))
                    .permute(0, 2, 1, 3).dup('c');
            assertOutputWithin(testName + " output '" + key + "'", exp, act, bound);
        }
    }

    /** {@code [B, S, H, D]} as {@code [B, H, S, D]} in DOUBLE, the layout of {@link MatmulContractionBound#attentionBound}. */
    private static INDArray headMajor(INDArray bshd) {
        return bshd.castTo(DataType.DOUBLE).permute(0, 2, 1, 3).dup('c');
    }

    /** Shape and dtype agree, then {@code bound} holds at every element ({@link MatmulContractionBound#assertWithin}). */
    private static void assertOutputWithin(String context, INDArray expected, INDArray actual, INDArray bound) {
        assertTrue(expected.dataType() == actual.dataType() && expected.equalShapes(actual),
                context + ": expected " + expected.dataType() + Arrays.toString(expected.shape()) + ", got "
                        + actual.dataType() + Arrays.toString(actual.shape()));
        MatmulContractionBound.assertWithin(context, expected, actual, bound);
    }

    /**
     * {@code alpha * (x @ y) + addends} on the vendor's GEMM: the summation order is the OpenVINO lane's own, so the value is
     * held to native's by the lane's DECLARED contraction ULP ({@link KernelCatalogComparison#assertContractionBound},
     * the contracted extent as K) — the envelope alone is ADR-0184 §5's ceiling, never a lane's tolerance.
     */
    private static void assertOutputWithinMatmul(String testName, String key, Map<String, INDArray> expected,
                                                 Map<String, INDArray> actual, INDArray x, INDArray y, double alpha,
                                                 INDArray... addends) {
        assertTrue(expected.get(key).dataType() == actual.get(key).dataType()
                        && expected.get(key).equalShapes(actual.get(key)),
                testName + " output '" + key + "': shape or dtype differs from native");
        KernelCatalogComparison.assertContractionBound(LaneUnderTest.OPENVINO, DataType.FLOAT,
                testName + " output '" + key + "'", x, y, alpha, expected.get(key), actual.get(key), addends);
    }

    /**
     * A convolution-family or tensor contraction on the vendor's primitive, held to native's by the central contraction
     * envelope ({@link KernelCatalogComparison#assertConvolutionContractionBound}). The operands and arguments are
     * those of the op that produces {@code key} in {@code sd}, so the envelope is derived from the call the lane ran.
     */
    private static void assertOutputWithinContraction(String testName, SameDiff sd, String key,
                                                      Map<String, INDArray> inputs, Map<String, INDArray> expected,
                                                      Map<String, INDArray> actual) {
        DynamicCustomOp op = (DynamicCustomOp) sd.getVariableOutputOp(key);
        SDVariable[] args = op.args();
        INDArray[] operands = new INDArray[args.length];
        for (int i = 0; i < args.length; i++) {
            INDArray fed = inputs.get(args[i].name());
            operands[i] = fed != null ? fed : args[i].getArr();
        }
        assertTrue(expected.get(key).dataType() == actual.get(key).dataType()
                        && expected.get(key).equalShapes(actual.get(key)),
                testName + " output '" + key + "': shape or dtype differs from native");
        // The OpenVINO lane is under test here (ADR-0184 decision 5): its DECLARED contraction ULP bounds the
        // value, clamped to the envelope — the envelope alone is the ceiling, never a lane's tolerance.
        KernelCatalogComparison.assertEngineConvolutionContractionBound(LaneUnderTest.OPENVINO,
                op.opName(), op.iArgs(), op.bArgs(), DataType.FLOAT, testName + " output '" + key + "'",
                operands, expected.get(key), actual.get(key), 0);
    }

    /**
     * Compare two output maps for raw-bit equality: no tolerance at all. Used where the lane
     * declined the operation, so the DSP path runs it natively -- the same native kernel
     * runEager calls, invoked through the plan instead of eagerly -- and expected and actual
     * must be the literal same bits, not merely numerically close. A failure here means the
     * operation did NOT take that path (e.g. the lane compiled an approximation of it, or it
     * ran through a different native entry point that rounds differently).
     */
    private void assertOutputsBitExact(String testName,
                                       Map<String, INDArray> expected,
                                       Map<String, INDArray> actual) {
        for (String key : expected.keySet()) {
            INDArray exp = expected.get(key);
            INDArray act = actual.get(key);
            assertNotNull(act, testName + ": missing output '" + key + "' from DSP run");

            assertTrue(exp.equalShapes(act),
                    String.format("%s output '%s': shape mismatch — expected %s got %s",
                            testName, key, Arrays.toString(exp.shape()),
                            Arrays.toString(act.shape())));

            INDArray expFlat = exp.dup().reshape(-1);
            INDArray actFlat = act.dup().reshape(-1);
            long n = expFlat.length();
            long firstMismatch = -1;
            for (long j = 0; j < n; j++) {
                boolean bitsMatch;
                if (exp.dataType() == DataType.DOUBLE) {
                    bitsMatch = Double.doubleToRawLongBits(expFlat.getDouble(j))
                            == Double.doubleToRawLongBits(actFlat.getDouble(j));
                } else {
                    bitsMatch = Float.floatToRawIntBits(expFlat.getFloat(j))
                            == Float.floatToRawIntBits(actFlat.getFloat(j));
                }
                if (!bitsMatch) {
                    firstMismatch = j;
                    break;
                }
            }
            if (firstMismatch >= 0) {
                long lo = Math.max(0, firstMismatch - 2);
                long hi = Math.min(n, firstMismatch + 3);
                StringBuilder expStr = new StringBuilder("[");
                StringBuilder actStr = new StringBuilder("[");
                for (long j = lo; j < hi; j++) {
                    if (j > lo) { expStr.append(", "); actStr.append(", "); }
                    expStr.append(expFlat.getDouble(j));
                    actStr.append(actFlat.getDouble(j));
                }
                expStr.append("]");
                actStr.append("]");
                log.error("{} BIT-EXACT FAILURE output '{}': first mismatch at index {}", testName, key, firstMismatch);
                log.error("  expected around [{}]: {}", firstMismatch, expStr);
                log.error("  actual   around [{}]: {}", firstMismatch, actStr);
                fail(String.format("%s output '%s': not raw-bit equal — first mismatch at index %d "
                                + "(expected %s got %s), expected %s got %s",
                        testName, key, firstMismatch, expFlat.getDouble(firstMismatch), actFlat.getDouble(firstMismatch),
                        expStr, actStr));
            }
        }
    }

    /**
     * An edge grid (clamp boundaries, saturation points) the lane computes with its own evaluator: shape and dtype must
     * agree with native's, and every element whose bits differ is printed as a {@code REPORTED_DIFFERENCE} line. Edge
     * values are reported differences, never a decline and never a failure; the ordinary range is asserted by the
     * sibling test through {@link #assertOutputsMatch}.
     */
    private static void reportEdgeDifferences(String testName,
                                              Map<String, INDArray> expected,
                                              Map<String, INDArray> actual) {
        for (String key : expected.keySet()) {
            INDArray exp = expected.get(key);
            INDArray act = actual.get(key);
            assertNotNull(act, testName + ": missing output '" + key + "' from DSP run");
            assertTrue(exp.dataType() == act.dataType() && exp.equalShapes(act),
                    testName + " output '" + key + "': expected " + exp.dataType() + Arrays.toString(exp.shape())
                            + ", got " + act.dataType() + Arrays.toString(act.shape()));
            INDArray expFlat = exp.dup().reshape(-1);
            INDArray actFlat = act.dup().reshape(-1);
            for (long j = 0; j < expFlat.length(); j++) {
                double e = expFlat.getDouble(j);
                double a = actFlat.getDouble(j);
                if (Double.doubleToRawLongBits(e) != Double.doubleToRawLongBits(a)) {
                    System.out.println("REPORTED_DIFFERENCE openvino " + testName + " output '" + key + "' index " + j
                            + ": native " + e + ", lane " + a);
                }
            }
        }
    }

    /**
     * The pin the last {@link #runDspPinnedToOpenVino} asked for was refused (ADR-0184): the operation is one the
     * lane declines, so the segment that holds it holds no island, and the plan refused to host it on OpenVINO with
     * the lane's own reason. Each {@code reason} fragment is a piece of the vendor reason the lane states for the
     * operation (an opset that has no such op); the refusal never names profitability, which a
     * pinned segment skips. The segment keeps running wherever else it is admitted, so the caller still holds the
     * value to native's.
     */
    private void assertPinRefused(String testName, DspHandle handle, String... reason) {
        assertNotNull(pinRefusal, testName + ": every segment was pinned to OpenVINO, so the lane took an operation "
                + "the opset has no exact op for");
        for (String fragment : reason) {
            assertTrue(pinRefusal.contains(fragment),
                    testName + ": the pin refusal does not state the vendor reason (" + fragment + "): " + pinRefusal);
        }
        for (int i = 0; i < handle.numSegments(); i++) {
            assertFalse(handle.segmentCompiledBackend(i).contains(OPENVINO),
                    testName + ": segment " + i + " is owned by OpenVINO although the lane declined its pin: "
                            + handle.segmentCompilationAudit(i));
        }
    }

    /**
     * Confirms every operation of the plan was translated onto opset ops inside an OpenVINO island
     * (an ov::Model node of an island compile) and none was left to run natively beside it.
     * {@code segmentCompiledBackend(0).contains("OpenVINO")} alone cannot tell the two apart: OpenVINO
     * owns a segment in which it declined an operation too. OpenVinoGraphBackend.cpp's
     * {@code CompilationAuditEntry} (GraphBackend.h) sets {@code wasCompiled=false} only for an
     * operation the lane declined and the plan runs natively ({@code isNativeHandled=true}, with the
     * lane's decline text as its reason; the lane supplies no native region of its own); an
     * island-compiled entry always gets {@code wasCompiled=true} -- so a clean per-segment audit with
     * no {@code "wasCompiled":false} entry is proof every operation took the OpenVINO translation.
     */
    private void assertCompiledInIsland(String testName, DspHandle handle) {
        StringBuilder combinedAudit = new StringBuilder();
        for (int i = 0; i < handle.numSegments(); i++) {
            String audit = handle.segmentCompilationAudit(i);
            if (audit != null) combinedAudit.append(audit).append('\n');
        }
        String audit = combinedAudit.toString();
        assertFalse(audit.isEmpty(),
                testName + ": no compilation audit was recorded for any segment, so no operation is "
                        + "shown to have compiled into an OpenVINO island");
        assertFalse(audit.contains("\"wasCompiled\":false"),
                testName + ": an operation did not translate onto the opset and runs natively beside "
                        + "the island (the lane declined it). Audit: " + audit);
    }

    /**
     * The lane took the whole plan (ADR-0184): OpenVINO owns the first segment and every operation is compiled into
     * its island ({@link #assertCompiledInIsland}). The case is one the opset computes (exactly, or for a transcendental
     * op with the plugin's own evaluator), so an operation the lane declined is a defect of the lane, not an outcome.
     */
    private void assertHostedByOpenVino(String testName, DspHandle handle) {
        assertTrue(handle.numSegments() > 0,
                testName + ": no DSP segment was compiled, so the operation ran outside DSP");
        assertTrue(handle.segmentCompiledBackend(0).contains(OPENVINO),
                testName + ": OpenVINO must own the segment of an operation the opset computes, got "
                        + handle.segmentCompiledBackend(0));
        assertCompiledInIsland(testName, handle);
    }

    /**
     * A case whose admission the dispatcher decides from the shape of the plan (an empty reduced axis, a contraction
     * with a normalization prologue): the lane either takes the whole plan or declines it, and the test holds the value
     * to native's either way. What it may never do is own a segment and leave one of its operations to run natively
     * beside the island, which would be a native region the lane no longer supplies: an OpenVINO-owned segment must
     * pass {@link #assertCompiledInIsland}, and any other segment is the native range the decline left behind.
     */
    private void assertTakenWholeOrDeclined(String testName, DspHandle handle) {
        assertTrue(handle.numSegments() > 0,
                testName + ": no DSP segment was compiled, so the operation ran outside DSP");
        for (int i = 0; i < handle.numSegments(); i++) {
            if (handle.segmentCompiledBackend(i).contains(OPENVINO)) {
                assertCompiledInIsland(testName + " (segment " + i + ")", handle);
                return;
            }
        }
    }

    /**
     * ADR-0184: a range every member of which the lane declines is a native range. The delegation lane
     * computes nothing there and supplies no native region to stand in for it, so the central dispatcher
     * runs the ops natively and, under AUTO, the segment reports {@code FunctionalReplay}, not OpenVINO.
     * The opset has no op for the coupled MOMENTS fold of reduce_variance / reduce_stdev, or for an unmapped
     * pooling (an AvgPool with dilation or an undivided window sum), so a segment holding only one of those is such
     * a range. A fold's order is not such a reason: no route declines on it (NumericsPermission.h), and a lane that
     * folds in its library's own order is held to the fold envelope instead (see testReduceProdExplicitAxes). A caller that selects the lane for the range itself (a segment
     * override, {@code GraphBackendRequest::capabilityOnly}) is refused: see {@link #runDspPinnedToOpenVino}.
     */
    /**
     * Verifies OpenVINO refused the pin with its stated vendor reason and does not own any segment, and holds
     * the segment's output to whichever backend hosted it after OpenVINO declined: {@code OneDNN Graph} within its
     * catalog-declared bound (since {@code setBackendPriority(OPENVINO)} ranks OpenVINO first while leaving other
     * delegation lanes available), or native {@code FunctionalReplay} bit-exact.
     */
    private void assertDeclinedByOpenVino(String testName,
                                          String row,
                                          Map<String, INDArray> expected,
                                          Map<String, INDArray> actual,
                                          DspHandle handle,
                                          String... reason) {
        assertPinRefused(testName, handle, reason);
        assertTrue(handle.numSegments() > 0,
                testName + ": no DSP segment was compiled after OpenVINO declined");
        String backend = handle.segmentCompiledBackend(0);
        if (backend.contains("OneDNN Graph")) {
            for (String key : expected.keySet()) {
                INDArray act = actual.get(key);
                assertNotNull(act, testName + ": missing output '" + key + "' from DSP run");
                KernelCatalogComparison.assertLaneMatchesNative(LaneUnderTest.ONEDNN_GRAPH, List.of(row),
                        testName + " output '" + key + "'", expected.get(key), act);
            }
        } else {
            assertOutputsBitExact(testName, expected, actual);
            assertNativeRangeDeclined(testName, handle);
        }
    }

    /**
     * Composed contraction + attention bound for {@code y = x + attn(q, k, v) @ wo} where {@code q} (and optionally
     * {@code k}, {@code v}) come from {@code rmsNorm(x, gamma, eps) @ W}. Every term is derived from
     * {@link MatmulContractionBound} (unit roundoff and the OpenVINO lane's declared exp ULP); no ad-hoc epsilon.
     */
    private static INDArray transformerBlockBound(INDArray x, INDArray gamma, INDArray wq, INDArray wk, INDArray wv,
                                                  INDArray wo, INDArray qRef, INDArray kRef, INDArray vRef,
                                                  INDArray attnRef, double scale, double eps) {
        final double u = MatmulContractionBound.unitRoundoff(DataType.FLOAT);
        final double expUlp = MatmulContractionBound.vendorExpUlp(
                LaneUnderTest.OPENVINO, "dot_product_attention_v2", DataType.FLOAT);
        final int batch = (int) qRef.size(0);
        final int seqQ = (int) qRef.size(1);
        final int heads = (int) qRef.size(2);
        final int headDim = (int) qRef.size(3);
        final int dim = heads * headDim;

        INDArray qErr = MatmulContractionBound.rmsNormLinearBound(x, gamma, wq, eps, u)
                .reshape(batch, seqQ, heads, headDim);
        INDArray kErr = wk == null ? Nd4j.zeros(DataType.DOUBLE, kRef.shape())
                : MatmulContractionBound.rmsNormLinearBound(x, gamma, wk, eps, u).reshape(kRef.shape());
        INDArray vErr = wv == null ? Nd4j.zeros(DataType.DOUBLE, vRef.shape())
                : MatmulContractionBound.rmsNormLinearBound(x, gamma, wv, eps, u).reshape(vRef.shape());

        INDArray qH = headMajor(qRef);
        INDArray kH = headMajor(kRef);
        INDArray vH = headMajor(vRef);
        INDArray attnErr = MatmulContractionBound.attentionBound(qH, kH, vH, null, scale, u, expUlp)
                .permute(0, 2, 1, 3).dup('c');

        // Propagate upstream Q/K/V contraction error into attention output:
        //   |delta(scores)| <= scale * (|qErr| @ |K|^T + |Q| @ |kErr|^T),
        //   softmax weight sensitivity <= 2 * rowMax(|delta(scores)|),
        //   output sensitivity <= vErrMax + 2 * rowMax(|delta(scores)|) * vMax.
        INDArray qErrH = qErr.permute(0, 2, 1, 3).dup('c');
        INDArray kErrH = kErr.permute(0, 2, 1, 3).dup('c');
        INDArray vErrH = vErr.permute(0, 2, 1, 3).dup('c');
        INDArray absQ = Transforms.abs(qH, true);
        INDArray absK = Transforms.abs(kH, true);
        INDArray absV = Transforms.abs(vH, true);
        INDArray logitErr = Nd4j.matmul(qErrH, absK.permute(0, 1, 3, 2))
                .addi(Nd4j.matmul(absQ, kErrH.permute(0, 1, 3, 2)))
                .muli(scale);
        INDArray maxLogitErr = logitErr.max(true, 3); // [B, H, seqQ, 1]
        INDArray vMax = absV.max(true, 2);            // [B, H, 1, D]
        INDArray vErrMax = vErrH.max(true, 2);        // [B, H, 1, D]
        INDArray upstreamAttnErr = maxLogitErr.mul(vMax).muli(2.0).addi(vErrMax)
                .permute(0, 2, 1, 3).dup('c');
        INDArray totalAttnErr = attnErr.addi(upstreamAttnErr).reshape(batch * seqQ, dim);

        INDArray attnFlat = attnRef.reshape(batch * seqQ, dim);
        INDArray attnMag = Transforms.abs(attnFlat, false).castTo(DataType.DOUBLE).addi(totalAttnErr);
        INDArray projErr = MatmulContractionBound.bound(attnMag, wo, 1.0)
                .addi(totalAttnErr.mmul(Transforms.abs(wo.castTo(DataType.DOUBLE), true)))
                .reshape(batch, seqQ, dim);
        // Residual add y = x + proj: one rounding on each side over |x| + |proj|.
        INDArray projRef = attnFlat.castTo(DataType.DOUBLE).mmul(wo.castTo(DataType.DOUBLE)).reshape(batch, seqQ, dim);
        INDArray residualAddErr = Transforms.abs(x.castTo(DataType.DOUBLE), true)
                .addi(Transforms.abs(projRef, true)).muli(2.0 * u);
        return projErr.addi(residualAddErr);
    }

    private void assertNativeRangeDeclined(String testName, DspHandle handle) {
        assertTrue(handle.numSegments() > 0,
                testName + ": no DSP segment was compiled; the lane's decline leaves the range to native "
                        + "execution inside a DSP segment, it does not remove the segment");
        assertTrue(handle.segmentCompiledBackend(0).contains("FunctionalReplay"),
                testName + ": the lane declines every member of this segment, so the plan runs the ops "
                        + "natively (FunctionalReplay), got " + handle.segmentCompiledBackend(0));
    }

    /**
     * Runs the graph in AUTO mode, then pins every compiled segment to OpenVINO with a segment
     * override (the same API {@code OpenVinoIntegerBoolReductionParityTest} uses) and executes
     * the remaining WARMUP_ITERS + FROZEN_ITERS - 1 times. A segment override makes the request
     * {@code capabilityOnly}, so the profitability floor does not apply and OpenVINO hosts whatever
     * range it admits. A segment that holds nothing the lane takes holds no island: its pin is
     * refused with the lane's reason, the refusal is recorded in {@link #pinRefusal} (checked here to
     * be an admission refusal, never swallowed), and the segment runs natively for the rest of the run.
     */
    private Map<String, INDArray> runDspPinnedToOpenVino(SameDiff sd,
                                                         Map<String, INDArray> inputs,
                                                         String... outputs) {
        pinRefusal = null;
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        InferenceSession.setDynamicShapePlanEnabled(true);

        Map<String, INDArray> result = sd.output(inputs, outputs);
        DspHandle handle = sd.dsp();
        assertTrue(handle.numSegments() > 0, "no DSP segment was compiled");
        handle.setBackendPriority(OPENVINO);
        assertTrue(handle.availableBackends().contains(OPENVINO),
                "OpenVINO lane unavailable: " + handle.availableBackends());
        for (int i = 0; i < handle.numSegments(); i++) {
            try {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, OPENVINO);
                handle.invalidateSegmentCache(i);
            } catch (IllegalStateException declined) {
                String message = String.valueOf(declined.getMessage());
                assertTrue(message.contains("does not admit the segment"), "wrong pin refusal: " + message);
                assertFalse(message.contains("not worth compiling"),
                        "a pinned segment declined on profitability, not on what the opset lacks: " + message);
                if (pinRefusal == null) pinRefusal = message;
            }
        }
        for (int i = 1; i < WARMUP_ITERS + FROZEN_ITERS; i++) {
            result = sd.output(inputs, outputs);
        }
        return result;
    }

    // ── Test 1: Simple matmul chain ─────────────────────────────────────────

    /**
     * x -> matmul(W0) -> relu -> matmul(W1) -> output
     * Exercises: matmul, relu — basic ops that OpenVINO should handle perfectly.
     */
    @Test
    void testMatmulChain() {
        int batch = 1, inDim = 128, hidden = 256;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, inDim);
        SDVariable w0 = sd.var("w0", Nd4j.randn(DataType.FLOAT, inDim, hidden).muli(0.02));
        SDVariable w1 = sd.var("w1", Nd4j.randn(DataType.FLOAT, hidden, inDim).muli(0.02));
        SDVariable h = sd.nn.relu("h", sd.mmul("mm0", x, w0), 0);
        SDVariable y = sd.mmul("y", h, w1);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, inDim));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        // Two vendor contractions around an exact relu: the first envelope bounds the hidden values, the relu is
        // 1-Lipschitz so it passes that envelope on, and the second contraction adds its own over the hidden values
        // widened by it (the chained-contraction rule PeftMatmulBound states).
        INDArray stage0 = MatmulContractionBound.bound(inputs.get("x"), w0.getArr(), 1.0);
        INDArray hiddenMagnitude = Transforms.abs(Transforms.relu(inputs.get("x").mmul(w0.getArr()), true), false)
                .castTo(DataType.DOUBLE).addi(stage0);
        INDArray stage1 = MatmulContractionBound.bound(hiddenMagnitude, w1.getArr(), 1.0)
                .addi(stage0.mmul(Transforms.abs(w1.getArr().castTo(DataType.DOUBLE), true)));
        assertOutputWithin("testMatmulChain output 'y'", expected.get("y"), actual.get("y"), stage1);

        DspHandle handle = sd.dsp();
        assertTrue(handle.numSegments() > 0, "OpenVINO test produced no DSP segments");
        assertTrue(handle.segmentCompiledBackend(0).contains("OpenVINO"),
                "AUTO x86 priority did not select OpenVINO: "
                        + handle.segmentCompiledBackend(0));
    }

    // ── Test: repeat (np.repeat semantics, non-uniform counts) ─────────────

    /**
     * Native repeat(input, iArgs=[repeats..., axis]) is np.repeat, not whole-array
     * tiling. Uses a non-uniform per-position repeat count along axis 0 so the
     * OpenVINO lowering's expanded-index Gather is exercised on more than the
     * broadcast (uniform-count) case.
     */
    @Test
    void testRepeat() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 4);
        SDVariable repeats = sd.constant(Nd4j.createFromArray(new int[]{2, 1, 3}));
        SDVariable y = sd.repeat("y", x, repeats, 0);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testRepeat", expected, actual);

        DspHandle handle = sd.dsp();
        assertTrue(handle.numSegments() > 0, "repeat test produced no DSP segments");
        assertTrue(handle.segmentCompiledBackend(0).contains("OpenVINO"),
                "repeat did not compile via OpenVINO: " + handle.segmentCompiledBackend(0));
        assertCompiledInIsland("testRepeat", handle);
    }

    // ── Test: pad (CONSTANT mode, asymmetric padding, nonzero pad value) ───

    @Test
    void testPadConstant() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 5);
        SDVariable paddings = sd.constant(Nd4j.createFromArray(new int[]{1, 0, 2, 3}).reshape(2, 2));
        SDVariable y = new Pad(sd, x, paddings, Pad.Mode.CONSTANT, 7.0).outputVariable();
        sd.updateVariableNameAndReference(y, "y");
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 5));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testPadConstant", expected, actual);

        DspHandle handle = sd.dsp();
        assertTrue(handle.numSegments() > 0, "pad test produced no DSP segments");
        assertTrue(handle.segmentCompiledBackend(0).contains("OpenVINO"),
                "pad (CONSTANT) did not compile via OpenVINO: " + handle.segmentCompiledBackend(0));
        assertCompiledInIsland("testPadConstant", handle);
    }

    // ── Test: mirror_pad (SYMMETRIC mode) ───────────────────────────────────

    /**
     * MirrorPad has no typed SameDiff convenience constructor that wires a
     * compile-time-known paddings array the way the native op expects (its
     * only public constructor is the no-arg TF-import one), so this uses the
     * generic {@code SameDiff#dynamic} op-invocation entry point to invoke the
     * already-registered native op "mirror_pad" by name -- the same mechanism
     * the framework itself uses for ops without a hand-written typed wrapper.
     * Native contract (mirrorPad.cpp): 2 inputs (input, paddings[rank,2]),
     * iArg0 = mode (0 REFLECT / nonzero SYMMETRIC). SYMMETRIC is used here
     * because it includes the border and tolerates pad sizes up to dim size.
     */
    @Test
    void testMirrorPadSymmetric() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 6);
        SDVariable paddings = sd.constant(Nd4j.createFromArray(new int[]{0, 0, 2, 2}).reshape(2, 2));
        SDVariable y = sd.dynamic("mirror_pad", Arrays.asList(x, paddings),
                Arrays.asList(1L), Collections.emptyList(), Collections.emptyList(),
                Collections.emptyList(), Collections.emptyList())[0];
        sd.updateVariableNameAndReference(y, "y");
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 6));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testMirrorPadSymmetric", expected, actual);

        DspHandle handle = sd.dsp();
        assertTrue(handle.numSegments() > 0, "mirror_pad test produced no DSP segments");
        assertTrue(handle.segmentCompiledBackend(0).contains("OpenVINO"),
                "mirror_pad (SYMMETRIC) did not compile via OpenVINO: " + handle.segmentCompiledBackend(0));
        assertCompiledInIsland("testMirrorPadSymmetric", handle);
    }

    // ── Test: tensormmul / tensordot with a transpose flag ──────────────────

    /**
     * Exercises the tensorDot compose branch (permute+reshape+2D MatMul+reshape
     * +optional transposeC), including a nontrivial
     * transposeB so the full-axis-reversal helper is exercised, not only the
     * identity-shape fast path.
     *
     * <p>Per tensormmul.cpp's own contract ("a transposed array has its axes
     * reversed (numpy's .T), and the contracted axes refer to the transposed
     * inputs"), dimensionsY indexes y AFTER the full-reverse transpose, not
     * y's original axes. y is [4,3,5]; transposed it is [5,3,4]. To contract
     * the same logical dims as dimensionsX={1,2} (sizes 3,4), dimensionsY
     * must be {1,2} (sizes 3,4 on the transposed shape) -- {1,0} would pair
     * x's size-4 axis against the transposed tensor's size-5 axis.
     */
    @Test
    void testTensorMmulTransposed() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, 4, 3, 5);
        SDVariable z = sd.tensorMmul("z", x, y, new int[]{1, 2}, new int[]{1, 2},
                false, true, false);
        sd.setOutputs("z");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));
        inputs.put("y", Nd4j.randn(DataType.FLOAT, 4, 3, 5));

        Map<String, INDArray> expected = runEager(sd, inputs, "z");
        Map<String, INDArray> actual = runDsp(sd, inputs, "z");
        assertOutputWithinContraction("testTensorMmulTransposed", sd, "z", inputs, expected, actual);

        DspHandle handle = sd.dsp();
        assertTrue(handle.numSegments() > 0, "tensormmul test produced no DSP segments");
        assertTrue(handle.segmentCompiledBackend(0).contains("OpenVINO"),
                "tensormmul did not compile via OpenVINO: " + handle.segmentCompiledBackend(0));
    }

    // ── Test: batched_gemm with alpha scaling ───────────────────────────────

    /**
     * Exercises the batched_gemm compose branch (stack via Unsqueeze+Concat,
     * one batched MatMul, alpha*(A@B)+beta*0 via Multiply+Broadcast+Add,
     * Split+Squeeze back to per-batch outputs).
     */
    @Test
    void testBatchedGemmAlphaScale() {
        SameDiff sd = SameDiff.create();
        SDVariable a0 = sd.placeHolder("a0", DataType.FLOAT, 3, 4);
        SDVariable a1 = sd.placeHolder("a1", DataType.FLOAT, 3, 4);
        SDVariable b0 = sd.var("b0", Nd4j.randn(DataType.FLOAT, 4, 5).muli(0.1));
        SDVariable b1 = sd.var("b1", Nd4j.randn(DataType.FLOAT, 4, 5).muli(0.1));
        SDVariable alphas = sd.constant(Nd4j.create(DataType.FLOAT, 2).assign(1.5));
        SDVariable betas = sd.constant(Nd4j.create(DataType.FLOAT, 2).assign(0.0));

        SDVariable[] outs = sd.batchMmul(alphas, betas,
                new SDVariable[]{a0, a1}, new SDVariable[]{b0, b1}, false, false);
        SDVariable z = sd.concat("z", 0,
                sd.expandDims(outs[0], 0), sd.expandDims(outs[1], 0));
        sd.setOutputs("z");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("a0", Nd4j.randn(DataType.FLOAT, 3, 4));
        inputs.put("a1", Nd4j.randn(DataType.FLOAT, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, "z");
        Map<String, INDArray> actual = runDsp(sd, inputs, "z");
        for (int i = 0; i < 2; i++) {
            INDArray expectedBatch = expected.get("z").get(NDArrayIndex.point(i), NDArrayIndex.all(), NDArrayIndex.all());
            INDArray actualBatch = actual.get("z").get(NDArrayIndex.point(i), NDArrayIndex.all(), NDArrayIndex.all());
            assertTrue(expectedBatch.equalShapes(actualBatch), "testBatchedGemmAlphaScale batch " + i + ": shape differs");
            KernelCatalogComparison.assertContractionBound(LaneUnderTest.OPENVINO, DataType.FLOAT,
                    "testBatchedGemmAlphaScale batch " + i,
                    inputs.get("a" + i), (i == 0 ? b0 : b1).getArr(), 1.5, expectedBatch, actualBatch);
        }

        DspHandle handle = sd.dsp();
        assertTrue(handle.numSegments() > 0, "batched_gemm test produced no DSP segments");
        assertTrue(handle.segmentCompiledBackend(0).contains("OpenVINO"),
                "batched_gemm did not compile via OpenVINO: " + handle.segmentCompiledBackend(0));
        assertCompiledInIsland("testBatchedGemmAlphaScale", handle);
    }

    // ── Test: gather with iArgs-only indices (no indices tensor input) ─────

    /**
     * Native gather.cpp: when block.width()==1 (no second "indices" tensor
     * input at all), axis+indices are packed entirely into iArgs
     * (iArgs[0]=axis, iArgs[1..]=indices). {@code sd.gather(df, int[], axis)}
     * always materializes indices as a constant tensor input (block.width()==2),
     * so it cannot exercise this form; {@code SameDiff#dynamic} invokes the
     * registered "gather" op directly with a single input and iArgs only,
     * matching the admission branch for this form
     * ({@code inputs.size()==1 && numIArgs>=2}, reusing
     * {@code ovClampGatherAxisIndices}).
     */
    @Test
    void testGatherIArgsOnlyIndices() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 5, 3);
        SDVariable y = sd.dynamic("gather", Arrays.asList(x),
                Arrays.asList(0L, 1L, 3L, 4L), Collections.emptyList(),
                Collections.emptyList(), Collections.emptyList(), Collections.emptyList())[0];
        sd.updateVariableNameAndReference(y, "y");
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 5, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testGatherIArgsOnlyIndices", expected, actual);

        DspHandle handle = sd.dsp();
        assertTrue(handle.numSegments() > 0, "gather (iArgs-only) test produced no DSP segments");
        assertTrue(handle.segmentCompiledBackend(0).contains("OpenVINO"),
                "gather (iArgs-only indices) did not compile via OpenVINO: "
                        + handle.segmentCompiledBackend(0));
        assertCompiledInIsland("testGatherIArgsOnlyIndices", handle);
    }

    @Test
    void testGatherSingleIArgUsesScalarIndexShape() {
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 5, 3);
            SDVariable y = sd.dynamic("gather", Collections.singletonList(x), List.of(0L, 2L),
                    Collections.emptyList(), Collections.emptyList(), Collections.emptyList(), Collections.emptyList())[0];
            sd.updateVariableNameAndReference(y, "y");
            sd.setOutputs("y");
            Map<String, INDArray> inputs = Map.of("x", Nd4j.ones(DataType.FLOAT, 5, 3));
            Map<String, INDArray> expected = runEager(sd, inputs, "y");
            Map<String, INDArray> actual = runDsp(sd, inputs, "y");
            assertOutputsMatch("scalar-literal gather", expected, actual);
            assertTrue(Arrays.equals(new long[]{3}, actual.get("y").shape()));
            assertCompiledInIsland("scalar-literal gather", sd.dsp());
        }
    }

    @Test
    void testGatherIArgCheckIndicesUsesSharedGuard() {
        for (List<Long> iArgs : List.of(List.of(0L, -1L), List.of(0L, 5L), List.of(0L, -1L, 0L, 5L))) {
            try (SameDiff sd = SameDiff.create()) {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, 5, 3);
                SDVariable y = sd.dynamic("gather", Collections.singletonList(x), iArgs,
                        Collections.emptyList(), Collections.emptyList(), Collections.emptyList(), Collections.emptyList())[0];
                sd.updateVariableNameAndReference(y, "y");
                sd.setOutputs("y");
                int wrong = iArgs.size() == 4 ? 2 : 1;
                try {
                    runDsp(sd, Map.of("x", Nd4j.ones(DataType.FLOAT, 5, 3)), "y");
                    fail("checkIndices must reject literal indices before inference");
                } catch (RuntimeException failure) {
                    String diagnostic = "";
                    for (Throwable cause = failure; cause != null; cause = cause.getCause()) diagnostic += cause;
                    assertTrue(diagnostic.contains("wrong elements is " + wrong), diagnostic);
                }
            }
        }
    }

    // ── Test: concat with isAxisInLastArr lowers to a real OpenVINO Concat,
    //         with the axis resolved from the live input value at OV compile
    //         time, and the native DSP plan reshapes correctly (not stale)
    //         when the axis placeholder's value changes ────────────────────

    /**
     * Native concat.cpp: isAxisInLastArr = bArgs[0]. When true, the LAST input
     * is not data -- it is a scalar tensor holding the axis read at runtime
     * via e&lt;LongType&gt;(0). OpenVINO's ov::op::v0::Concat takes axis only
     * as a build-time int attribute, not a tensor operand, so
     * OpenVinoGraphBackend::buildIsland resolves the live axis value from the
     * slot's bound NDArray at OV compile time (resolveConcatAxisRaw) rather
     * than declining the form. {@code ovOpContractNativeReason} must not
     * treat "axis is a runtime tensor" as permanently inadmissible --
     * the ADR-0141 parity contract forbids declining when an exact
     * compile-time resolution exists.
     */
    @Test
    void testConcatAxisInLastArrLowersToOpenVino() {
        SameDiff sd = SameDiff.create();
        SDVariable x0 = sd.placeHolder("x0", DataType.FLOAT, 2, 3);
        SDVariable x1 = sd.placeHolder("x1", DataType.FLOAT, 2, 3);
        SDVariable axisTensor = sd.constant(Nd4j.scalar(1));
        Concat concatOp = new Concat(sd, new SDVariable[]{x0, x1, axisTensor}, 0);
        concatOp.addBArgument(true);
        SDVariable y = concatOp.outputVariable();
        sd.updateVariableNameAndReference(y, "y");
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x0", Nd4j.randn(DataType.FLOAT, 2, 3));
        inputs.put("x1", Nd4j.randn(DataType.FLOAT, 2, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testConcatAxisInLastArrLowersToOpenVino", expected, actual);

        DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, "testConcatAxisInLastArrLowersToOpenVino");
        assertTrue(handle.segmentCompiledBackend(0).contains("OpenVINO"),
                "concat isAxisInLastArr must now be admitted to OpenVINO (the axis is resolved "
                        + "from the live input value at OV compile time, not declined): "
                        + handle.segmentCompiledBackend(0));
    }

    /**
     * concat declares its last input as a shape-value input gated by bArgs[0]
     * (setShapeValueInputs({-1}) + setShapeValueInputsArgumentGate(0)). When
     * that input is fed by a placeholder it is an external shape control: plan
     * construction marks the slot and its consumers isDynamicShape, its segment
     * gets dynamic boundaries, and the segment key mixes the control's value.
     * Only the axis VALUE changes here (input shapes stay [2,3]/[2,3]/scalar),
     * so the plan cache key does not change; the frozen plan must re-prove the
     * shape instead of replaying it. The test drives one SameDiff instance to
     * REPLAYING with axis=0 (expect [4,3]), then changes only the axis value to
     * 1 on the same plan (expect [2,6]), with whatever backend AUTO selects.
     */
    @Test
    void testConcatAxisPlaceholderReplayAcrossShapeChange() {
        SameDiff sd = SameDiff.create();
        SDVariable x0 = sd.placeHolder("x0", DataType.FLOAT, 2, 3);
        SDVariable x1 = sd.placeHolder("x1", DataType.FLOAT, 2, 3);
        SDVariable axis = sd.placeHolder("axis", DataType.INT32);
        Concat concatOp = new Concat(sd, new SDVariable[]{x0, x1, axis}, 0);
        concatOp.addBArgument(true);
        SDVariable y = concatOp.outputVariable();
        sd.updateVariableNameAndReference(y, "y");
        sd.setOutputs("y");

        INDArray x0Val = Nd4j.randn(DataType.FLOAT, 2, 3);
        INDArray x1Val = Nd4j.randn(DataType.FLOAT, 2, 3);

        Map<String, INDArray> inputsAxis0 = new LinkedHashMap<>();
        inputsAxis0.put("x0", x0Val);
        inputsAxis0.put("x1", x1Val);
        inputsAxis0.put("axis", Nd4j.scalar(0));

        Map<String, INDArray> inputsAxis1 = new LinkedHashMap<>();
        inputsAxis1.put("x0", x0Val);
        inputsAxis1.put("x1", x1Val);
        inputsAxis1.put("axis", Nd4j.scalar(1));

        // Compute both references via native eager BEFORE touching DSP/AUTO mode --
        // runEager leaves GraphExecutionMode on SLOT_BY_SLOT, so every eager call
        // must happen before the DSP loop below sets AUTO.
        Map<String, INDArray> expectedAxis0 = runEager(sd, inputsAxis0, "y");
        Map<String, INDArray> expectedAxis1 = runEager(sd, inputsAxis1, "y");
        assertTrue(Arrays.equals(new long[]{4, 3}, expectedAxis0.get("y").shape()),
                "native eager reference: axis=0 must concat [2,3]+[2,3] to [4,3], got "
                        + Arrays.toString(expectedAxis0.get("y").shape()));
        assertTrue(Arrays.equals(new long[]{2, 6}, expectedAxis1.get("y").shape()),
                "native eager reference: axis=1 must concat [2,3]+[2,3] to [2,6], got "
                        + Arrays.toString(expectedAxis1.get("y").shape()));

        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        InferenceSession.setDynamicShapePlanEnabled(true);

        Map<String, INDArray> actualAxis0 = null;
        for (int i = 0; i < WARMUP_ITERS + FROZEN_ITERS; i++) {
            actualAxis0 = sd.output(inputsAxis0, "y");
        }
        DspPlanCompilation.requireCompiled(sd.dsp(),
                "testConcatAxisPlaceholderReplayAcrossShapeChange axis=0 warmup");
        DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING,
                "testConcatAxisPlaceholderReplayAcrossShapeChange axis=0 warmup");
        assertOutputsMatch("testConcatAxisPlaceholderReplayAcrossShapeChange(axis=0)",
                expectedAxis0, actualAxis0);

        // Same compiled/frozen plan, same input SHAPES, only the axis placeholder's
        // VALUE changes. If outputShapeDependsOnInputValues is wrongly false for this
        // slot, computeShapeKey() will not see the new axis and this replays the
        // stale axis=0 plan/shape instead of reshaping to [2,6].
        Map<String, INDArray> actualAxis1 = null;
        for (int i = 0; i < FROZEN_ITERS; i++) {
            actualAxis1 = sd.output(inputsAxis1, "y");
        }
        DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING,
                "testConcatAxisPlaceholderReplayAcrossShapeChange axis=1 after axis changed");
        assertOutputsMatch("testConcatAxisPlaceholderReplayAcrossShapeChange(axis=1)",
                expectedAxis1, actualAxis1);
    }

    /**
     * Same correctness question as
     * {@link #testConcatAxisPlaceholderReplayAcrossShapeChange}, but with
     * OpenVINO explicitly pinned as the segment backend (rather than
     * whatever AUTO naturally selects), covering a positive axis, a negative
     * axis that normalizes to the same value, and then a genuinely different
     * axis value on the same compiled plan. OpenVINO must recompile/reselect
     * its compiled model for the new axis rather than silently falling back
     * to native or replaying a stale shape.
     */
    @Test
    void testConcatAxisInLastArrOpenVinoBitExactAcrossAxisValues() {
        SameDiff sd = SameDiff.create();
        SDVariable x0 = sd.placeHolder("x0", DataType.FLOAT, 2, 3);
        SDVariable x1 = sd.placeHolder("x1", DataType.FLOAT, 2, 3);
        SDVariable axis = sd.placeHolder("axis", DataType.INT32);
        Concat concatOp = new Concat(sd, new SDVariable[]{x0, x1, axis}, 0);
        concatOp.addBArgument(true);
        SDVariable y = concatOp.outputVariable();
        sd.updateVariableNameAndReference(y, "y");
        sd.setOutputs("y");

        INDArray x0Val = Nd4j.randn(DataType.FLOAT, 2, 3);
        INDArray x1Val = Nd4j.randn(DataType.FLOAT, 2, 3);

        Map<String, INDArray> inputsPositive = new LinkedHashMap<>();
        inputsPositive.put("x0", x0Val);
        inputsPositive.put("x1", x1Val);
        inputsPositive.put("axis", Nd4j.scalar(1));

        Map<String, INDArray> inputsNegative = new LinkedHashMap<>();
        inputsNegative.put("x0", x0Val);
        inputsNegative.put("x1", x1Val);
        inputsNegative.put("axis", Nd4j.scalar(-1)); // normalizes to 1 for rank 2

        Map<String, INDArray> inputsChangedAxis = new LinkedHashMap<>();
        inputsChangedAxis.put("x0", x0Val);
        inputsChangedAxis.put("x1", x1Val);
        inputsChangedAxis.put("axis", Nd4j.scalar(0));

        // All eager references computed up front, before AUTO mode is set below.
        Map<String, INDArray> expectedPositive = runEager(sd, inputsPositive, "y");
        Map<String, INDArray> expectedNegative = runEager(sd, inputsNegative, "y");
        Map<String, INDArray> expectedChangedAxis = runEager(sd, inputsChangedAxis, "y");

        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        InferenceSession.setDynamicShapePlanEnabled(true);

        Map<String, INDArray> actualPositive = null;
        for (int i = 0; i < WARMUP_ITERS + FROZEN_ITERS; i++) {
            actualPositive = sd.output(inputsPositive, "y");
        }
        DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle,
                "testConcatAxisInLastArrOpenVinoBitExactAcrossAxisValues positive axis warmup");
        DspPlanCompilation.requireSegmentBackend(handle, "OpenVINO");
        // requireSegmentBackend re-places segments under the forced priority; re-run so the
        // OpenVINO-compiled segment is the one actually exercised by the assertions below.
        for (int i = 0; i < WARMUP_ITERS + FROZEN_ITERS; i++) {
            actualPositive = sd.output(inputsPositive, "y");
        }
        assertTrue(handle.segmentCompiledBackend(0).contains("OpenVINO"),
                "expected OpenVINO to compile the concat segment, got " + handle.segmentCompiledBackend(0));
        DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING,
                "testConcatAxisInLastArrOpenVinoBitExactAcrossAxisValues positive axis, OpenVINO forced");
        assertOutputsMatch("testConcatAxisInLastArrOpenVinoBitExactAcrossAxisValues(positive)",
                expectedPositive, actualPositive);

        Map<String, INDArray> actualNegative = null;
        for (int i = 0; i < FROZEN_ITERS; i++) {
            actualNegative = sd.output(inputsNegative, "y");
        }
        assertTrue(handle.segmentCompiledBackend(0).contains("OpenVINO"),
                "OpenVINO must still compile the concat segment after a same-normalized-axis "
                        + "value change, got " + handle.segmentCompiledBackend(0));
        assertOutputsMatch("testConcatAxisInLastArrOpenVinoBitExactAcrossAxisValues(negative)",
                expectedNegative, actualNegative);

        Map<String, INDArray> actualChangedAxis = null;
        for (int i = 0; i < FROZEN_ITERS; i++) {
            actualChangedAxis = sd.output(inputsChangedAxis, "y");
        }
        assertTrue(handle.segmentCompiledBackend(0).contains("OpenVINO"),
                "OpenVINO must reselect/recompile for the new axis value rather than silently "
                        + "falling back to native, got " + handle.segmentCompiledBackend(0));
        assertOutputsMatch("testConcatAxisInLastArrOpenVinoBitExactAcrossAxisValues(changedAxis)",
                expectedChangedAxis, actualChangedAxis);
    }

    @Test
    @DisplayName("OpenVINO topology cache distinguishes equal-shape dataflow")
    void testTopologyCacheIncludesNormalizedWiring() {
        SameDiff first = SameDiff.create();
        SameDiff second = SameDiff.create();
        try {
            SDVariable firstInput = first.placeHolder("x", DataType.FLOAT, 1, 1, 16);
            SDVariable firstW1 = first.var("w1", Nd4j.randn(DataType.FLOAT, 16, 16));
            SDVariable firstW2 = first.var("w2", Nd4j.randn(DataType.FLOAT, 16, 8));
            SDVariable firstFlat = first.reshape("xflat", firstInput, 1, 16);
            SDVariable firstMm = first.mmul("mm1", firstFlat, firstW1);
            SDVariable firstResidual = firstFlat.add("residual", firstMm);
            first.mmul("out", firstResidual, firstW2);
            first.setOutputs("out");

            SDVariable secondInput = second.placeHolder("x", DataType.FLOAT, 1, 1, 16);
            SDVariable secondW1 = second.var("w1", Nd4j.randn(DataType.FLOAT, 16, 16));
            SDVariable secondW2 = second.var("w2", Nd4j.randn(DataType.FLOAT, 16, 8));
            SDVariable secondFlat = second.reshape("xflat", secondInput, 1, 16);
            SDVariable secondMm = second.mmul("mm1", secondFlat, secondW1);
            // Same op sequence and tensor shapes as the first graph, but a
            // different producer edge into add. A cache key that only hashes
            // op sequence and shapes, ignoring the producer edge, would
            // collide here.
            SDVariable secondResidual = secondMm.add("residual", secondMm);
            second.mmul("out", secondResidual, secondW2);
            second.setOutputs("out");

            Map<String, INDArray> firstInputs = new LinkedHashMap<>();
            firstInputs.put("x", Nd4j.randn(DataType.FLOAT, 1, 1, 16));
            runDsp(first, firstInputs, "out");

            Map<String, INDArray> secondInputs = new LinkedHashMap<>();
            secondInputs.put("x", Nd4j.randn(DataType.FLOAT, 1, 1, 16));
            Map<String, INDArray> expected = runEager(second, secondInputs, "out");
            Map<String, INDArray> actual = runDsp(second, secondInputs, "out");
            // Two chained vendor contractions around residual = mm1 + mm1 (exact doubling): same chained-contraction
            // rule as testMatmulChain.
            INDArray xFlat = secondInputs.get("x").reshape(1, 16);
            INDArray stage0 = MatmulContractionBound.bound(xFlat, secondW1.getArr(), 1.0);
            INDArray residualErr = stage0.mul(2.0);
            INDArray residualMag = Transforms.abs(xFlat.mmul(secondW1.getArr()).muli(2.0), false)
                    .castTo(DataType.DOUBLE).addi(residualErr);
            INDArray bound = MatmulContractionBound.bound(residualMag, secondW2.getArr(), 1.0)
                    .addi(residualErr.mmul(Transforms.abs(secondW2.getArr().castTo(DataType.DOUBLE), true)));
            assertOutputWithin("testTopologyCacheIncludesNormalizedWiring output 'out'",
                    expected.get("out"), actual.get("out"), bound);
            assertTrue(second.dsp().segmentCompiledBackend(0).contains("OpenVINO"));
        } finally {
            second.close();
            first.close();
        }
    }

    @Test
    @DisplayName("OpenVINO layout drift rebinds before execution")
    void testSameShapeLayoutDriftRebindsBeforeExecution() {
        SameDiff sd = SameDiff.create();
        try {
            INDArray weights = Nd4j.randn(DataType.FLOAT, 4, 3);
            SDVariable input = sd.placeHolder("input", DataType.FLOAT, 2, 4);
            SDVariable weight = sd.var("weight", weights.dup());
            sd.mmul("out", input, weight);
            sd.setOutputs("out");
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            INDArray cInput = Nd4j.create(DataType.FLOAT, new long[]{2, 4}, 'c').assign(0.5);
            Map<String, INDArray> cValues = Map.of("input", cInput);
            for (int execution = 0; execution < 7; ++execution) {
                sd.output(cValues, "out");
            }
            assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"));

            // Distinct values, so reading the F-order buffer as C changes the product.
            INDArray fInput = Nd4j.linspace(DataType.FLOAT, -3.5, 0.75, 8)
                    .reshape('c', 2, 4).dup('f');
            INDArray expected = fInput.mmul(weights);
            INDArray actual = sd.output(Map.of("input", fInput), "out").get("out");
            // A vendor GEMM over a K = 4 contraction: held to the OpenVINO lane's DECLARED contraction ULP
            // (the envelope is the ceiling, never a lane's tolerance).
            KernelCatalogComparison.assertContractionBound(LaneUnderTest.OPENVINO, DataType.FLOAT,
                    "same-shape F-order rebind used a stale dense OpenVINO artifact", fInput, weights, 1.0, expected,
                    actual);
            assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                    "F-order rebind left OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
        } finally {
            sd.close();
        }
    }

    @Test
    @DisplayName("OpenVINO refreshes mutable FP16 promotion at a stable address")
    void testMutableFp16InputIsPromotedEveryExecution() {
        SameDiff sd = SameDiff.create();
        try {
            INDArray weights = Nd4j.ones(DataType.HALF, 4, 3);
            SDVariable input = sd.placeHolder("input", DataType.HALF, 2, 4);
            sd.mmul("out", input, sd.var("weight", weights));
            sd.setOutputs("out");
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            INDArray stableInput = Nd4j.create(DataType.HALF, new long[]{2, 4}, 'c');
            double previousSum = Double.NaN;
            for (int execution = 1; execution <= 8; ++execution) {
                stableInput.assign(execution * 0.25);
                INDArray actual = sd.output(Map.of("input", stableInput), "out").get("out");
                double expectedSum = 2.0 * 3.0 * 4.0 * execution * 0.25;
                double actualSum = actual.sumNumber().doubleValue();
                // Every output is the exact dyadic value 4 * 0.25 * execution, so the sum is exact in any order.
                assertTrue(expectedSum == actualSum,
                        "mutable FP16 promotion was stale at execution " + execution
                                + ": expected sum=" + expectedSum + " actual=" + actualSum);
                if (!Double.isNaN(previousSum)) {
                    assertTrue(actualSum != previousSum,
                            "mutable FP16 output did not change at execution " + execution);
                }
                previousSum = actualSum;
            }
            assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"));
        } finally {
            sd.close();
        }
    }

    /**
     * A narrow matmul and its elementwise consumer in one OpenVINO island. Native rounds the
     * product to storage before the consumer reads it; the island must too (each central program
     * NARROWs its result inside the graph), so the result is bit-identical to eager native. A
     * consumer reading the f32 accumulator instead differs in the last storage bit.
     */
    @Test
    @DisplayName("OpenVINO rounds a narrow matmul to storage before an island consumer")
    void testNarrowMatmulRoundsBeforeIslandConsumer() {
        for (DataType narrow : new DataType[]{DataType.HALF, DataType.BFLOAT16}) {
            SameDiff sd = SameDiff.create();
            try {
                INDArray weights = Nd4j.linspace(DataType.DOUBLE, -1.37, 1.91, 16 * 12)
                        .reshape(16, 12).castTo(narrow);
                INDArray offsets = Nd4j.linspace(DataType.DOUBLE, 0.013, 0.731, 8 * 12)
                        .reshape(8, 12).castTo(narrow);
                SDVariable input = sd.placeHolder("input", narrow, 8, 16);
                SDVariable product = sd.mmul("product", input, sd.var("weight", weights));
                SDVariable shifted = product.mul(3.0).add(sd.var("offset", offsets));
                sd.nn.relu("out", shifted, 0);
                sd.setOutputs("out");

                Map<String, INDArray> values = Map.of("input",
                        Nd4j.linspace(DataType.DOUBLE, -2.113, 2.457, 8 * 16).reshape(8, 16).castTo(narrow));
                INDArray expected = runEager(sd, values, "out").get("out").dup();
                INDArray actual = runDsp(sd, values, "out").get("out");
                assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                        narrow + ": the chain left OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
                double[] exp = expected.castTo(DataType.DOUBLE).toDoubleVector();
                double[] act = actual.castTo(DataType.DOUBLE).toDoubleVector();
                for (int i = 0; i < exp.length; i++) {
                    assertTrue(Double.compare(exp[i], act[i]) == 0,
                            narrow + ": element " + i + " differs from eager native: expected " + exp[i]
                                    + ", actual " + act[i]);
                }
            } finally {
                sd.close();
            }
        }
    }

    // ── Stepped and row-padded island boundaries ────────────────────────────

    /** Strided layouts no dimension order packs; OpenVINO binds each through a packed copy. */
    enum SteppedBoundary {
        /** Every other column of a [rows, 2*cols] buffer: innermost stride 2. */
        STEPPED_COLUMNS,
        /** The first cols columns of a [rows, cols+7] buffer: unit innermost stride, padded rows. */
        ROW_PADDED,
        /** Every other row of a [2*rows, cols] buffer. */
        STEPPED_ROWS
    }

    static Stream<Arguments> steppedBoundaries() {
        return Stream.of(SteppedBoundary.values()).flatMap(boundary ->
                Stream.of(DataType.FLOAT, DataType.INT32).map(type -> Arguments.of(boundary, type)));
    }

    /** {@code x * w + b} over a [rows, cols] placeholder: elementwise, so exact in OpenVINO. */
    private static SameDiff steppedBoundaryGraph(DataType type, long rows, long cols, INDArray w, INDArray b) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", type, rows, cols);
        x.mul("xw", sd.var("w", w.dup())).add("y", sd.var("b", b.dup()));
        sd.setOutputs("y");
        return sd;
    }

    /** Integer-valued data in [-4, 4) of {@code type}, so FLOAT and INT32 runs carry the same values. */
    private static INDArray boundaryValues(DataType type, long... shape) {
        INDArray values = Nd4j.rand(DataType.FLOAT, shape).subi(0.5).muli(8.0);
        Transforms.floor(values, false);
        return values.castTo(type);
    }

    private static INDArray steppedView(SteppedBoundary boundary, DataType type, long rows, long cols) {
        switch (boundary) {
            case STEPPED_COLUMNS:
                return boundaryValues(type, rows, 2 * cols)
                        .get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 2 * cols));
            case ROW_PADDED:
                return boundaryValues(type, rows, cols + 7)
                        .get(NDArrayIndex.all(), NDArrayIndex.interval(0, cols));
            case STEPPED_ROWS:
                return boundaryValues(type, 2 * rows, cols)
                        .get(NDArrayIndex.interval(0, 2, 2 * rows), NDArrayIndex.all());
            default:
                throw new IllegalArgumentException(boundary.name());
        }
    }

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("steppedBoundaries")
    @DisplayName("OpenVINO binds a stepped or row-padded input bit-exactly and refreshes it in place")
    void testSteppedInputBoundary(SteppedBoundary boundary, DataType type) {
        long rows = 6, cols = 40;
        Nd4j.getRandom().setSeed(0x5EED);
        INDArray w = boundaryValues(type, rows, cols);
        INDArray b = boundaryValues(type, rows, cols);
        INDArray x = steppedView(boundary, type, rows, cols);
        assertFalse(Shape.hasDefaultStridesForShape(x), boundary + " input is unexpectedly packed");

        SameDiff reference = steppedBoundaryGraph(type, rows, cols, w, b);
        SameDiff sd = steppedBoundaryGraph(type, rows, cols, w, b);
        try {
            Map<String, INDArray> inputs = Map.of("x", x);
            assertOutputsBitExact("testSteppedInputBoundary " + boundary + " " + type,
                    runEager(reference, inputs, "y"), runDsp(sd, inputs, "y"));
            assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                    boundary + " input did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));

            // Same view, same address, new contents: the staged copy must be refreshed.
            x.addi(3.0);
            Map<String, INDArray> expected = runEager(reference, inputs, "y");
            Map<String, INDArray> actual = sd.output(inputs, "y");
            assertOutputsBitExact("testSteppedInputBoundary " + boundary + " " + type + " (rewritten)",
                    expected, actual);
            assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                    boundary + " rewritten input left OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
        } finally {
            sd.close();
            reference.close();
        }
    }

    @Test
    @DisplayName("OpenVINO binds a permuted, stepped rank-3 input bit-exactly")
    void testPermutedSteppedInputBoundary() {
        long batch = 3, rows = 5, cols = 24;
        Nd4j.getRandom().setSeed(0x5EED);
        // [batch, rows, cols] with strides [2*cols*rows, 1, 2*rows]: no dimension order packs it.
        INDArray x = boundaryValues(DataType.FLOAT, batch, 2 * cols, rows).permute(0, 2, 1)
                .get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 2 * cols));
        INDArray w = boundaryValues(DataType.FLOAT, batch, rows, cols);

        SameDiff reference = SameDiff.create();
        SameDiff sd = SameDiff.create();
        try {
            for (SameDiff graph : new SameDiff[]{reference, sd}) {
                SDVariable input = graph.placeHolder("x", DataType.FLOAT, batch, rows, cols);
                graph.nn.relu("y", input.mul("xw", graph.var("w", w.dup())), 0.0);
                graph.setOutputs("y");
            }
            Map<String, INDArray> inputs = Map.of("x", x);
            assertOutputsBitExact("testPermutedSteppedInputBoundary",
                    runEager(reference, inputs, "y"), runDsp(sd, inputs, "y"));
            assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                    "permuted stepped input did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
        } finally {
            sd.close();
            reference.close();
        }
    }

    @Test
    @DisplayName("OpenVINO writes a stepped slice of an island result bit-exactly")
    void testSteppedSliceOfIslandResult() {
        long rows = 4, cols = 32;
        Nd4j.getRandom().setSeed(0x5EED);
        INDArray xValues = boundaryValues(DataType.FLOAT, rows, cols);
        INDArray w = boundaryValues(DataType.FLOAT, rows, cols);

        SameDiff reference = SameDiff.create();
        SameDiff sd = SameDiff.create();
        try {
            for (SameDiff graph : new SameDiff[]{reference, sd}) {
                SDVariable input = graph.placeHolder("x", DataType.FLOAT, rows, cols);
                SDVariable sum = input.mul("xw", graph.var("w", w.dup())).add("sum", 1.0);
                graph.stridedSlice("y", sum, new long[]{0, 0}, new long[]{rows, cols}, new long[]{1, 2},
                        0, 0, 0, 0, 0);
                graph.setOutputs("sum", "y");
            }
            Map<String, INDArray> inputs = Map.of("x", xValues);
            assertOutputsBitExact("testSteppedSliceOfIslandResult",
                    runEager(reference, inputs, "sum", "y"), runDsp(sd, inputs, "sum", "y"));
            assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                    "stepped slice graph did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
        } finally {
            sd.close();
            reference.close();
        }
    }

    /**
     * The stepped slice of an island result through outputDirect: once shapes freeze, every
     * step must refresh the same cached arrays with that step's values. The native output keeps
     * its stepped strides while the published array is dense, so a cache that compared the two
     * was dropped and rebuilt on every step, closing the arrays the previous step returned.
     */
    @Test
    @DisplayName("outputDirect reuses its frozen arrays for a stepped slice of an island result")
    void testSteppedSliceOfIslandResultDirectReuse() {
        long rows = 4, cols = 32;
        Nd4j.getRandom().setSeed(0x5EED);
        INDArray w = boundaryValues(DataType.FLOAT, rows, cols);

        SameDiff sd = SameDiff.create();
        try {
            SDVariable input = sd.placeHolder("x", DataType.FLOAT, rows, cols);
            SDVariable sum = input.mul("xw", sd.var("w", w.dup())).add("sum", 1.0);
            sd.stridedSlice("y", sum, new long[]{0, 0}, new long[]{rows, cols}, new long[]{1, 2},
                    0, 0, 0, 0, 0);
            sd.setOutputs("sum", "y");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            InferenceSession.setDynamicShapePlanEnabled(true);

            Map<String, INDArray> warmupInputs = Map.of("x", boundaryValues(DataType.FLOAT, rows, cols));
            for (int i = 0; i < WARMUP_ITERS + FROZEN_ITERS; i++) {
                sd.outputDirect(warmupInputs, "sum", "y");
            }

            Map<String, INDArray> frozen = null;
            for (int step = 0; step < 4; step++) {
                INDArray x = boundaryValues(DataType.FLOAT, rows, cols);
                INDArray sumRef = x.mul(w).addi(1.0);
                Map<String, INDArray> expected = new LinkedHashMap<>();
                expected.put("sum", sumRef);
                expected.put("y", sumRef.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, cols)).dup());

                Map<String, INDArray> actual = sd.outputDirect(Map.of("x", x), "sum", "y");
                assertOutputsBitExact("testSteppedSliceOfIslandResultDirectReuse step " + step, expected, actual);
                if (frozen == null) {
                    frozen = new LinkedHashMap<>(actual);
                    continue;
                }
                for (String name : expected.keySet()) {
                    assertSame(frozen.get(name), actual.get(name),
                            "step " + step + ": '" + name + "' was republished in a new array instead of the frozen one");
                    assertFalse(frozen.get(name).wasClosed(), "step " + step + ": frozen '" + name + "' was closed");
                }
            }
            assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                    "stepped slice graph did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
        } finally {
            sd.close();
        }
    }

    // ── Test 2: RMSNorm ─────────────────────────────────────────────────────

    /**
     * x -> rms_norm(gamma) -> output
     * Exercises: rms_norm — common in transformer blocks. Its floating row sum folds in native's row-block
     * association, which the lane reproduces in-program (nativeOrderFloatSum), so the one-op segment is OpenVINO's.
     */
    @Test
    void testRmsNorm() {
        int batch = 1, seq = 4, dim = 128;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, seq, dim);
        SDVariable gamma = sd.var("gamma", Nd4j.ones(DataType.FLOAT, dim));
        SDVariable y = sd.nn.rmsNorm("y", x, gamma, 1e-6);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, seq, dim));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testRmsNorm", expected, actual);

        assertHostedByOpenVino("testRmsNorm", sd.dsp());
    }

    /**
     * Row r of x is (r + 1) times an alternating +-1 pattern, so each row's mean
     * square is (r + 1)^2 and rms_norm writes +-1 / sqrt(1 + eps / (r + 1)^2) in
     * every row. A normalization over the wrong elements (another row's, or the
     * whole tensor's) writes a different magnitude per row, which the per-row
     * magnitudes logged on failure name directly.
     */
    @Test
    void testRmsNormRowScales() {
        int batch = 1, seq = 4, dim = 128;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, seq, dim);
        SDVariable gamma = sd.var("gamma", Nd4j.ones(DataType.FLOAT, dim));
        SDVariable y = sd.nn.rmsNorm("y", x, gamma, 1e-6);
        sd.setOutputs("y");

        INDArray xValues = Nd4j.create(DataType.FLOAT, batch, seq, dim);
        for (int r = 0; r < seq; r++) {
            for (int i = 0; i < dim; i++) {
                xValues.putScalar(new long[]{0, r, i}, (r + 1) * (i % 2 == 0 ? 1.0 : -1.0));
            }
        }
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", xValues);

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        INDArray act = actual.get("y");
        for (int r = 0; r < seq; r++) {
            log.info("testRmsNormRowScales row {}: expected |y|={} actual |y|={}", r,
                    Math.abs(expected.get("y").getFloat(0, r, 0)), Math.abs(act.getFloat(0, r, 0)));
        }
        assertOutputsMatch("testRmsNormRowScales", expected, actual);

        assertHostedByOpenVino("testRmsNormRowScales", sd.dsp());
    }

    // ── Test 3: RMSNorm + Matmul (transformer pre-attention block) ──────────

    /**
     * x -> rms_norm(gamma) -> matmul(W) -> output
     * Exercises: rms_norm -> matmul chain — the Q/K/V projection pattern.
     */
    @Test
    void testRmsNormMatmul() {
        int batch = 1, seq = 4, dim = 128;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, seq, dim);
        SDVariable gamma = sd.var("gamma", Nd4j.ones(DataType.FLOAT, dim));
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.02));
        SDVariable normed = sd.nn.rmsNorm("normed", x, gamma, 1e-6);
        // Reshape [1,4,128] -> [4,128] for matmul, then back
        SDVariable flat = sd.reshape("flat", normed, batch * seq, dim);
        SDVariable proj = sd.mmul("proj", flat, w);
        SDVariable y = sd.reshape("y", proj, batch, seq, dim);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, seq, dim));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        INDArray normedRows = runEager(sd, inputs, "flat").get("flat").dup();
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        // rms_norm folds in native's order on this lane, so the contraction reads native's normalized rows: one
        // vendor matmul envelope over them.
        assertOutputWithinMatmul("testRmsNormMatmul", "y", expected, actual, normedRows, w.getArr(), 1.0);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "rms_norm -> matmul chain did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /**
     * x -> rms_norm_linear(gamma, W) -> output
     * The row's matmul program (gamma prologue, SUM-of-squares pass, row-scale
     * epilogue) lowers through the shared CONTRACT template. A non-unit gamma
     * makes a prologue that skipped gamma, or applied it to the pass instead of
     * the contracted values, visible. Whether the lane takes the contraction's
     * norm prologue (its SUM-of-squares pass folds in native's row-block tree) is
     * the dispatcher's admission of that program: the one-op plan is taken whole
     * or declined whole, never half run natively beside its island ({@link #assertTakenWholeOrDeclined}).
     */
    @Test
    void testRmsNormLinear() {
        int batch = 1, seq = 4, dim = 128, outDim = 64;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, seq, dim);
        SDVariable gamma = sd.var("gamma", Nd4j.rand(DataType.FLOAT, dim).addi(0.5));
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, dim, outDim).muli(0.02));
        sd.nn.rmsNormLinear("y", x, gamma, w, 1e-6);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, seq, dim));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        INDArray rmsNormLinearBound = MatmulContractionBound.rmsNormLinearBound(inputs.get("x"), gamma.getArr(),
                w.getArr(), 1e-6, MatmulContractionBound.unitRoundoff(DataType.FLOAT));
        assertOutputWithin("testRmsNormLinear output 'y'", expected.get("y"), actual.get("y"), rmsNormLinearBound);

        assertTakenWholeOrDeclined("testRmsNormLinear", sd.dsp());
    }

    /**
     * x -> rms_norm -> fused_gemm_swiglu(W_gate, W_up) -> matmul(W_down) -> output
     * fused_gemm_swiglu's sigmoid reaches EXP, which the lane translates onto the
     * opset's own {@code ov::op::v0::Exp}, always admitted (no ULP bound is declared
     * yet for the plugin's JIT polynomial against native's libm): the slot compiles
     * directly into the island the norm and the down projection form around it, as
     * one translated graph. The three contractions (gate, up, down) fold in the
     * vendor's order around a sigmoid whose exp is the plugin's, so the value is held
     * to the composed bound (MatmulContractionBound#rmsNormSwigluDownBound) over
     * native's own swiglu output, with the lane's declared exp share.
     */
    @Test
    void testFusedGemmSwigluRegionInIsland() {
        int rows = 4, dim = 128, hidden = 256;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, rows, dim);
        SDVariable gamma = sd.var("gamma", Nd4j.rand(DataType.FLOAT, dim).addi(0.5));
        SDVariable wGate = sd.var("wGate", Nd4j.randn(DataType.FLOAT, dim, hidden).muli(0.02));
        SDVariable wUp = sd.var("wUp", Nd4j.randn(DataType.FLOAT, dim, hidden).muli(0.02));
        SDVariable wDown = sd.var("wDown", Nd4j.randn(DataType.FLOAT, hidden, dim).muli(0.02));
        SDVariable normed = sd.nn.rmsNorm("normed", x, gamma, 1e-6);
        SDVariable gated = sd.nn.fusedGemmSwiglu("gated", normed, wGate, wUp);
        sd.mmul("y", gated, wDown);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, rows, dim));

        Map<String, INDArray> expected = runEager(sd, inputs, "y", "gated");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        double expShare = Math.max(
                MatmulContractionBound.vendorExpUlp(LaneUnderTest.OPENVINO, "fused_gemm_swiglu", DataType.FLOAT),
                MatmulContractionBound.vendorExpUlp(LaneUnderTest.OPENVINO, "sigmoid", DataType.FLOAT));
        INDArray bound = MatmulContractionBound.rmsNormSwigluDownBound(inputs.get("x"), gamma.getArr(), wGate.getArr(),
                wUp.getArr(), wDown.getArr(), expected.get("gated"), 1e-6,
                MatmulContractionBound.unitRoundoff(DataType.FLOAT), expShare);
        assertOutputWithin("testFusedGemmSwigluRegionInIsland output 'y'", expected.get("y"), actual.get("y"), bound);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "rms_norm -> fused_gemm_swiglu -> matmul did not compile via OpenVINO: "
                        + sd.dsp().segmentCompiledBackend(0));
    }

    /**
     * x^T -> matmul(W^T) -> relu -> output, each transpose a matmul argument.
     * The shared contract decodes transposeA / transposeB; the OpenVINO lane
     * applies each as an explicit Transpose before CONTRACT's K-contraction.
     */
    @Test
    void testMatmulTransposedOperands() {
        int m = 8, k = 128, n = 64;

        SameDiff sd = SameDiff.create();
        SDVariable xT = sd.placeHolder("xT", DataType.FLOAT, k, m);
        SDVariable wT = sd.var("wT", Nd4j.randn(DataType.FLOAT, n, k).muli(0.02));
        SDVariable mm = sd.mmul("mm", xT, wT, true, true, false);
        sd.nn.relu("y", mm, 0);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("xT", Nd4j.randn(DataType.FLOAT, k, m));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        // relu is 1-Lipschitz, so the product's envelope bounds the activated value.
        assertOutputWithinMatmul("testMatmulTransposedOperands", "y", expected, actual, inputs.get("xT").transpose(),
                wT.getArr().transpose(), 1.0);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "transposed matmul did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 4: Dot product attention V2 (4D flash) ─────────────────────────

    /**
     * Q,K,V -> dot_product_attention_v2 -> output
     * 4D inputs: [batch, seq, heads, headDim]
     * The attention program is one central whole-tensor composition whose softmax reaches the opset's Exp
     * (ADR-0184), always admitted, so OpenVINO hosts it; its value is held to native's by the central attention
     * bound ({@link #assertOutputsWithinAttentionBound}). The fused ScaledDotProductAttention contracts are
     * OpenVinoAttentionParityTest's.
     */
    @Test
    void testDotProductAttentionV2() {
        int batch = 1, seqQ = 4, seqKV = 4, heads = 4, headDim = 32;
        double scale = 1.0 / Math.sqrt(headDim);

        SameDiff sd = SameDiff.create();
        SDVariable q = sd.placeHolder("q", DataType.FLOAT, batch, seqQ, heads, headDim);
        SDVariable k = sd.placeHolder("k", DataType.FLOAT, batch, seqKV, heads, headDim);
        SDVariable v = sd.placeHolder("v", DataType.FLOAT, batch, seqKV, heads, headDim);
        SDVariable y = sd.nn.dotProductAttentionV2("y", q, v, k, null, null,
                scale, 0.0, false, false);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("q", Nd4j.randn(DataType.FLOAT, batch, seqQ, heads, headDim).muli(0.1));
        inputs.put("k", Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, headDim).muli(0.1));
        inputs.put("v", Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, headDim).muli(0.1));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsWithinAttentionBound("testDotProductAttentionV2", "dot_product_attention_v2", inputs, scale,
                expected, actual);

        // OpenVINO's segment admission is the central KernelSpec dispatcher's (GraphBackend's lane defaults): the
        // attention program is admitted, so OpenVINO owns the segment and the whole program compiles into its island.
        assertHostedByOpenVino("testDotProductAttentionV2", sd.dsp());
    }

    // ── Test 5: Attention decode (seqQ=1) ───────────────────────────────────

    /**
     * Same as above but with seqQ=1 — the decode path.
     * This is the critical path for LLM token generation. Like the test above the attention program is
     * admitted and OpenVINO hosts it.
     */
    @Test
    void testAttentionDecode() {
        int batch = 1, seqQ = 1, seqKV = 8, heads = 4, headDim = 32;
        double scale = 1.0 / Math.sqrt(headDim);

        SameDiff sd = SameDiff.create();
        SDVariable q = sd.placeHolder("q", DataType.FLOAT, batch, seqQ, heads, headDim);
        SDVariable k = sd.placeHolder("k", DataType.FLOAT, batch, seqKV, heads, headDim);
        SDVariable v = sd.placeHolder("v", DataType.FLOAT, batch, seqKV, heads, headDim);
        SDVariable y = sd.nn.dotProductAttentionV2("y", q, v, k, null, null,
                scale, 0.0, true, false);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("q", Nd4j.randn(DataType.FLOAT, batch, seqQ, heads, headDim).muli(0.1));
        inputs.put("k", Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, headDim).muli(0.1));
        inputs.put("v", Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, headDim).muli(0.1));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsWithinAttentionBound("testAttentionDecode", "dot_product_attention_v2", inputs, scale,
                expected, actual);

        // Same reasoning as testDotProductAttentionV2: the admitted attention program compiles into the island.
        assertHostedByOpenVino("testAttentionDecode", sd.dsp());
    }

    // ── Test 6: Mini transformer layer (rmsNorm + QKV proj + attention + residual) ──

    /**
     * Minimal transformer attention layer:
     * x -> rms_norm -> Q,K,V projections -> attention -> output_proj -> add(residual) -> y
     *
     * This combines all the patterns from tests 2-5 into one graph that
     * resembles a single Qwen attention layer. If tests 1-5 pass but this
     * fails, the issue is in how OpenVINO handles the data flow between the
     * attention program and the surrounding fused ops, all of which the lane
     * admits (the attention's softmax reaches the opset's Exp).
     */
    @Test
    void testMiniTransformerLayer() {
        int batch = 1, seq = 4, dim = 128, heads = 4;
        int headDim = dim / heads;
        double scale = 1.0 / Math.sqrt(headDim);

        SameDiff sd = SameDiff.create();

        // Input placeholder
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, seq, dim);

        // RMSNorm
        SDVariable gamma = sd.var("gamma", Nd4j.ones(DataType.FLOAT, dim));
        SDVariable normed = sd.nn.rmsNorm("normed", x, gamma, 1e-6);

        // Q, K, V projections: [batch*seq, dim] @ [dim, dim] -> [batch*seq, dim]
        SDVariable wq = sd.var("wq", Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.02));
        SDVariable wk = sd.var("wk", Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.02));
        SDVariable wv = sd.var("wv", Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.02));

        SDVariable flat = sd.reshape("flat", normed, batch * seq, dim);
        SDVariable qFlat = sd.mmul("qFlat", flat, wq);
        SDVariable kFlat = sd.mmul("kFlat", flat, wk);
        SDVariable vFlat = sd.mmul("vFlat", flat, wv);

        // Reshape to 4D: [batch, seq, heads, headDim]
        SDVariable q = sd.reshape("q", qFlat, batch, seq, heads, headDim);
        SDVariable k = sd.reshape("k", kFlat, batch, seq, heads, headDim);
        SDVariable v = sd.reshape("v", vFlat, batch, seq, heads, headDim);

        // Attention
        SDVariable attnOut = sd.nn.dotProductAttentionV2("attn", q, v, k, null, null,
                scale, 0.0, false, false);

        // Output projection: [batch*seq, dim] @ [dim, dim]
        SDVariable wo = sd.var("wo", Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.02));
        SDVariable attnFlat = sd.reshape("attnFlat", attnOut, batch * seq, dim);
        SDVariable proj = sd.mmul("proj", attnFlat, wo);
        SDVariable projReshaped = sd.reshape("projReshaped", proj, batch, seq, dim);

        // Residual connection
        SDVariable y = sd.math.add("y", x, projReshaped);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, seq, dim).muli(0.1));

        Map<String, INDArray> expected = runEager(sd, inputs, "q", "k", "v", "attn", "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        INDArray bound = transformerBlockBound(inputs.get("x"), gamma.getArr(),
                wq.getArr(), wk.getArr(), wv.getArr(), wo.getArr(),
                expected.get("q"), expected.get("k"), expected.get("v"), expected.get("attn"), scale, 1e-6);
        assertOutputWithin("testMiniTransformerLayer output 'y'", expected.get("y"), actual.get("y"), bound);

        // The central dispatcher admits every op of this graph on OpenVINO (rms_norm, reshape, matmul, the attention
        // program, add), so its first segment compiles through OpenVINO.
        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "mini transformer layer did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 7: Mini transformer decode (seqQ=1, frozen steady state) ───────

    /**
     * Same as test 6 but with seqQ=1 for decode and runs multiple iterations
     * to ensure the frozen fast path produces correct results over time.
     * This is the closest reproduction of the Qwen decode path.
     */
    @Test
    void testMiniTransformerDecode() {
        int batch = 1, seqQ = 1, seqKV = 8, dim = 128, heads = 4;
        int headDim = dim / heads;
        double scale = 1.0 / Math.sqrt(headDim);

        SameDiff sd = SameDiff.create();

        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, seqQ, dim);
        SDVariable kIn = sd.placeHolder("kIn", DataType.FLOAT, batch, seqKV, heads, headDim);
        SDVariable vIn = sd.placeHolder("vIn", DataType.FLOAT, batch, seqKV, heads, headDim);

        // RMSNorm
        SDVariable gamma = sd.var("gamma", Nd4j.ones(DataType.FLOAT, dim));
        SDVariable normed = sd.nn.rmsNorm("normed", x, gamma, 1e-6);

        // Q projection only (K,V come from cache)
        SDVariable wq = sd.var("wq", Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.02));
        SDVariable flat = sd.reshape("flat", normed, batch * seqQ, dim);
        SDVariable qFlat = sd.mmul("qFlat", flat, wq);
        SDVariable q = sd.reshape("q", qFlat, batch, seqQ, heads, headDim);

        // Attention with cached K,V
        SDVariable attnOut = sd.nn.dotProductAttentionV2("attn", q, vIn, kIn, null, null,
                scale, 0.0, true, false);

        // Output projection + residual
        SDVariable wo = sd.var("wo", Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.02));
        SDVariable attnFlat = sd.reshape("attnFlat", attnOut, batch * seqQ, dim);
        SDVariable proj = sd.mmul("proj", attnFlat, wo);
        SDVariable projReshaped = sd.reshape("projReshaped", proj, batch, seqQ, dim);
        SDVariable y = sd.math.add("y", x, projReshaped);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, seqQ, dim).muli(0.1));
        inputs.put("kIn", Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, headDim).muli(0.1));
        inputs.put("vIn", Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, headDim).muli(0.1));

        // Get reference
        Map<String, INDArray> expected = runEager(sd, inputs, "q", "attn", "y");
        INDArray bound = transformerBlockBound(inputs.get("x"), gamma.getArr(),
                wq.getArr(), null, null, wo.getArr(),
                expected.get("q"), inputs.get("kIn"), inputs.get("vIn"), expected.get("attn"), scale, 1e-6);

        // Run DSP with more iterations to exercise frozen steady state
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        InferenceSession.setDynamicShapePlanEnabled(true);

        Map<String, INDArray> actual = null;
        for (int i = 0; i < WARMUP_ITERS + 10; i++) {
            actual = sd.output(inputs, "y");
            if (i == WARMUP_ITERS - 1) {
                // Check accuracy at the warmup boundary
                assertOutputWithin("testMiniTransformerDecode[warmup_end] output 'y'",
                        expected.get("y"), actual.get("y"), bound);
            }
        }
        // Check accuracy after many frozen iterations
        assertOutputWithin("testMiniTransformerDecode[frozen_steady] output 'y'",
                expected.get("y"), actual.get("y"), bound);

        // Same reasoning as testMiniTransformerLayer: every op, the attention program included, is admitted on
        // OpenVINO, so the first segment compiles through OpenVINO.
        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "mini transformer decode did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 8: SiLU + multiply (swish_mul pattern) ─────────────────────────

    /**
     * x -> split -> (silu(a), b) -> multiply -> output
     * This is the MLP gate pattern in Qwen/LLaMA. The sigmoid reaches the opset's Exp, which the lane always admits.
     */
    @Test
    void testSwishMulPattern() {
        int batch = 1, seq = 4, dim = 128;
        int halfDim = dim / 2;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, seq, dim);

        // Split into two halves along last dim
        SDVariable a = sd.stridedSlice("a", x,
                new long[]{0, 0, 0}, new long[]{batch, seq, halfDim}, new long[]{1, 1, 1},
                0, 0, 0, 0, 0);
        SDVariable b = sd.stridedSlice("b", x,
                new long[]{0, 0, halfDim}, new long[]{batch, seq, dim}, new long[]{1, 1, 1},
                0, 0, 0, 0, 0);

        // SiLU(a) * b
        SDVariable silu = sd.nn.sigmoid("sig", a).mul("silu", a);
        SDVariable y = silu.mul("y", b);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, seq, dim));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testSwishMulPattern", expected, actual, "sigmoid");

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "swish_mul pattern did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Tests: the elementwise transcendentals (ADR-0184). ───────────────────────
    //
    // The OpenVINO vendor op list names ov::op::v0::Exp and ov::op::v0::Tanh (the plugin's own JIT polynomial
    // emitters) and rejects the primitives the opset has no exact op for (expm1, atan2, erfc below) or whose opset
    // op is not native's function: round and fmod (the plugin's formulas are not roundf and fmodf) and erf (an
    // absolute-error polynomial that returns 0 for a tiny input), all below (OpenVinoKernelExprLane.cpp's .reject
    // entries, each stating the vendor's reason). The lane composes nothing of
    // its own for a rejected primitive and supplies no native region: the slot is declined, the plan runs the native
    // op, and the value is native's bit for bit (assertOutputsBitExact against EAGER, which runs the same kernel).
    // The pin of such a segment is refused with the lane's reason (assertPinRefused). Exp and tanh are always
    // admitted: they compile into an island, and over the ordinary range the value is held to native's by the central
    // catalog's declaration for the op's row (assertOutputsMatch with that row): native's bits until a bound for the
    // plugin's emitters is declared (TranscendentalUlpBounds.h; OpenVinoTranscendentalUlpMeasurementTest measures the
    // deviation a bound would be declared from). At the +-88/+-90 clamp boundaries of native's exponential and the
    // tanh saturation points the plugin's emitter and native's libm may part ways: those edges run on the lane too,
    // and their differences are reported (reportEdgeDifferences), never a decline.

    @Test
    void testExpElementwiseRunsAtTheClampEdges() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 5);
        SDVariable y = sd.math().exp("y", x);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        // Spans expCore's clamp boundaries (+-88/+-90) as well as the
        // ordinary range, the same boundary set KernelPrimitiveConformance.cpp
        // probes for EXP/EXP_SCALED.
        inputs.put("x", Nd4j.createFromArray(new float[]{
                0f, 1f, -1f, 0.5f, -0.5f, -88f, 88f, -90f, 90f, 12.3456f,
                -12.3456f, 1e-6f, -1e-6f, 10f, -10f, 45f, -45f, 2f, -2f, 0.125f
        }).reshape(4, 5).dup());

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDspPinnedToOpenVino(sd, inputs, "y");
        assertTrue(pinRefusal == null, "testExpElementwiseRunsAtTheClampEdges: the lane admits exp, so every "
                + "segment must pin to OpenVINO: " + pinRefusal);
        assertHostedByOpenVino("testExpElementwiseRunsAtTheClampEdges", sd.dsp());
        reportEdgeDifferences("testExpElementwiseRunsAtTheClampEdges", expected, actual);
    }

    @Test
    void testExpElementwiseCompiled() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 5);
        SDVariable y = sd.math().exp("y", x);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.createFromArray(new float[]{
                0f, 1f, -1f, 0.5f, -0.5f, 12.3456f, -12.3456f, 1e-6f, -1e-6f, 10f,
                -10f, 2f, -2f, 0.125f, 5f, -5f, 3f, -3f, 7.5f, -7.5f
        }).reshape(4, 5).dup());

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testExpElementwiseCompiled", expected, actual, "exp");

        assertHostedByOpenVino("testExpElementwiseCompiled", sd.dsp());
    }

    @Test
    void testExpm1ElementwiseDeclinedNatively() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 5);
        SDVariable y = sd.math().expm1("y", x);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.createFromArray(new float[]{
                0f, 1f, -1f, 0.5f, -0.5f, -88f, 88f, -56.5f, 56.5f, 20f,
                -20f, 23f, -23f, 1e-6f, -1e-6f, 10f, -10f, 2f, -2f, 0.125f
        }).reshape(4, 5).dup());

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDspPinnedToOpenVino(sd, inputs, "y");
        // opset16 has no exp(x) - 1 op, and exp(x) - 1 composed from the opset's Exp cancels near 0.
        assertDeclinedByOpenVino("testExpm1ElementwiseDeclinedNatively", "expm1", expected, actual, sd.dsp(),
                "opset16 has no exp(x) - 1 op");
    }

    @Test
    void testTanhElementwiseRunsAtTheSaturationEdges() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 5);
        SDVariable y = sd.math.tanh("y", x);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.createFromArray(new float[]{
                0f, 1f, -1f, 0.5f, -0.5f, 22f, -22f, 0.9999f, -0.9999f, 1.0001f,
                -1.0001f, 1e-16f, -1e-16f, 10f, -10f, 2f, -2f, 0.125f, 5f, -5f
        }).reshape(4, 5).dup());

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDspPinnedToOpenVino(sd, inputs, "y");
        assertTrue(pinRefusal == null, "testTanhElementwiseRunsAtTheSaturationEdges: the lane admits tanh, so every "
                + "segment must pin to OpenVINO: " + pinRefusal);
        assertHostedByOpenVino("testTanhElementwiseRunsAtTheSaturationEdges", sd.dsp());
        reportEdgeDifferences("testTanhElementwiseRunsAtTheSaturationEdges", expected, actual);
    }

    @Test
    void testTanhElementwiseCompiled() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 5);
        SDVariable y = sd.math.tanh("y", x);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.createFromArray(new float[]{
                0f, 1f, -1f, 0.5f, -0.5f, 22f, -22f, 0.9999f, -0.9999f, 1.0001f,
                -1.0001f, 1e-16f, -1e-16f, 10f, -10f, 2f, -2f, 0.125f, 5f, -5f
        }).reshape(4, 5).dup());

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testTanhElementwiseCompiled", expected, actual, "tanh");

        assertHostedByOpenVino("testTanhElementwiseCompiled", sd.dsp());
    }

    @Test
    void testAtan2ElementwiseDeclinedNatively() {
        SameDiff sd = SameDiff.create();
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, 10);
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 10);
        SDVariable out = sd.math().atan2("out", y, x);
        sd.setOutputs("out");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        // Both signed zeros and both infinities: the quadrant and signed-zero/infinity branches that v0::Atan of
        // y / x cannot state, so native's atan2 is the one value.
        inputs.put("y", Nd4j.createFromArray(new float[]{
                1f, -1f, 0f, -0f, 1f, -1f, 0f, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, 0.3f}));
        inputs.put("x", Nd4j.createFromArray(new float[]{
                1f, 1f, 1f, 1f, -1f, -1f, -1f, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, -0.7f}));

        Map<String, INDArray> expected = runEager(sd, inputs, "out");
        Map<String, INDArray> actual = runDspPinnedToOpenVino(sd, inputs, "out");
        assertDeclinedByOpenVino("testAtan2ElementwiseDeclinedNatively", "atan2", expected, actual, sd.dsp(),
                "opset16 has no two-argument arctangent op");
    }

    @Test
    void testErfElementwiseDeclinedNatively() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 6);
        SDVariable y = sd.math().erf("y", x);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        // Crosses every split of native's erf polynomial table (0.84375, 1.25, the tail) and holds the tiny inputs
        // (1e-6 down to 1e-8, both signs) that the plugin's v0::Erf emitter, an absolute-error polynomial, answers with
        // 0 where native's erf is about 1.13 x.
        inputs.put("x", Nd4j.createFromArray(new float[]{
                0f, 0.5f, -0.5f, 0.84375f, -0.84375f, 1.0f, -1.0f, 1.25f, -1.25f, 2.0f,
                -2.0f, 2.857143f, -2.857143f, 6f, -6f, 1e-6f, -1e-6f, 3f, -3f, 0.9f,
                1e-7f, -1e-7f, 1e-8f, -1e-8f
        }).reshape(4, 6).dup());

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDspPinnedToOpenVino(sd, inputs, "y");
        // v0::Erf exists in the opset but its emitter is not native's function: an absolute-error polynomial that
        // returns 0 for a tiny input and sits thousands of ULP from native's erf below |x| = 1, so no ULP bound can be
        // declared for it. The list carries no Erf (and the lane composes none): the refusal states that reason.
        assertDeclinedByOpenVino("testErfElementwiseDeclinedNatively", "erf", expected, actual, sd.dsp(),
                "ov::op::v0::Erf is jit_erf_emitter's Abramowitz-Stegun 7.1.26 polynomial");
    }

    /**
     * round (native's roundf, half away from zero) on the lane: never the opset's v5::Round HALF_AWAY_FROM_ZERO, which
     * the CPU plugin runs as floor(|x| + 0.5) with the sign put back, but the central composeRoundHalfAway the lane
     * derives ROUND from (OpenVinoKernelExprLane.cpp), bit-exact with roundf at every input below.
     */
    @Test
    void testRoundElementwiseComposedBitExact() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 8);
        SDVariable y = sd.math().round("y", x);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        // The values at which v5::Round(HALF_AWAY_FROM_ZERO), which the CPU plugin runs as oneDNN's floor(|x| + 0.5)
        // with the sign put back, leaves native's roundf: the largest floats below one half (both signs: they round
        // up to 1), the odd integers of [2^23, 2^24) (|x| + 0.5 is a float32 tie that rounds to even, one too high)
        // and -0 (comes back +0). The ties (k + 0.5), the even integers, the infinities and NaN, where the two agree,
        // ride along so that a lane that took the op would be held to every case at once.
        inputs.put("x", Nd4j.createFromArray(new float[]{
                Float.intBitsToFloat(0x3EFFFFFF), -Float.intBitsToFloat(0x3EFFFFFF),
                Float.intBitsToFloat(0x3EFFFFFE), -Float.intBitsToFloat(0x3EFFFFFE),
                8388609f, -8388609f, 8388611f, 12582913f,
                16777215f, -16777215f, -0f, 0f, 0.5f, -0.5f, 1.5f, -1.5f,
                2.5f, -2.5f, 8388608f, 8388610f, 1e-30f, -1e-30f, Float.MIN_VALUE, 123456.5f,
                -123456.5f, Float.MAX_VALUE, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN, 0.3f, -0.7f,
                1.0e7f
        }).reshape(4, 8).dup());

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDspPinnedToOpenVino(sd, inputs, "y");
        assertOutputsBitExact("testRoundElementwiseComposedBitExact", expected, actual);

        // The lane takes ROUND through the composition, so the pin is accepted and the island computes every element.
        assertTrue(pinRefusal == null,
                "testRoundElementwiseComposedBitExact: the lane refused the pin of a segment holding round: " + pinRefusal);
        assertHostedByOpenVino("testRoundElementwiseComposedBitExact", sd.dsp());
    }

    @Test
    void testFmodElementwiseDeclinedNatively() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 8);
        SDVariable d = sd.placeHolder("d", DataType.FLOAT, 4, 8);
        SDVariable y = new FModOp(sd, x, d).outputVariable().rename("y");
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        // Pairs where the float32 quotient x / y rounds across an integer that the exact quotient does not reach
        // (3 / 0.1f, 1 / 0.1f, 5.5 / 1.1f, 100 / 0.7f, 4 / 0.4f), where v1::Mod (x - trunc(x / y) * y) is 0 or has the
        // wrong sign and fmodf is just under y; the huge quotient (1e10 / 3); a divisor of zero and of infinity, an
        // infinite dividend, NaN and the signed zeros, where the two answer differently or alike; and exactly
        // divisible pairs on which they agree.
        inputs.put("x", Nd4j.createFromArray(new float[]{
                3.0f, 1.0f, 0.3f, 5.5f, 100.0f, -3.0f, 3.0f, -3.0f,
                1e10f, 16777216.0f, 7.0f, -7.0f, 7.5f, 5.0f, 0.0f, -0.0f,
                1.0f, Float.POSITIVE_INFINITY, 3.0f, Float.NaN, 1e-30f, 123456.789f, 2.5f, 8.0f,
                0.9f, 6.0f, 0.7f, 1000.0f, 17.0f, 123.456f, -123.456f, 4.0f
        }).reshape(4, 8).dup());
        inputs.put("d", Nd4j.createFromArray(new float[]{
                0.1f, 0.1f, 0.1f, 1.1f, 0.7f, 0.1f, -0.1f, -0.1f,
                3.0f, 3.0f, 2.0f, 2.0f, 2.5f, 0.5f, 1.0f, 1.0f,
                0.0f, 3.0f, Float.POSITIVE_INFINITY, 1.0f, 3e-31f, 0.01f, 1e-3f, 0.2f,
                0.3f, 0.6f, 0.1f, 0.3f, 5.1f, 7.89f, 7.89f, 0.4f
        }).reshape(4, 8).dup());

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDspPinnedToOpenVino(sd, inputs, "y");
        assertOutputsBitExact("testFmodElementwiseDeclinedNatively", expected, actual);

        DspHandle handle = sd.dsp();
        assertNativeRangeDeclined("testFmodElementwiseDeclinedNatively", handle);
        // v1::Mod exists in the opset, but it is x - trunc(x / y) * y from a rounded quotient and not fmodf, and
        // v1::FloorMod floors instead: the refusal states the formula and where it leaves fmodf.
        assertPinRefused("testFmodElementwiseDeclinedNatively", handle,
                "ov::op::v1::Mod", "not the exact fmodf");
    }

    @Test
    void testErfcElementwiseDeclinedNatively() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 5);
        SDVariable y = sd.math().erfc("y", x);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.createFromArray(new float[]{
                0f, 0.25f, -0.25f, 0.5f, -0.5f, 0.84375f, -0.84375f, 1.0f, -1.0f, 1.25f,
                -1.25f, 2.0f, -2.0f, 6f, -6f, 1e-6f, -1e-6f, 3f, -3f, 0.9f
        }).reshape(4, 5).dup());

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDspPinnedToOpenVino(sd, inputs, "y");
        // opset16 has no erfc op, and 1 - erf(x) cancels in the tail.
        assertDeclinedByOpenVino("testErfcElementwiseDeclinedNatively", "erfc", expected, actual, sd.dsp(),
                "opset16 has no erfc op");
    }

    /**
     * The swish_mul graph against direct INDArray math, not against another SameDiff run: eager
     * and the OpenVINO island (its sigmoid translated onto the opset's Exp, which the lane always
     * admits) are each held to
     * sigmoid(a) * a * b, with the two halves of x taken by NDArrayIndex. Requesting y alone
     * leaves every intermediate to the executor's own allocation; requesting all of them
     * publishes each one.
     */
    @Test
    @DisplayName("swish_mul: eager and the OpenVINO island both equal direct math at y and every intermediate")
    void testSwishMulAgainstDirectMath() {
        int batch = 1, seq = 4, dim = 128;
        int halfDim = dim / 2;
        Nd4j.getRandom().setSeed(0x5EED);
        INDArray xValues = Nd4j.randn(DataType.FLOAT, batch, seq, dim);
        INDArray aRef = xValues.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, halfDim)).dup();
        INDArray bRef = xValues.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(halfDim, dim)).dup();
        // Native sigmoid (helpers off), as runEager's own helpers-off oracle: with helpers on it is oneDNN's eltwise_logistic.
        INDArray sigRef = NativeKernelReference.compute(() -> Transforms.sigmoid(aRef, true));
        INDArray siluRef = sigRef.mul(aRef);
        Map<String, INDArray> reference = new LinkedHashMap<>();
        reference.put("a", aRef);
        reference.put("b", bRef);
        reference.put("sig", sigRef);
        reference.put("silu", siluRef);
        reference.put("y", siluRef.mul(bRef));
        Map<String, INDArray> inputs = Map.of("x", xValues);

        for (String[] requested : new String[][]{{"y"}, {"a", "b", "sig", "silu", "y"}}) {
            Map<String, INDArray> expected = new LinkedHashMap<>();
            for (String name : requested) expected.put(name, reference.get(name));
            for (boolean dsp : new boolean[]{false, true}) {
                String context = "testSwishMulAgainstDirectMath " + (dsp ? "DSP" : "eager") + " " + Arrays.toString(requested);
                SameDiff sd = SameDiff.create();
                try {
                    SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, seq, dim);
                    SDVariable a = sd.stridedSlice("a", x,
                            new long[]{0, 0, 0}, new long[]{batch, seq, halfDim}, new long[]{1, 1, 1},
                            0, 0, 0, 0, 0);
                    SDVariable b = sd.stridedSlice("b", x,
                            new long[]{0, 0, halfDim}, new long[]{batch, seq, dim}, new long[]{1, 1, 1},
                            0, 0, 0, 0, 0);
                    sd.nn.sigmoid("sig", a).mul("silu", a).mul("y", b);
                    sd.setOutputs(requested);
                    assertOutputsMatch(context, expected,
                            dsp ? runDsp(sd, inputs, requested) : runEager(sd, inputs, requested), "sigmoid");
                    if (dsp) {
                        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                                context + " did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
                    }
                } finally {
                    sd.close();
                }
            }
        }
    }

    // ── Test 9: Prefill → Decode shape transition ───────────────────────────

    /**
     * Run a graph first with seq=4 (prefill), then with seq=1 (decode).
     * Tests that the DSP plan correctly handles the shape transition and
     * doesn't produce stale/wrong outputs after resegmentation.
     */
    @Test
    void testPrefillToDecodeTransition() {
        int batch = 1, dim = 128;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, -1, dim);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.02));
        SDVariable gamma = sd.var("gamma", Nd4j.ones(DataType.FLOAT, dim));

        SDVariable normed = sd.nn.rmsNorm("normed", x, gamma, 1e-6);
        // Flatten to 2D using -1 for dynamic batch*seq
        SDVariable flat = sd.reshape("flat", normed, -1, dim);
        SDVariable proj = sd.mmul("proj", flat, w);
        SDVariable y = sd.reshape("y", proj, batch, -1, dim);
        sd.setOutputs("y");

        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        InferenceSession.setDynamicShapePlanEnabled(true);

        // Phase 1: Prefill (seq=4)
        Map<String, INDArray> prefillInputs = new LinkedHashMap<>();
        prefillInputs.put("x", Nd4j.randn(DataType.FLOAT, batch, 4, dim));
        for (int i = 0; i < 3; i++) {
            sd.output(prefillInputs, "y");
        }

        // Phase 2: Decode (seq=1) — shape transition triggers resegment
        Map<String, INDArray> decodeInputs = new LinkedHashMap<>();
        decodeInputs.put("x", Nd4j.randn(DataType.FLOAT, batch, 1, dim));

        // Get reference for decode shape
        Map<String, INDArray> expected = runEager(sd, decodeInputs, "y");
        INDArray normedRows = runEager(sd, decodeInputs, "flat").get("flat").dup();

        // Run DSP decode iterations
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        InferenceSession.setDynamicShapePlanEnabled(true);

        Map<String, INDArray> actual = null;
        for (int i = 0; i < 10; i++) {
            actual = sd.output(decodeInputs, "y");
        }
        // The decode-shape plan's matmul is the vendor contraction over native's normalized rows.
        assertOutputWithinMatmul("testPrefillToDecodeTransition", "y", expected, actual, normedRows, w.getArr(), 1.0);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "post-resegment decode shape did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 10: Conv2D — layout / padding / weights-format matrix ─────────

    /**
     * NCHW conv2d with explicit bias, default (YXIO) weights format, VALID padding.
     */
    @Test
    void testConv2dNchwValidWithBias() {
        int batch = 1, iC = 3, oC = 4, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kH, kW, iC, oC).muli(0.1));
        SDVariable b = sd.var("b", Nd4j.randn(DataType.FLOAT, oC).muli(0.1));
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NCHW)
                .weightsFormat(WeightsFormat.YXIO)
                .build();
        SDVariable y = sd.cnn.conv2d("y", x, w, b, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputWithinContraction("testConv2dNchwValidWithBias", sd, "y", inputs, expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "conv2d (NCHW, VALID, bias) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /**
     * NCHW conv2d, stride 2 SAME padding with an odd total-pad (asymmetric
     * begin/end padding: iH=iW=8, k=3, s=2 -> totalPad=1 -> pad_begin=0, pad_end=1).
     */
    @Test
    void testConv2dNchwSameAsymmetricPadding() {
        int batch = 1, iC = 3, oC = 4, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kH, kW, iC, oC).muli(0.1));
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(2).sW(2).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.SAME)
                .dataFormat(Conv2DConfig.NCHW)
                .weightsFormat(WeightsFormat.YXIO)
                .build();
        SDVariable y = sd.cnn.conv2d("y", x, w, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputWithinContraction("testConv2dNchwSameAsymmetricPadding", sd, "y", inputs, expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "conv2d (NCHW, SAME, asymmetric pad) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /** NHWC conv2d with explicit bias, VALID padding. */
    @Test
    void testConv2dNhwcValidWithBias() {
        int batch = 1, iC = 3, oC = 4, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iH, iW, iC);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kH, kW, iC, oC).muli(0.1));
        SDVariable b = sd.var("b", Nd4j.randn(DataType.FLOAT, oC).muli(0.1));
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NHWC)
                .weightsFormat(WeightsFormat.YXIO)
                .build();
        SDVariable y = sd.cnn.conv2d("y", x, w, b, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iH, iW, iC));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputWithinContraction("testConv2dNhwcValidWithBias", sd, "y", inputs, expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "conv2d (NHWC, VALID, bias) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /** NCHW conv2d with weights laid out OIYX ([oC, iC, kH, kW]) instead of the default YXIO. */
    @Test
    void testConv2dWeightsFormatOIYX() {
        int batch = 1, iC = 3, oC = 4, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, oC, iC, kH, kW).muli(0.1));
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NCHW)
                .weightsFormat(WeightsFormat.OIYX)
                .build();
        SDVariable y = sd.cnn.conv2d("y", x, w, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputWithinContraction("testConv2dWeightsFormatOIYX", sd, "y", inputs, expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "conv2d (OIYX weights) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /** NCHW conv2d with weights laid out OYXI ([oC, kH, kW, iC]). */
    @Test
    void testConv2dWeightsFormatOYXI() {
        int batch = 1, iC = 3, oC = 4, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, oC, kH, kW, iC).muli(0.1));
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NCHW)
                .weightsFormat(WeightsFormat.OYXI)
                .build();
        SDVariable y = sd.cnn.conv2d("y", x, w, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputWithinContraction("testConv2dWeightsFormatOYXI", sd, "y", inputs, expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "conv2d (OYXI weights) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 11: Conv3D (dispatched internally as "conv3d") ────────────────

    /** NDHWC conv3d with explicit bias, VALID padding. */
    @Test
    void testConv3dDefaultNdhwcValidWithBias() {
        int batch = 1, iC = 2, oC = 3, iD = 6, iH = 6, iW = 6, kD = 3, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iD, iH, iW, iC);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kD, kH, kW, iC, oC).muli(0.1));
        SDVariable b = sd.var("b", Nd4j.randn(DataType.FLOAT, oC).muli(0.1));
        Conv3DConfig cfg = Conv3DConfig.builder()
                .kD(kD).kH(kH).kW(kW).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                .biasUsed(true)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv3DConfig.NDHWC)
                .build();
        SDVariable y = sd.cnn.conv3d("y", x, w, b, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iD, iH, iW, iC));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputWithinContraction("testConv3dDefaultNdhwcValidWithBias", sd, "y", inputs, expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "conv3d (NDHWC, VALID, bias) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /** NDHWC conv3d, no bias, SAME padding. */
    @Test
    void testConv3dSamePadding() {
        int batch = 1, iC = 2, oC = 3, iD = 6, iH = 6, iW = 6, kD = 3, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iD, iH, iW, iC);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kD, kH, kW, iC, oC).muli(0.1));
        Conv3DConfig cfg = Conv3DConfig.builder()
                .kD(kD).kH(kH).kW(kW).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                .biasUsed(false)
                .paddingMode(PaddingMode.SAME)
                .dataFormat(Conv3DConfig.NDHWC)
                .build();
        SDVariable y = sd.cnn.conv3d("y", x, w, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iD, iH, iW, iC));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputWithinContraction("testConv3dSamePadding", sd, "y", inputs, expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "conv3d (NDHWC, SAME) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 12: DepthwiseConv2D (multiplier > 1) ───────────────────────────

    @Test
    void testDepthwiseConv2dMultiplierNchw() {
        int batch = 1, iC = 2, multiplier = 3, iH = 6, iW = 6, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kH, kW, iC, multiplier).muli(0.1));
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NCHW)
                .build();
        SDVariable y = sd.cnn.depthWiseConv2d("y", x, w, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputWithinContraction("testDepthwiseConv2dMultiplierNchw", sd, "y", inputs, expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "depthwise_conv2d (NCHW) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testDepthwiseConv2dMultiplierNhwc() {
        int batch = 1, iC = 2, multiplier = 3, iH = 6, iW = 6, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iH, iW, iC);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kH, kW, iC, multiplier).muli(0.1));
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NHWC)
                .build();
        SDVariable y = sd.cnn.depthWiseConv2d("y", x, w, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iH, iW, iC));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputWithinContraction("testDepthwiseConv2dMultiplierNhwc", sd, "y", inputs, expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "depthwise_conv2d (NHWC) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 13: MaxPool2D / AvgPool2D — padding / divisor / layout matrix ──

    /**
     * maxpool2d, stride 2 SAME padding with an asymmetric total pad (see Conv2D SAME test above). A floating max pool
     * runs natively: native's rule is the NaN-first window maximum (ADR-0182; the first in-range tap seeds the fold, the
     * first NaN wins with its own bits, an all-padding window writes +0), which its POOL/1 region states
     * (RowDispatch.cpp's kWindowMaxNanFirstPolicy, windowMaxPolicyOf) and no vendor mapping does -- every POOL/1 tuple
     * pins the seed composition seed_pick(MaxPool(seed_pick(tap))), which drops a NaN (RowDispatch.cpp:859-864). The
     * plan therefore runs it as a native range, held to native's bits.
     */
    @Test
    void testMaxPool2dSameAsymmetricPadding() {
        int batch = 1, iC = 2, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        Pooling2DConfig cfg = Pooling2DConfig.builder()
                .kH(kH).kW(kW).sH(2).sW(2).pH(0).pW(0).dH(1).dW(1)
                .type(Pooling2DType.MAX)
                .paddingMode(PaddingMode.SAME)
                .isNHWC(false)
                .build();
        SDVariable y = sd.cnn.maxPooling2d("y", x, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsBitExact("testMaxPool2dSameAsymmetricPadding", expected, actual);

        // openVinoWindowMaxFold implements native's NaN-first window max bit-exactly, so OpenVINO hosts the segment.
        assertHostedByOpenVino("testMaxPool2dSameAsymmetricPadding", sd.dsp());
    }

    /** Every storage the OpenVINO lane holds (kHoldableCarriers), at padding 0 (every window full) and 2 (empty windows). */
    static Stream<Arguments> maxPoolNanFirstStorages() {
        DataType[] types = {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE, DataType.BYTE,
                DataType.UBYTE, DataType.SHORT, DataType.UINT16, DataType.INT, DataType.UINT32, DataType.LONG,
                DataType.UINT64, DataType.BOOL};
        Stream.Builder<Arguments> cases = Stream.builder();
        for (DataType type : types) {
            for (int pad : new int[]{0, 2}) {
                cases.add(Arguments.of(type, pad));
            }
        }
        return cases.build();
    }

    /**
     * The raw bits, in a float storage, of {NaN A (signalling, +), NaN B (quiet, -, another payload), -0, 1, 3, 2, 5, -1,
     * -inf}.
     */
    private static long[] floatEdgeBits(DataType type) {
        switch (type) {
            case FLOAT:
                return new long[]{0x7f800001L, 0xffc00002L, 0x80000000L, 0x3f800000L, 0x40400000L, 0x40000000L,
                        0x40a00000L, 0xbf800000L, 0xff800000L};
            case HALF:
                return new long[]{0x7c01L, 0xfe02L, 0x8000L, 0x3c00L, 0x4200L, 0x4000L, 0x4500L, 0xbc00L, 0xfc00L};
            case BFLOAT16:
                return new long[]{0x7f81L, 0xffc2L, 0x8000L, 0x3f80L, 0x4040L, 0x4000L, 0x40a0L, 0xbf80L, 0xff80L};
            case DOUBLE:
                return new long[]{0x7ff0000000000001L, 0xfff8000000000002L, 0x8000000000000000L, 0x3ff0000000000000L,
                        0x4008000000000000L, 0x4000000000000000L, 0x4014000000000000L, 0xbff0000000000000L,
                        0xfff0000000000000L};
            default:
                throw new IllegalArgumentException("not a float storage: " + type);
        }
    }

    /** {@code array} reinterpreted as the same-width {@code target} (BitCast moves bytes, never values). */
    private static INDArray bitCast(INDArray array, DataType target) {
        INDArray out = Nd4j.create(target, array.shape());
        Nd4j.exec(new BitCast(array, target, out));
        return out;
    }

    /** A {@code type} array of {@code shape} whose elements hold exactly {@code bits} (row-major). */
    private static INDArray fromBits(DataType type, long[] bits, long... shape) {
        INDArray flat;
        switch (type) {
            case FLOAT:
            case UINT32: {
                int[] words = new int[bits.length];
                for (int i = 0; i < bits.length; i++) {
                    words[i] = (int) bits[i];
                }
                flat = bitCast(Nd4j.createFromArray(words), type);
                break;
            }
            case HALF:
            case BFLOAT16:
                flat = bitCast(Nd4j.createFromArray(bits).castTo(DataType.UINT16), type);
                break;
            case DOUBLE:
            case UINT64:
                flat = bitCast(Nd4j.createFromArray(bits), type);
                break;
            default:
                flat = Nd4j.createFromArray(bits).castTo(type);
                break;
        }
        return flat.reshape(shape).dup();
    }

    /** The raw bits of every element of {@code array}, row-major, zero-extended from the storage width. */
    private static long[] rawBits(INDArray array) {
        INDArray dense = array.dup();
        INDArray words;
        long mask = -1L;
        switch (dense.dataType()) {
            case HALF:
            case BFLOAT16:
                words = bitCast(dense, DataType.SHORT);
                mask = 0xffffL;
                break;
            case FLOAT:
                words = bitCast(dense, DataType.INT);
                mask = 0xffffffffL;
                break;
            case DOUBLE:
            case UINT64:
                words = bitCast(dense, DataType.LONG);
                break;
            default:
                words = dense;
                break;
        }
        long[] bits = words.castTo(DataType.LONG).reshape(words.length()).toLongVector();
        for (int i = 0; i < bits.length; i++) {
            bits[i] &= mask;
        }
        return bits;
    }

    /**
     * maxpool2d over ADR-0182's edges at every storage the OpenVINO lane holds: a 2x2 window over a 4x4 image, padding 0
     * (every window full) or 2 (the border windows hold no in-range tap: 0, +0 for a float). Floats: two NaNs with
     * different payloads, signs and quietness (the first in tap order wins with its own bits); -0 / +0 ties in both
     * orders (the earlier tap wins); a NaN after a larger finite value; an all -inf window. Integers: MIN and MAX, and
     * for an unsigned storage values above the signed range (an order that compares them signed fails). The OpenVINO
     * MaxPool mapping states the region's max_policy and folds native's rule on bits (RowDispatch.h windowTapPlan,
     * OpenVinoKernelExprLane.cpp openVinoWindowMaxFold), so the island owns the slot and must match native bit for bit.
     */
    @ParameterizedTest(name = "{0} pad={1}")
    @MethodSource("maxPoolNanFirstStorages")
    void testMaxPool2dNanFirstEdges(DataType type, int pad) {
        int batch = 1, iC = 1, iH = 4, iW = 4, k = 2;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", type, batch, iC, iH, iW);
        Pooling2DConfig cfg = Pooling2DConfig.builder()
                .kH(k).kW(k).sH(1).sW(1).pH(pad).pW(pad).dH(1).dW(1)
                .type(Pooling2DType.MAX)
                .paddingMode(PaddingMode.VALID)
                .isNHWC(false)
                .build();
        sd.cnn.maxPooling2d("y", x, cfg);
        sd.setOutputs("y");

        long[] grid;
        if (type.isFPType()) {
            long[] e = floatEdgeBits(type);
            long nanA = e[0], nanB = e[1], negZero = e[2], one = e[3], three = e[4], two = e[5], five = e[6];
            long minusOne = e[7], negInf = e[8];
            grid = new long[]{
                    nanA, nanB, negZero, 0L,
                    one, three, 0L, negZero,
                    negInf, negInf, two, nanB,
                    negInf, negInf, five, minusOne};
        } else if (type == DataType.BOOL) {
            grid = new long[]{0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1};
        } else if (type == DataType.UBYTE || type == DataType.UINT16 || type == DataType.UINT32
                || type == DataType.UINT64) {
            long max = type == DataType.UBYTE ? 0xffL : type == DataType.UINT16 ? 0xffffL
                    : type == DataType.UINT32 ? 0xffffffffL : -1L;
            grid = new long[]{0, max, max - 1, 0, 1, 3, 0, 7, 0, 0, 2, max, 0, 0, 5, 1};
        } else {
            long min = type == DataType.BYTE ? Byte.MIN_VALUE : type == DataType.SHORT ? Short.MIN_VALUE
                    : type == DataType.INT ? Integer.MIN_VALUE : Long.MIN_VALUE;
            long max = type == DataType.BYTE ? Byte.MAX_VALUE : type == DataType.SHORT ? Short.MAX_VALUE
                    : type == DataType.INT ? Integer.MAX_VALUE : Long.MAX_VALUE;
            grid = new long[]{min, max, -1, 0, 1, 3, 0, -1, min, min, 2, max, min, min, 5, -1};
        }
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", fromBits(type, grid, batch, iC, iH, iW));
        String label = "testMaxPool2dNanFirstEdges " + type + " pad=" + pad;

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        long[] reference = rawBits(expected.get("y"));
        if (type.isFPType() && pad == 2) {
            // The reference itself holds each edge (output [oh, ow] of the 7x7 result reads input rows oh-2..oh-1,
            // columns ow-2..ow-1).
            long[] e = floatEdgeBits(type);
            int ow = 7;
            assertEquals(0L, reference[0], label + ": empty window is +0");
            assertEquals(e[0], reference[2 * ow + 2], label + ": first NaN wins with its bits");
            assertEquals(e[1], reference[2 * ow + 3], label + ": the first tap's NaN wins with its bits");
            assertEquals(e[2], reference[2 * ow + 4], label + ": -0 first keeps -0");
            assertEquals(0L, reference[2 * ow + 5], label + ": +0 first keeps +0");
            assertEquals(e[1], reference[3 * ow + 4], label + ": a NaN after a larger value wins");
            assertEquals(e[8], reference[4 * ow + 2], label + ": an all -inf window is -inf");
        }

        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertArrayEquals(reference, rawBits(actual.get("y")), label + ": OpenVINO max pool differs from native");
        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                label + " did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /** avgpool2d, SAME padding, extraParam0=0 (exclude padding from the divisor). */
    @Test
    void testAvgPool2dSameExcludePadding() {
        int batch = 1, iC = 2, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        Pooling2DConfig cfg = Pooling2DConfig.builder()
                .kH(kH).kW(kW).sH(2).sW(2).pH(0).pW(0).dH(1).dW(1)
                .type(Pooling2DType.AVG)
                .divisor(Divisor.EXCLUDE_PADDING)
                .paddingMode(PaddingMode.SAME)
                .isNHWC(false)
                .build();
        SDVariable y = sd.cnn.avgPooling2d("y", x, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testAvgPool2dSameExcludePadding", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "avgpool2d (SAME, exclude-pad) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /** avgpool2d, SAME padding, extraParam0=1 (include padding in the divisor). */
    @Test
    void testAvgPool2dSameIncludePadding() {
        int batch = 1, iC = 2, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        Pooling2DConfig cfg = Pooling2DConfig.builder()
                .kH(kH).kW(kW).sH(2).sW(2).pH(0).pW(0).dH(1).dW(1)
                .type(Pooling2DType.AVG)
                .divisor(Divisor.INCLUDE_PADDING)
                .paddingMode(PaddingMode.SAME)
                .isNHWC(false)
                .build();
        SDVariable y = sd.cnn.avgPooling2d("y", x, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testAvgPool2dSameIncludePadding", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "avgpool2d (SAME, include-pad) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /**
     * maxpool2d, NHWC layout, VALID padding. A floating max pool runs natively (ADR-0182, RowDispatch.cpp:859-864):
     * see {@link #testMaxPool2dSameAsymmetricPadding}.
     */
    @Test
    void testMaxPool2dNhwc() {
        int batch = 1, iC = 2, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iH, iW, iC);
        Pooling2DConfig cfg = Pooling2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .type(Pooling2DType.MAX)
                .paddingMode(PaddingMode.VALID)
                .isNHWC(true)
                .build();
        SDVariable y = sd.cnn.maxPooling2d("y", x, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iH, iW, iC));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsBitExact("testMaxPool2dNhwc", expected, actual);

        // openVinoWindowMaxFold implements native's NaN-first window max bit-exactly, so OpenVINO hosts the segment.
        assertHostedByOpenVino("testMaxPool2dNhwc", sd.dsp());
    }

    /** avgpool2d, NHWC layout, VALID padding, exclude-padding divisor. */
    @Test
    void testAvgPool2dNhwc() {
        int batch = 1, iC = 2, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iH, iW, iC);
        Pooling2DConfig cfg = Pooling2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .type(Pooling2DType.AVG)
                .divisor(Divisor.EXCLUDE_PADDING)
                .paddingMode(PaddingMode.VALID)
                .isNHWC(true)
                .build();
        SDVariable y = sd.cnn.avgPooling2d("y", x, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iH, iW, iC));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testAvgPool2dNhwc", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "avgpool2d (NHWC, VALID, exclude-pad) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 14: Deconv2D / Deconv3D — VALID+bias vs SAME ───────────────────

    @Test
    void testDeconv2dDefaultValidWithBias() {
        int batch = 1, iC = 4, oC = 3, iH = 4, iW = 4, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        // DeConv2DConfig has no wFormat knob, so sd.cnn.deconv2d always lowers to the
        // native default wFormat=0, which deconv2d.cpp documents (and shape-checks) as
        // [kH, kW, oC, iC] -- not [iC, oC, kH, kW].
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kH, kW, oC, iC).muli(0.1));
        SDVariable b = sd.var("b", Nd4j.randn(DataType.FLOAT, oC).muli(0.1));
        DeConv2DConfig cfg = DeConv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .isSameMode(false)
                .dataFormat(DeConv2DConfig.NCHW)
                .build();
        SDVariable y = sd.cnn.deconv2d("y", x, w, b, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputWithinContraction("testDeconv2dDefaultValidWithBias", sd, "y", inputs, expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "deconv2d (VALID, bias) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testDeconv2dSamePadding() {
        int batch = 1, iC = 4, oC = 3, iH = 4, iW = 4, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        // See testDeconv2dDefaultValidWithBias: native wFormat=0 expects [kH, kW, oC, iC].
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kH, kW, oC, iC).muli(0.1));
        DeConv2DConfig cfg = DeConv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .isSameMode(true)
                .dataFormat(DeConv2DConfig.NCHW)
                .build();
        SDVariable y = sd.cnn.deconv2d("y", x, w, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputWithinContraction("testDeconv2dSamePadding", sd, "y", inputs, expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "deconv2d (SAME) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testDeconv3dDefaultValidWithBias() {
        int batch = 1, iC = 4, oC = 3, iD = 4, iH = 4, iW = 4, kD = 3, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iD, iH, iW);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kD, kH, kW, oC, iC).muli(0.1));
        SDVariable b = sd.var("b", Nd4j.randn(DataType.FLOAT, oC).muli(0.1));
        DeConv3DConfig cfg = DeConv3DConfig.builder()
                .kD(kD).kH(kH).kW(kW).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                .isSameMode(false)
                .dataFormat(DeConv3DConfig.NCDHW)
                .build();
        SDVariable y = sd.cnn.deconv3d("y", x, w, b, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iD, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputWithinContraction("testDeconv3dDefaultValidWithBias", sd, "y", inputs, expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "deconv3d (VALID, bias) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testDeconv3dSamePadding() {
        int batch = 1, iC = 4, oC = 3, iD = 4, iH = 4, iW = 4, kD = 3, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iD, iH, iW);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kD, kH, kW, oC, iC).muli(0.1));
        DeConv3DConfig cfg = DeConv3DConfig.builder()
                .kD(kD).kH(kH).kW(kW).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                .isSameMode(true)
                .dataFormat(DeConv3DConfig.NCDHW)
                .build();
        SDVariable y = sd.cnn.deconv3d("y", x, w, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iD, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputWithinContraction("testDeconv3dSamePadding", sd, "y", inputs, expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "deconv3d (SAME) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 15: Reductions — sum/mean/max/min/prod/norm1/norm2/normmax ────

    @Test
    void testReduceSumFullReductionRank3() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        SDVariable y = sd.sum(x, false); // no axes -> full reduction
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceSumFullReductionRank3", expected, actual);

        // A floating SUM is lowered through CumSum in native's own association (nativeOrderFloatSum), so the
        // lane takes the one-op segment.
        assertHostedByOpenVino("testReduceSumFullReductionRank3", sd.dsp());
    }

    @Test
    void testReduceMeanExplicitNegativeAxes() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        SDVariable y = sd.mean(x, false, -1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceMeanExplicitNegativeAxes", expected, actual);

        assertHostedByOpenVino("testReduceMeanExplicitNegativeAxes", sd.dsp());
    }

    @Test
    void testReduceMaxKeepDimsTrue() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        SDVariable y = sd.max(x, true, 1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceMaxKeepDimsTrue", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_max (keepDims) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceMinFullReduction() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        SDVariable y = sd.min(x, false);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceMinFullReduction", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_min (full reduction) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceProdExplicitAxes() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        SDVariable y = sd.prod(x, false, 0, 2);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        // Keep values near 1.0 so products don't overflow/underflow float range.
        inputs.put("x", Nd4j.rand(DataType.FLOAT, 2, 3, 4).muli(0.5).addi(0.75));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());

        // No route declines on fold order (NumericsPermission.h: the reassociated-folds permission is gone), so the lane
        // AUTO picks may take a floating PROD. One that folds in its library's own order (oneDNN Graph's ReduceProd,
        // nativeFoldOrder = false) is held to the PROD fold envelope over this call's magnitude and fold length (8 terms
        // per output: axes 0 and 2 of [2, 3, 4]); a framework-order fold, or the native range FunctionalReplay runs,
        // owes native its bits.
        DspHandle handle = sd.dsp();
        assertTrue(handle.numSegments() > 0, "testReduceProdExplicitAxes: no DSP segment was compiled");
        String backend = handle.segmentCompiledBackend(0);
        LaneUnderTest lane = LaneUnderTest.owningLane(backend);
        if (lane == null) {
            assertTrue(backend.contains("FunctionalReplay"), "testReduceProdExplicitAxes: segment 0 was compiled by '"
                    + backend + "', which no lane under test owns");
            assertOutputsBitExact("testReduceProdExplicitAxes", expected, actual);
            return;
        }
        KernelCatalogComparison.assertFoldMatchesNative(lane.engineName(), FoldUlp.Family.PROD,
                "testReduceProdExplicitAxes output '" + y.name() + "' on " + backend, expected.get(y.name()),
                actual.get(y.name()), FoldMagnitude.absProduct(inputs.get("x"), false, 0, 2), 8, 0.0);
        if (lane == LaneUnderTest.OPENVINO) assertCompiledInIsland("testReduceProdExplicitAxes", handle);
    }

    @Test
    void testReduceNorm1AxisKeepDims() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        SDVariable y = sd.norm1(x, true, -1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceNorm1AxisKeepDims", expected, actual);

        assertHostedByOpenVino("testReduceNorm1AxisKeepDims", sd.dsp());
    }

    @Test
    void testReduceNorm2NegativeAxis() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        SDVariable y = sd.norm2(x, false, -2);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceNorm2NegativeAxis", expected, actual);

        assertHostedByOpenVino("testReduceNorm2NegativeAxis", sd.dsp());
    }

    @Test
    void testReduceNormMaxFullReduction() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        SDVariable y = sd.normmax(x, false);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceNormMaxFullReduction", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_normmax (full reduction) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceLogSumExpLargeInputs() {
        // logsumexp's exponential is the opset's Exp, which the lane always admits.
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        // The shift in front keeps a lane op in the range whatever the lane decides about the logsumexp
        // program itself, so the segment is OpenVINO's either way and the value is held to native's.
        SDVariable shifted = x.sub("shifted", 30.0);
        SDVariable y = sd.math.logSumExp(shifted, -1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        // Large magnitude values of both signs force the numerically-stable max-shift path on both sides.
        inputs.put("x", Nd4j.rand(DataType.FLOAT, 2, 3, 4).muli(60.0));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceLogSumExpLargeInputs", expected, actual, "reduce_logsumexp", "exp");

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_logsumexp (large inputs) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 15b: zero-length reduced axis — sum/mean/max/min/prod, both keepDims ──
    //
    // ADR-0135 #22 gap: none of the reduce lowerings in OpenVinoGraphBackend special-case
    // a statically zero-sized reduced axis (confirmed by reading reduce_sum.cpp, reduceMean.cpp,
    // reduce_max.cpp, reduce_min.cpp, reduce_prod.cpp, and OpenVinoGraphBackend.cpp directly --
    // no empty/zero-length-axis branch exists in the reduce lowering block or in
    // ovOpContractNativeReason). Native itself is asymmetric here: reduce_sum/reduce_mean/
    // reduce_min fall straight through to the generic reduceAlongDimension identity (0, NaN-from-
    // 0/0, and the Min identity respectively), while reduce_max/reduce_prod explicitly short-circuit
    // on input->lengthOf()==0 and assign(1) across the whole output -- a numpy-compat
    // "prod-of-empty-is-1" quirk applied to max too, regardless of keepDims shape. These tests do
    // not hardcode any of that -- they compare DSP-OpenVINO's output against runEager() directly,
    // so whatever native actually produces is the correctness reference (AGENTS.md: native is the
    // reference, lowerings must replicate its quirks exactly). Input shape [2, 0, 3] mirrors the
    // established zero-length-axis convention in EmptyTests#testEmptyReduction_1/_2; axis 1 (the
    // zero-length axis) is reduced in every case below.

    @Test
    void testReduceSumZeroLengthAxisKeepDimsTrue() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 0, 3);
        SDVariable y = sd.sum(x, true, 1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.create(DataType.FLOAT, 2, 0, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceSumZeroLengthAxisKeepDimsTrue", expected, actual);

        assertTakenWholeOrDeclined("testReduceSumZeroLengthAxisKeepDimsTrue", sd.dsp());
    }

    @Test
    void testReduceSumZeroLengthAxisKeepDimsFalse() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 0, 3);
        SDVariable y = sd.sum(x, false, 1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.create(DataType.FLOAT, 2, 0, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceSumZeroLengthAxisKeepDimsFalse", expected, actual);

        assertTakenWholeOrDeclined("testReduceSumZeroLengthAxisKeepDimsFalse", sd.dsp());
    }

    @Test
    void testReduceMeanZeroLengthAxisKeepDimsTrue() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 0, 3);
        SDVariable y = sd.mean(x, true, 1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.create(DataType.FLOAT, 2, 0, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceMeanZeroLengthAxisKeepDimsTrue", expected, actual);

        assertTakenWholeOrDeclined("testReduceMeanZeroLengthAxisKeepDimsTrue", sd.dsp());
    }

    @Test
    void testReduceMeanZeroLengthAxisKeepDimsFalse() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 0, 3);
        SDVariable y = sd.mean(x, false, 1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.create(DataType.FLOAT, 2, 0, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceMeanZeroLengthAxisKeepDimsFalse", expected, actual);

        assertTakenWholeOrDeclined("testReduceMeanZeroLengthAxisKeepDimsFalse", sd.dsp());
    }

    @Test
    void testReduceMaxZeroLengthAxisKeepDimsTrue() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 0, 3);
        SDVariable y = sd.max(x, true, 1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.create(DataType.FLOAT, 2, 0, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceMaxZeroLengthAxisKeepDimsTrue", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_max (zero-length reduced axis, keepDims=true) did not compile via OpenVINO: "
                        + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceMaxZeroLengthAxisKeepDimsFalse() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 0, 3);
        SDVariable y = sd.max(x, false, 1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.create(DataType.FLOAT, 2, 0, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceMaxZeroLengthAxisKeepDimsFalse", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_max (zero-length reduced axis, keepDims=false) did not compile via OpenVINO: "
                        + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceMinZeroLengthAxisKeepDimsTrue() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 0, 3);
        SDVariable y = sd.min(x, true, 1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.create(DataType.FLOAT, 2, 0, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceMinZeroLengthAxisKeepDimsTrue", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_min (zero-length reduced axis, keepDims=true) did not compile via OpenVINO: "
                        + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceMinZeroLengthAxisKeepDimsFalse() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 0, 3);
        SDVariable y = sd.min(x, false, 1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.create(DataType.FLOAT, 2, 0, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceMinZeroLengthAxisKeepDimsFalse", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_min (zero-length reduced axis, keepDims=false) did not compile via OpenVINO: "
                        + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceProdZeroLengthAxisKeepDimsTrue() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 0, 3);
        SDVariable y = sd.prod(x, true, 1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.create(DataType.FLOAT, 2, 0, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceProdZeroLengthAxisKeepDimsTrue", expected, actual);

        assertTakenWholeOrDeclined("testReduceProdZeroLengthAxisKeepDimsTrue", sd.dsp());
    }

    @Test
    void testReduceProdZeroLengthAxisKeepDimsFalse() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 0, 3);
        SDVariable y = sd.prod(x, false, 1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.create(DataType.FLOAT, 2, 0, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceProdZeroLengthAxisKeepDimsFalse", expected, actual);

        assertTakenWholeOrDeclined("testReduceProdZeroLengthAxisKeepDimsFalse", sd.dsp());
    }

    // The zero-length-axis tests above compare DSP against native for sum/mean/prod. Whether the lane takes
    // a plan whose reduced axis is empty is the dispatcher's admission of that program (a floating SUM and
    // mean are lowered in native's association; a floating PROD has no ordered opset primitive), so the
    // ADR-0135 #22 question those tests were written for -- does an OpenVINO-hosted segment still produce
    // native's value for an empty reduced axis -- is asked here with the segment pinned to OpenVINO: a pin
    // the lane takes must compile whole and equal native's value, and a pin it refuses leaves the segment on
    // native, whose value is the reference either way.

    /**
     * Zero-length reduced axis ({@code [2, 0, 3]}, axis 1) of a floating fold, with the segment pinned to
     * OpenVINO: the output must equal native's; a pin the lane takes must own the segment with every
     * operation compiled into its island, and a pin the lane refuses must be an admission refusal that
     * leaves no segment owned by OpenVINO.
     */
    private void assertZeroLengthReducePinnedToOpenVino(String testName, String reduce, boolean keepDims) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 0, 3);
        SDVariable y;
        switch (reduce) {
            case "sum":
                y = sd.sum(x, keepDims, 1);
                break;
            case "mean":
                y = sd.mean(x, keepDims, 1);
                break;
            case "prod":
                y = sd.prod(x, keepDims, 1);
                break;
            default:
                throw new IllegalArgumentException("unsupported reduce: " + reduce);
        }
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.create(DataType.FLOAT, 2, 0, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDspPinnedToOpenVino(sd, inputs, y.name());
        assertOutputsMatch(testName, expected, actual);

        DspHandle handle = sd.dsp();
        if (pinRefusal == null) {
            assertHostedByOpenVino(testName + " (reduce_" + reduce + ", zero-length reduced axis, keepDims=" + keepDims
                    + ")", handle);
        } else {
            assertPinRefused(testName + " (reduce_" + reduce + ", zero-length reduced axis, keepDims=" + keepDims
                    + ")", handle);
        }
    }

    @Test
    void testReduceSumZeroLengthAxisKeepDimsTruePinnedToOpenVino() {
        assertZeroLengthReducePinnedToOpenVino("testReduceSumZeroLengthAxisKeepDimsTruePinnedToOpenVino", "sum", true);
    }

    @Test
    void testReduceSumZeroLengthAxisKeepDimsFalsePinnedToOpenVino() {
        assertZeroLengthReducePinnedToOpenVino("testReduceSumZeroLengthAxisKeepDimsFalsePinnedToOpenVino", "sum", false);
    }

    @Test
    void testReduceMeanZeroLengthAxisKeepDimsTruePinnedToOpenVino() {
        assertZeroLengthReducePinnedToOpenVino("testReduceMeanZeroLengthAxisKeepDimsTruePinnedToOpenVino", "mean", true);
    }

    @Test
    void testReduceMeanZeroLengthAxisKeepDimsFalsePinnedToOpenVino() {
        assertZeroLengthReducePinnedToOpenVino("testReduceMeanZeroLengthAxisKeepDimsFalsePinnedToOpenVino", "mean", false);
    }

    @Test
    void testReduceProdZeroLengthAxisKeepDimsTruePinnedToOpenVino() {
        assertZeroLengthReducePinnedToOpenVino("testReduceProdZeroLengthAxisKeepDimsTruePinnedToOpenVino", "prod", true);
    }

    @Test
    void testReduceProdZeroLengthAxisKeepDimsFalsePinnedToOpenVino() {
        assertZeroLengthReducePinnedToOpenVino("testReduceProdZeroLengthAxisKeepDimsFalsePinnedToOpenVino", "prod", false);
    }

    // ── Test 16: reduce_variance / reduce_stdev — no high-level SDVariable wrapper ──
    //
    // sd.math().variance()/standardDeviation() map to the legacy "var"/"std" ops
    // (impl.summarystats.Variance/StandardDeviation), NOT to the "reduce_variance"/
    // "reduce_stdev" CUSTOM_OPs this backend lowers. There is no SDVariable-level
    // wrapper for those two forward ops anywhere in nd4j-api, so they're built
    // directly, mirroring the exact pattern BatchNorm/Variance/etc. use internally.

    // reduce_variance / reduce_stdev: the coupled MOMENTS fold (n, mean, M2) has no opset primitive, so the lane
    // declines it centrally (a monoid whose REDUCE returns a whole fold state, for a lane that declares no
    // coverage for it) and a segment holding only one of them is a native range (ADR-0184). The bit-exact
    // comparison against native is unchanged; each test below asserts the native-range decline under AUTO, and
    // its PinnedToOpenVino twin asserts that a segment override is refused with the lane's admission reason
    // while the value stays native's.

    @Test
    void testReduceVarianceBiasCorrectedViaBArgs() {
        checkReduceVarianceBiasCorrectedViaBArgs(false);
    }

    @Test
    void testReduceVarianceBiasCorrectedViaBArgsPinnedToOpenVino() {
        checkReduceVarianceBiasCorrectedViaBArgs(true);
    }

    private void checkReduceVarianceBiasCorrectedViaBArgs(boolean pinOpenVino) {
        final String testName = "testReduceVarianceBiasCorrectedViaBArgs" + (pinOpenVino ? "PinnedToOpenVino" : "");
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        DynamicCustomOp op = new DynamicCustomOp("reduce_variance", sd, new SDVariable[]{x}) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
                // reduce_variance always outputs the same floating dtype as its input,
                // matching Variance.calculateOutputDataTypes's FP-in/FP-out rule; there is
                // no SDVariable-level wrapper for this CUSTOM_OP (see the comment above),
                // so raw construction must supply this itself rather than inheriting one.
                return Collections.singletonList(dataTypes.get(0));
            }
        };
        op.addIArgument(-1); // reduce along the last axis
        op.addBArgument(false, true); // keepDims=false, biasCorrected=true
        SDVariable y = op.outputVariable();
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = pinOpenVino ? runDspPinnedToOpenVino(sd, inputs, y.name())
                : runDsp(sd, inputs, y.name());
        assertOutputsBitExact(testName, expected, actual);
        if (pinOpenVino) {
            assertPinRefused(testName, sd.dsp());
        } else {
            assertNativeRangeDeclined(testName, sd.dsp());
        }
    }

    /**
     * Regression test for the reduce_variance/reduce_stdev bArgs-vs-tArgs precedence fix:
     * reduceVariance.cpp only reads biasCorrected from B_ARG(1) when bArgs.size() > 1, and
     * ONLY falls back to tArgs when bArgs is completely empty. With exactly one bArg present
     * (keepDims), biasCorrected must resolve to its default (false) even though the tArgs
     * below look like they request biasCorrected=true. A lowering that incorrectly consulted
     * tArgs whenever they were present (ignoring the "bArgs present but short" case) would
     * silently compute the wrong divisor (N vs N-1) here.
     */
    @Test
    @DisplayName("OpenVINO reduce_variance respects bArgs-present-but-short precedence over stale tArgs")
    void testReduceVarianceBArgsPrecedenceOverStaleTArgs() {
        checkReduceVarianceBArgsPrecedenceOverStaleTArgs(false);
    }

    @Test
    @DisplayName("OpenVINO-pinned reduce_variance respects bArgs-present-but-short precedence over stale tArgs")
    void testReduceVarianceBArgsPrecedenceOverStaleTArgsPinnedToOpenVino() {
        checkReduceVarianceBArgsPrecedenceOverStaleTArgs(true);
    }

    private void checkReduceVarianceBArgsPrecedenceOverStaleTArgs(boolean pinOpenVino) {
        final String testName = "testReduceVarianceBArgsPrecedenceOverStaleTArgs"
                + (pinOpenVino ? "PinnedToOpenVino" : "");
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        DynamicCustomOp op = new DynamicCustomOp("reduce_variance", sd, new SDVariable[]{x}) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
                return Collections.singletonList(dataTypes.get(0));
            }
        };
        op.addIArgument(-1);
        op.addBArgument(false); // only keepDims; biasCorrected must stay at its default (false)
        op.addTArgument(0.0, 1.0); // stale/misleading: would imply biasCorrected=true if read
        SDVariable y = op.outputVariable();
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = pinOpenVino ? runDspPinnedToOpenVino(sd, inputs, y.name())
                : runDsp(sd, inputs, y.name());
        assertOutputsBitExact(testName, expected, actual);
        if (pinOpenVino) {
            assertPinRefused(testName, sd.dsp());
        } else {
            assertNativeRangeDeclined(testName, sd.dsp());
        }
    }

    /** reduce_stdev with no bArgs at all: keepDims/biasCorrected must come from tArgs[0]/tArgs[1]. */
    @Test
    @DisplayName("OpenVINO reduce_stdev falls back to tArgs when no bArgs are present")
    void testReduceStdevBiasCorrectedViaTArgsFallback() {
        checkReduceStdevBiasCorrectedViaTArgsFallback(false);
    }

    @Test
    @DisplayName("OpenVINO-pinned reduce_stdev falls back to tArgs when no bArgs are present")
    void testReduceStdevBiasCorrectedViaTArgsFallbackPinnedToOpenVino() {
        checkReduceStdevBiasCorrectedViaTArgsFallback(true);
    }

    private void checkReduceStdevBiasCorrectedViaTArgsFallback(boolean pinOpenVino) {
        final String testName = "testReduceStdevBiasCorrectedViaTArgsFallback" + (pinOpenVino ? "PinnedToOpenVino" : "");
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        DynamicCustomOp op = new DynamicCustomOp("reduce_stdev", sd, new SDVariable[]{x}) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
                return Collections.singletonList(dataTypes.get(0));
            }
        };
        op.addIArgument(-1);
        op.addTArgument(0.0, 1.0); // keepDims=false, biasCorrected=true
        SDVariable y = op.outputVariable();
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = pinOpenVino ? runDspPinnedToOpenVino(sd, inputs, y.name())
                : runDsp(sd, inputs, y.name());
        assertOutputsBitExact(testName, expected, actual);
        if (pinOpenVino) {
            assertPinRefused(testName, sd.dsp());
        } else {
            assertNativeRangeDeclined(testName, sd.dsp());
        }
    }

    // ── Test 17: BatchNorm — gamma/beta/axis matrix ─────────────────────────

    @Test
    void testBatchNormDistinctGammaBetaMeanVariance() {
        int batch = 2, dim = 8;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, dim);
        SDVariable mean = sd.var("mean", Nd4j.randn(DataType.FLOAT, dim).muli(0.1));
        SDVariable variance = sd.var("variance", Nd4j.rand(DataType.FLOAT, dim).addi(0.5));
        SDVariable gamma = sd.var("gamma", Nd4j.randn(DataType.FLOAT, dim).muli(0.1).addi(1.0));
        SDVariable beta = sd.var("beta", Nd4j.randn(DataType.FLOAT, dim).muli(0.1));
        SDVariable y = new BatchNorm(sd, x, mean, variance, gamma, beta, 1e-5, new int[]{1}).outputVariable();
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, dim));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        try {
            assertOutputsMatch("testBatchNormDistinctGammaBetaMeanVariance", expected, actual);
        } catch (AssertionError e) {
            // The operands' and results' raw bits: a per-element difference replays offline against each candidate
            // rounding order (native's (x - m) * ((1 / sqrt(v + eps)) * gamma) + beta, one rounding per op, against a
            // contracted or reassociated vendor body), which decides the remedy.
            StringBuilder bits = new StringBuilder(String.valueOf(e.getMessage())).append("\nraw bits:");
            Map<String, INDArray> arrays = new LinkedHashMap<>();
            arrays.put("x", inputs.get("x"));
            for (String name : new String[]{"mean", "variance", "gamma", "beta"}) arrays.put(name, sd.getVariable(name).getArr());
            arrays.put("native", expected.get(y.name()));
            arrays.put("compiled", actual.get(y.name()));
            for (Map.Entry<String, INDArray> entry : arrays.entrySet()) {
                bits.append('\n').append(entry.getKey()).append(':');
                for (float value : entry.getValue().dup().data().asFloat())
                    bits.append(' ').append(Integer.toHexString(Float.floatToRawIntBits(value)));
            }
            throw new AssertionError(bits.toString(), e);
        }

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "batchnorm (distinct gamma/beta/mean/variance) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testBatchNormDefaultLastAxis() {
        int batch = 2, seq = 3, dim = 8;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, seq, dim);
        SDVariable mean = sd.var("mean", Nd4j.randn(DataType.FLOAT, dim).muli(0.1));
        SDVariable variance = sd.var("variance", Nd4j.rand(DataType.FLOAT, dim).addi(0.5));
        SDVariable gamma = sd.var("gamma", Nd4j.randn(DataType.FLOAT, dim).muli(0.1).addi(1.0));
        SDVariable beta = sd.var("beta", Nd4j.randn(DataType.FLOAT, dim).muli(0.1));
        SDVariable y = new BatchNorm(sd, x, mean, variance, gamma, beta, 1e-5, new int[]{2}).outputVariable();
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, seq, dim));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testBatchNormDefaultLastAxis", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "batchnorm (default last axis) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testBatchNormAxis1Nchw() {
        int batch = 2, channels = 4, h = 3, w = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, channels, h, w);
        SDVariable mean = sd.var("mean", Nd4j.randn(DataType.FLOAT, channels).muli(0.1));
        SDVariable variance = sd.var("variance", Nd4j.rand(DataType.FLOAT, channels).addi(0.5));
        SDVariable gamma = sd.var("gamma", Nd4j.randn(DataType.FLOAT, channels).muli(0.1).addi(1.0));
        SDVariable beta = sd.var("beta", Nd4j.randn(DataType.FLOAT, channels).muli(0.1));
        SDVariable y = new BatchNorm(sd, x, mean, variance, gamma, beta, 1e-5, new int[]{1}).outputVariable();
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, channels, h, w));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testBatchNormAxis1Nchw", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "batchnorm (axis=1, NCHW) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /** gamma=null -> applyScale=false: only the mean/variance normalization + beta offset apply. */
    @Test
    void testBatchNormApplyScaleFalse() {
        int batch = 2, dim = 8;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, dim);
        SDVariable mean = sd.var("mean", Nd4j.randn(DataType.FLOAT, dim).muli(0.1));
        SDVariable variance = sd.var("variance", Nd4j.rand(DataType.FLOAT, dim).addi(0.5));
        SDVariable beta = sd.var("beta", Nd4j.randn(DataType.FLOAT, dim).muli(0.1));
        SDVariable y = new BatchNorm(sd, x, mean, variance, null, beta, 1e-5, new int[]{1}).outputVariable();
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, dim));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testBatchNormApplyScaleFalse", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "batchnorm (applyScale=false) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /** beta=null -> applyOffset=false: only the mean/variance normalization + gamma scale apply. */
    @Test
    void testBatchNormApplyOffsetFalse() {
        int batch = 2, dim = 8;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, dim);
        SDVariable mean = sd.var("mean", Nd4j.randn(DataType.FLOAT, dim).muli(0.1));
        SDVariable variance = sd.var("variance", Nd4j.rand(DataType.FLOAT, dim).addi(0.5));
        SDVariable gamma = sd.var("gamma", Nd4j.randn(DataType.FLOAT, dim).muli(0.1).addi(1.0));
        SDVariable y = new BatchNorm(sd, x, mean, variance, gamma, null, 1e-5, new int[]{1}).outputVariable();
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, dim));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testBatchNormApplyOffsetFalse", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "batchnorm (applyOffset=false) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 18: Pre-compile decline / admission assertions ─────────────────
    //
    // Each of these exercises a combination ovOpContractNativeReason() must evaluate
    // BEFORE island construction. assertOutputsMatch still must pass (whichever path
    // computes the slot — OpenVINO or the native fallback — must compute the correct
    // result); the backend-name assertion then proves the decline/admission actually
    // fired as expected instead of OpenVINO silently accepting-and-mis-computing (or
    // silently declining a case it could safely admit).
    //
    // testReduceMeanDynamicAxesInputAdmitted below exercises a true runtime placeholder
    // axes input as a declared shape-value input (reduce's existing
    // OP_TRAIT_VALUE_DEPENDENT_SHAPE + ReduceContract.cpp's
    // reduceAxesAdmissionReason() consulting isExternalShapeControlInput(slot, 1)), so
    // it is ADMITTED — computeSegmentShapeKey mixes the live axes value into the
    // segment key, so a distinct axis value gets its own compiled artifact instead of
    // replaying a stale one. The admission lowers through the exact same
    // reduceProgramOf / reduceProgramOfTriple path as the constant-axes case above —
    // same REDUCE template/accumulation, same dtype coverage — so there is no
    // narrower or slower special case for the dynamic-axes wiring.

    /** A constant axes input is fixed for every execution: the shared reduce contract reads it. */
    @Test
    @DisplayName("A reduce_mean whose axes input is a graph constant is hosted by OpenVINO (ADR-0184)")
    void testReduceMeanConstantAxesInput() {
        checkReduceMeanConstantAxesInput(false);
    }

    @Test
    @DisplayName("OpenVINO, pinned, hosts a reduce whose axes input is a graph constant")
    void testReduceMeanConstantAxesInputPinnedToOpenVino() {
        checkReduceMeanConstantAxesInput(true);
    }

    private void checkReduceMeanConstantAxesInput(boolean pinOpenVino) {
        final String testName = "testReduceMeanConstantAxesInput" + (pinOpenVino ? "PinnedToOpenVino" : "");
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        SDVariable axes = sd.constant("axes", Nd4j.createFromArray(1));
        SDVariable y = sd.mean(x, axes, false);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = pinOpenVino ? runDspPinnedToOpenVino(sd, inputs, y.name())
                : runDsp(sd, inputs, y.name());
        assertOutputsMatch(testName, expected, actual);

        if (pinOpenVino) {
            assertTrue(pinRefusal == null,
                    testName + ": the lane refused the pin of a reduce_mean with constant axes: " + pinRefusal);
        }
        assertHostedByOpenVino(testName, sd.dsp());
    }

    @Test
    @DisplayName("A reduce_mean with a dynamic tensor-axes input is hosted by OpenVINO and re-keys per distinct axis value (ADR-0184)")
    void testReduceMeanDynamicAxesInputAdmitted() {
        checkReduceMeanDynamicAxesInput(false);
    }

    @Test
    @DisplayName("OpenVINO, pinned, admits reduce ops with a dynamic tensor-axes input and re-keys per distinct axis value")
    void testReduceMeanDynamicAxesInputAdmittedPinnedToOpenVino() {
        checkReduceMeanDynamicAxesInput(true);
    }

    /**
     * The axes-admission contract (reduceAxesAdmissionReason) needs OpenVINO to host the range: the
     * lane lowers reduce_mean's floating SUM in native's association (nativeOrderFloatSum) for the
     * axes value the segment key mixes in, so both runs assert that OpenVINO owns the segment with
     * every operation compiled (the dynamic axes input is admitted), and both assert the value
     * against native for axis 1, 2 and 1 again, on one handle (the pin, a segment override,
     * persists across the re-keyed executions).
     */
    private void checkReduceMeanDynamicAxesInput(boolean pinOpenVino) {
        final String testName = "testReduceMeanDynamicAxesInputAdmitted" + (pinOpenVino ? "PinnedToOpenVino" : "");
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        SDVariable axes = sd.placeHolder("axes", DataType.INT64, 1);
        SDVariable y = sd.mean(x, axes, false);
        sd.setOutputs(y.name());

        // axis=1 and axis=2 on the SAME SameDiff/DSP handle: the axes placeholder's SHAPE
        // (INT64[1]) never changes, only its VALUE does. A shape-only plan key would wrongly
        // treat these as one plan; the fix mixes the live axes value into the segment key.
        Map<String, INDArray> inputsAxis1 = new LinkedHashMap<>();
        inputsAxis1.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));
        inputsAxis1.put("axes", Nd4j.createFromArray(1L));

        Map<String, INDArray> inputsAxis2 = new LinkedHashMap<>();
        inputsAxis2.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));
        inputsAxis2.put("axes", Nd4j.createFromArray(2L));

        Map<String, INDArray> expectedAxis1 = runEager(sd, inputsAxis1, y.name());
        Map<String, INDArray> actualAxis1 = pinOpenVino ? runDspPinnedToOpenVino(sd, inputsAxis1, y.name())
                : runDsp(sd, inputsAxis1, y.name());
        assertOutputsMatch(testName + "-axis1", expectedAxis1, actualAxis1);

        DspHandle handle = sd.dsp();
        assertTrue(handle.numSegments() > 0, "expected at least one compiled segment");
        if (pinOpenVino) {
            assertTrue(pinRefusal == null,
                    testName + ": the lane refused the pin of a reduce_mean with a dynamic axes input: " + pinRefusal);
        }
        assertTrue(handle.segmentCompiledBackend(0).contains(OPENVINO),
                "dynamic tensor-axes reduce input must be admitted by OpenVINO — "
                        + "ReduceContract.cpp's reduceAxesAdmissionReason() consults "
                        + "isExternalShapeControlInput(slot, 1), the same contract as concat's axis: "
                        + handle.segmentCompiledBackend(0));
        assertCompiledInIsland(testName + "-axis1", handle);

        // Re-key, not stale replay: a DIFFERENT axis value on the SAME compiled handle must
        // still compute correctly and must still be admitted by OpenVINO (same lowering path,
        // no narrower/slower fallback for the dynamic-axes wiring).
        Map<String, INDArray> expectedAxis2 = runEager(sd, inputsAxis2, y.name());
        Map<String, INDArray> actualAxis2 = runDsp(sd, inputsAxis2, y.name());
        assertOutputsMatch(testName + "-axis2", expectedAxis2, actualAxis2);
        assertTrue(sd.dsp().segmentCompiledBackend(0).contains(OPENVINO),
                "axis=2 re-execution on the same handle must still be admitted by OpenVINO: "
                        + sd.dsp().segmentCompiledBackend(0));
        assertCompiledInIsland(testName + "-axis2", sd.dsp());

        // Flip back to axis=1 a third time: must still match axis=1's eager result, proving the
        // plan re-keyed back rather than permanently drifting to axis=2's cached shape/output.
        Map<String, INDArray> inputsAxis1Again = new LinkedHashMap<>();
        inputsAxis1Again.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));
        inputsAxis1Again.put("axes", Nd4j.createFromArray(1L));

        Map<String, INDArray> expectedAxis1Again = runEager(sd, inputsAxis1Again, y.name());
        Map<String, INDArray> actualAxis1Again = runDsp(sd, inputsAxis1Again, y.name());
        assertOutputsMatch(testName + "-axis1-again", expectedAxis1Again, actualAxis1Again);
    }

    @Test
    @DisplayName("avgpool2d with dilation != 1 is declined to a native range (AvgPool v1 has no dilation param; ADR-0184)")
    void testAvgPool2dDilationDeclinedNatively() {
        final String testName = "testAvgPool2dDilationDeclinedNatively";
        int batch = 1, iC = 2, iH = 10, iW = 10, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        Pooling2DConfig cfg = Pooling2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(2).dW(2)
                .type(Pooling2DType.AVG)
                .divisor(Divisor.EXCLUDE_PADDING)
                .paddingMode(PaddingMode.VALID)
                .isNHWC(false)
                .build();
        SDVariable y = sd.cnn.avgPooling2d("y", x, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        // OV AvgPool v1 has no dilation parameter, so there is no exact composition for
        // dH/dW != 1, and the lane reaches pooling only through its API mappings: OpenVINO
        // declines the call (even when pinned), and the range runs natively (ADR-0184).
        assertOutputsBitExact(testName, expected, actual);
        assertNativeRangeDeclined(testName, sd.dsp());
    }

    @Test
    @DisplayName("avgpool2d with extraParam0 outside {0,1} is declined to a native range (undivided window sum; ADR-0184)")
    void testAvgPool2dInvalidExtraParamDeclinedNatively() {
        final String testName = "testAvgPool2dInvalidExtraParamDeclinedNatively";
        int batch = 1, iC = 2, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        DynamicCustomOp op = new DynamicCustomOp("avgpool2d", sd, new SDVariable[]{x}) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
                // Same rule as AvgPooling2D.calculateOutputDataTypes: output dtype ==
                // input dtype. This raw construction bypasses that dedicated wrapper
                // specifically to inject an extraParam0 value it cannot express (see
                // below), so it must restate the same dtype rule itself.
                return Collections.singletonList(dataTypes.get(0));
            }
        };
        // kH,kW,sH,sW,pH,pW,dH,dW,isSameMode,extraParam0,isNCHW — extraParam0=5 is invalid
        // (the Divisor enum only ever emits 0 or 1 through the standard Java wrapper). Native's
        // avg branch (convolutions_pooling2d.cpp) has no else for this value, so it leaves the
        // window SUM undivided rather than averaging or rejecting it.
        op.addIArgument(kH, kW, 1, 1, 0, 0, 1, 1, 0, 5, 0);
        SDVariable y = op.outputVariable();
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        // No ov::op::v1::AvgPool exclude_pad/include_pad setting reproduces "sum, no division",
        // and the lane reaches pooling only through its API mappings: OpenVINO declines the call
        // (even when pinned), and the range runs natively (ADR-0184), matching native's raw
        // undivided sum exactly.
        assertOutputsBitExact(testName, expected, actual);
        assertNativeRangeDeclined(testName, sd.dsp());
    }

    @Test
    @DisplayName("OpenVINO lowers depthwise_conv2d with CAUSAL padding to an asymmetric-pad GroupConvolution")
    void testDepthwiseConv2dCausalPaddingAccepted() {
        // Native implements CAUSAL (paddingMode=2) for depthwise_conv2d (fwd CPU/CUDA helpers +
        // OpenVinoGraphBackend), mirroring conv2d's existing CAUSAL support. OpenVinoGraphBackend's
        // ovOpContractNativeReason() admits paddingMode==2 for this op, and the lowering
        // builds pads_begin=((kH-1)*dH,(kW-1)*dW)/pads_end=(0,0) on ov::op::v1::GroupConvolution --
        // same asymmetric-pad construction as conv2d's own CAUSAL lowering. dH=dW=2 here so the
        // dilation-aware (kH-1)*dH pad formula is actually exercised through a real OV compile, not
        // just the dH=dW=1 case where it degenerates to kH-1.
        int batch = 1, iC = 2, multiplier = 2, iH = 10, iW = 10, kH = 3, kW = 3, dH = 2, dW = 2;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kH, kW, iC, multiplier).muli(0.1));
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(dH).dW(dW)
                .paddingMode(PaddingMode.CAUSAL)
                .dataFormat(Conv2DConfig.NCHW)
                .build();
        SDVariable y = sd.cnn.depthWiseConv2d("y", x, w, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputWithinContraction("testDepthwiseConv2dCausalPaddingAccepted", sd, "y", inputs, expected, actual);

        DspHandle handle = sd.dsp();
        assertTrue(handle.numSegments() > 0,
                "depthwise_conv2d with CAUSAL padding produced no compiled segment at all");
        assertTrue(handle.segmentCompiledBackend(0).contains("OpenVINO"),
                "depthwise_conv2d with CAUSAL padding did not compile via OpenVINO -- "
                        + "the GroupConvolution asymmetric-pad lowering is not being exercised on this path: "
                        + handle.segmentCompiledBackend(0));
    }

    // ── Test 19: Kernel size derived from the weight tensor (iArgs kH/kW/kD<=0) ──
    //
    // conv2d/conv3d/depthwise_conv2d/deconv2d/deconv3d all fall back to deriving the
    // kernel size from the weight tensor's static shape when the kH/kW(/kD) iArgs are
    // <=0 (see e.g. conv2d.cpp:61-62, conv3d.cpp:47-49, depthwiseConv2d.cpp:47-48).
    // OpenVinoGraphBackend must build a node for this fallback too: building a node
    // only when kH>0 && kW>0 with no else-branch would silently produce a null
    // island node (dropped output) instead of mirroring native. These three cases
    // exercise ovResolveConvKernel2D/ovResolveConvKernel3D directly on the OpenVINO
    // path by reusing the exact weight-tensor layout ([kH,kW,...] / [kD,kH,kW,...],
    // which the native raw-index fallback reads from position 0/1(/2)) from the
    // explicit-kernel tests above, but with kH/kW/kD set to 0 in the config.

    @Test
    @DisplayName("OpenVINO conv2d derives kernel size from the weight tensor when kH/kW<=0")
    void testConv2dKernelSizeDerivedFromWeights() {
        int batch = 1, iC = 3, oC = 4, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kH, kW, iC, oC).muli(0.1));
        SDVariable b = sd.var("b", Nd4j.randn(DataType.FLOAT, oC).muli(0.1));
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(0).kW(0).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NCHW)
                .weightsFormat(WeightsFormat.YXIO)
                .build();
        SDVariable y = sd.cnn.conv2d("y", x, w, b, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputWithinContraction("testConv2dKernelSizeDerivedFromWeights", sd, "y", inputs, expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "conv2d with kH=kW=0 (derive-from-weights) did not compile via OpenVINO -- "
                        + "the kernel-size-derived-from-weights lowering is not being exercised on this path: "
                        + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    @DisplayName("OpenVINO conv3d derives kernel size from the weight tensor when kD/kH/kW<=0")
    void testConv3dKernelSizeDerivedFromWeights() {
        int batch = 1, iC = 2, oC = 3, iD = 6, iH = 6, iW = 6, kD = 3, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iD, iH, iW, iC);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kD, kH, kW, iC, oC).muli(0.1));
        SDVariable b = sd.var("b", Nd4j.randn(DataType.FLOAT, oC).muli(0.1));
        Conv3DConfig cfg = Conv3DConfig.builder()
                .kD(0).kH(0).kW(0).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                .biasUsed(true)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv3DConfig.NDHWC)
                .build();
        SDVariable y = sd.cnn.conv3d("y", x, w, b, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iD, iH, iW, iC));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputWithinContraction("testConv3dKernelSizeDerivedFromWeights", sd, "y", inputs, expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "conv3d with kD=kH=kW=0 (derive-from-weights) did not compile via OpenVINO -- "
                        + "the kernel-size-derived-from-weights lowering is not being exercised on this path: "
                        + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    @DisplayName("OpenVINO depthwise_conv2d derives kernel size from the weight tensor when kH/kW<=0")
    void testDepthwiseConv2dKernelSizeDerivedFromWeights() {
        int batch = 1, iC = 2, multiplier = 3, iH = 6, iW = 6, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kH, kW, iC, multiplier).muli(0.1));
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(0).kW(0).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NCHW)
                .build();
        SDVariable y = sd.cnn.depthWiseConv2d("y", x, w, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputWithinContraction("testDepthwiseConv2dKernelSizeDerivedFromWeights", sd, "y", inputs, expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "depthwise_conv2d with kH=kW=0 (derive-from-weights) did not compile via OpenVINO -- "
                        + "the kernel-size-derived-from-weights lowering is not being exercised on this path: "
                        + sd.dsp().segmentCompiledBackend(0));
    }

    // NOTE: deconv2d/deconv3d share the same kernel-size-derived-from-weights
    // lowering (ovResolveConvKernel2D/3D) as conv2d/conv3d/depthwise_conv2d above,
    // but are deliberately NOT given an analogous kH=kW=0 (kD=kH=kW=0) test here.
    // Their existing accuracy tests build the weight tensor in a [iC,oC,kH,kW]-shaped
    // (not [kH,kW,...]-shaped) layout whose relationship to the native op's actual
    // wFormat=0 raw-index fallback (weights->sizeAt(0/1), documented in deconv2d.cpp
    // as expecting [kH,kW,oC,iC]) is not confirmed here. Zeroing kH/kW on that tensor
    // without confirming sizeAt(0)/sizeAt(1) actually resolve to the real kH/kW would
    // risk a test that either crashes for an unrelated shape reason or silently
    // validates the wrong thing, so no derive-from-weights regression test exists for
    // these two ops at this weight layout.
}
