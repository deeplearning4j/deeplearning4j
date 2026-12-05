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

package org.eclipse.deeplearning4j.frameworks.samediff.dsp;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Named;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspDebugger;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Three independent {@code relu(alpha * (x . y) + bias)} branches of one shape and data type, in
 * {@link GraphExecutionMode#AUTO}. Groups are detected over the whole plan, so the three matmuls form
 * one group wherever the planner places them: the Triton planning policy keeps a capturable chain
 * in one segment, and a real split (device placement, capture budget, an uncapturable slot) puts
 * members in other segments than the trigger's.
 *
 * <p>On every backend each output must match the eager result within GEMM rounding
 * ({@link MatmulRoundingBound}) on every execute, with fresh input values each time, through
 * warmup, freeze and replay. With {@code beta != 0} a matmul reads its own output, which DSP
 * zeroes first: the group's dispatch has to zero the members other segments own, and a segment
 * must not zero a member after another segment's batched call wrote it.
 *
 * <p>On CUDA a matmul stays a native slot beside the compiled epilogue (ADR-0136), which is where
 * a group dispatches, so there the test also requires that the three matmuls formed one group and
 * that its batched call covered exactly the members the plan placed outside the dispatching segment.
 */
@DisplayName("Batched-GEMM: matmuls in different segments form one group")
class DspCrossSegmentBatchedGemmTest {

    private static final int BRANCHES = 3;
    private static final int M = 8;
    private static final int K = 16;
    private static final int N = 6;
    private static final double ALPHA = 1.5;
    /** Warmup, freeze, capture, and several replays after output pointers have settled. */
    private static final int EXECUTIONS = 12;

    private boolean previousDsp;
    private int previousDiagMask;

    @BeforeEach
    void setUp() {
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        DspDiagnostics.initialize();
        previousDiagMask = Nd4j.getNativeOps().dspDiagGetEnabledMask();
    }

    @AfterEach
    void tearDown() {
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        try {
            DspDiagnostics.setCategories(previousDiagMask);
        } catch (Throwable ignored) {
            // best-effort restore; never fail teardown on a diagnostics plumbing issue
        }
    }

    static final class Case {
        final DataType dtype;
        final double beta;

        Case(DataType dtype, double beta) {
            this.dtype = dtype;
            this.beta = beta;
        }

        @Override
        public String toString() {
            return "dtype=" + dtype + ",beta=" + beta;
        }
    }

    static Stream<Arguments> cases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF}) {
            for (double beta : new double[]{0.0, 1.0}) {
                Case c = new Case(dtype, beta);
                out.add(Arguments.of(Named.of(c.toString(), c)));
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    @DisplayName("3 matmul+epilogue branches -> 1 batched group across segments, within GEMM rounding of eager")
    void matmulChainsInSeparateSegmentsFormOneGroup(Case c) {
        long[] xShape = {M, K};
        long[] yShape = {K, N};
        long[] outShape = {M, N};
        String[] outNames = new String[BRANCHES];
        for (int b = 0; b < BRANCHES; b++) {
            outNames[b] = "out" + b;
        }

        InferenceSession.setDynamicShapePlanEnabled(true);
        DspDiagnostics.enableCategories(DspDiagnostics.EXECUTE);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
        DspDiagnostics.clear();

        try (SameDiff sd = SameDiff.create()) {
            for (int b = 0; b < BRANCHES; b++) {
                SDVariable x = sd.placeHolder("x" + b, c.dtype, xShape);
                SDVariable y = sd.placeHolder("y" + b, c.dtype, yShape);
                SDVariable bias = sd.placeHolder("bias" + b, c.dtype, outShape);
                SDVariable product = new Mmul(sd, x, y, ALPHA, c.beta, false, false)
                        .outputVariable().rename("product" + b);
                sd.nn().relu(outNames[b], product.add("sum" + b, bias), 0.0);
            }
            sd.setOutputs(outNames);
            sd.setDspAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            Nd4j.getRandom().setSeed(77123409L);
            for (int iteration = 0; iteration < EXECUTIONS; iteration++) {
                Map<String, INDArray> inputs = new LinkedHashMap<>();
                INDArray[] xVal = new INDArray[BRANCHES];
                INDArray[] yVal = new INDArray[BRANCHES];
                INDArray[] biasVal = new INDArray[BRANCHES];
                for (int b = 0; b < BRANCHES; b++) {
                    xVal[b] = randOf(c.dtype, xShape);
                    yVal[b] = randOf(c.dtype, yShape);
                    biasVal[b] = randOf(c.dtype, outShape);
                    inputs.put("x" + b, xVal[b]);
                    inputs.put("y" + b, yVal[b]);
                    inputs.put("bias" + b, biasVal[b]);
                }

                Map<String, INDArray> actual = sd.output(inputs, outNames);

                for (int b = 0; b < BRANCHES; b++) {
                    INDArray sum = eagerProduct(xVal[b], yVal[b], c.dtype, outShape).addi(biasVal[b]);
                    INDArray expected = Transforms.relu(sum, true);
                    INDArray actualB = actual.get(outNames[b]);
                    String where = c + " branch " + b + " iteration " + iteration;
                    assertEquals(expected.dataType(), actualB.dataType(), where + ": dtype");
                    assertArrayEquals(outShape, actualB.shape(), where + ": shape");
                    MatmulRoundingBound.assertWithin(expected, actualB,
                            boundsThroughEpilogue(xVal[b], yVal[b], sum), where);
                }
            }

            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING,
                    "DspCrossSegmentBatchedGemmTest.matmulChainsInSeparateSegmentsFormOneGroup[" + c + "]");

            if (Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA) {
                assertOneGroupDispatchedAcrossSegments(sd, DspDiagnostics.getJsonReport(), c);
            }
        }
    }

    /**
     * The product's rounding bound, widened by the one rounding the bias add contributes on each
     * side. relu never moves two values further apart, so the bound holds after it.
     */
    private static double[] boundsThroughEpilogue(INDArray x, INDArray y, INDArray sum) {
        double[] bounds = MatmulRoundingBound.of(x, y, ALPHA);
        double unitRoundoff = MatmulRoundingBound.unitRoundoff(x.dataType());
        double[] sumValues = sum.dup('c').data().asDouble();
        for (int i = 0; i < bounds.length; i++) {
            bounds[i] = (1.0 + 2.0 * unitRoundoff) * bounds[i] + 2.0 * unitRoundoff * Math.abs(sumValues[i]);
        }
        return bounds;
    }

    /**
     * The three matmuls form one group whose batched call covers exactly the members outside the trigger's
     * segment. How many sit outside is the plan's own segmentation, read here rather than assumed: the Triton
     * planning policy keeps a capturable chain in one segment (no capability partitioning,
     * TritonGraphBackend::planningPolicy), so on one device all three normally share the trigger's segment, and
     * a real split (device placement, capture budget, an uncapturable slot) puts members outside it. The
     * multi-device split is held by DspBatchPrezeroCrossDeviceTest and DspCompositePrezeroPerSegmentTest.
     */
    private static void assertOneGroupDispatchedAcrossSegments(SameDiff sd, String report, Case c) {
        assertTrue(report != null && !report.isEmpty(),
                c + ": no DSP diagnostics report was captured for the EXECUTE category");

        Matcher found = Pattern.compile("detectBatchedGemmGroups: found (\\d+) groups from (\\d+) segments")
                .matcher(report);
        int groups = -1;
        int segments = -1;
        while (found.find()) {
            groups = Integer.parseInt(found.group(1));
            segments = Integer.parseInt(found.group(2));
        }
        assertTrue(segments >= 1, c + ": the group detection reported no segments. Full report:\n" + report);
        assertEquals(1, groups,
                c + ": " + BRANCHES + " independent same-shape matmuls in " + segments
                        + " segments must form 1 batched-GEMM group. Full report:\n" + report);

        Matcher groupLine = Pattern.compile("batched GEMM group (\\d+): (\\d+) matmuls, slots").matcher(report);
        int members = -1;
        while (groupLine.find()) {
            members = Integer.parseInt(groupLine.group(2));
        }
        assertEquals(BRANCHES, members,
                c + ": expected the group to hold all " + BRANCHES + " matmuls. Full report:\n" + report);

        Matcher dispatch = Pattern.compile("batched GEMM group (\\d+) dispatched at slot (\\d+): "
                + "(\\d+) members, (\\d+) outside seg").matcher(report);
        int dispatches = 0;
        int membersOutside = 0;
        int triggerSlot = -1;
        while (dispatch.find()) {
            dispatches++;
            triggerSlot = Integer.parseInt(dispatch.group(2));
            membersOutside = Math.max(membersOutside, Integer.parseInt(dispatch.group(4)));
        }
        assertTrue(dispatches > 0,
                c + ": the group formed but its batched call never ran. Full report:\n" + report);

        List<DspDebugger.OpLoweringInfo> matmuls = DspDebugger.attach(sd).findOpLowering("matmul");
        assertEquals(BRANCHES, matmuls.size(), c + ": expected one plan slot per branch's matmul: " + matmuls);
        long[] triggerSegment = segmentContaining(sd, triggerSlot);
        int expectedOutside = 0;
        for (DspDebugger.OpLoweringInfo matmul : matmuls) {
            if (matmul.slotIndex < triggerSegment[0] || matmul.slotIndex > triggerSegment[1]) expectedOutside++;
        }
        assertEquals(expectedOutside, membersOutside,
                c + ": the batched call must cover exactly the members other segments own (trigger slot "
                        + triggerSlot + " in seg[" + triggerSegment[0] + "-" + triggerSegment[1] + "]). Full report:\n"
                        + report);
    }

    /** The [startSlot, endSlot] of the plan segment holding {@code slot}. */
    private static long[] segmentContaining(SameDiff sd, int slot) {
        String json = Nd4j.getNativeOps().getPlanSegmentsSummaryJson(DspPlanAssertions.getPlanHandleForQuery(sd));
        for (JsonElement element : new JsonParser().parse(json).getAsJsonArray()) {
            JsonObject segment = element.getAsJsonObject();
            long start = segment.get("startSlot").getAsLong();
            long end = segment.get("endSlot").getAsLong();
            if (slot >= start && slot <= end) return new long[] {start, end};
        }
        throw new AssertionError("no plan segment holds trigger slot " + slot + ": " + json);
    }

    private static INDArray randOf(DataType dtype, long[] shape) {
        if (dtype == DataType.DOUBLE) {
            return Nd4j.rand(DataType.DOUBLE, shape).subi(0.5);
        }
        INDArray f = Nd4j.rand(DataType.FLOAT, shape).subi(0.5);
        return dtype == DataType.HALF ? f.castTo(DataType.HALF) : f;
    }

    /** {@code ALPHA * (x . y)} into a freshly zeroed output, outside any DSP plan. */
    private static INDArray eagerProduct(INDArray x, INDArray y, DataType dtype, long[] outShape) {
        INDArray z = Nd4j.zeros(dtype, outShape);
        MMulTranspose mt = MMulTranspose.builder()
                .transposeA(false)
                .transposeB(false)
                .transposeResult(false)
                .build();
        return Nd4j.exec(new Mmul(x, y, z, ALPHA, 0.0, mt))[0].dup();
    }
}
