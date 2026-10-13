/*
 *  ******************************************************************************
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

import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.TestInstance;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * In-place host mutation of a mutable-marked VARIABLE must be visible to the SAME cached DSP
 * plan on every execute — no plan invalidation, no fresh session.
 *
 * <p>This is the contract GradCheckUtil relies on: it marks every checked input mutable and
 * perturbs it with {@code putScalar} between {@code sd.output()} calls on one reused plan.
 * Each test proves three things:</p>
 * <ul>
 *   <li>the cached plan's outputs track every host write and match both a host reference
 *       and a freshly compiled plan built from the mutated values;</li>
 *   <li>a weight-only subgraph ({@code w * 0.5}, a frozen-constant candidate when {@code w}
 *       is treated as an immutable weight) is recomputed after each write — including when
 *       the mark arrives after the plan already sealed;</li>
 *   <li>the plan is reused: the native plan handle never changes and its execute count
 *       keeps growing (a re-created plan would restart its count).</li>
 * </ul>
 */
@Slf4j
@Tag(TagNames.FULL_CI)
@TestInstance(TestInstance.Lifecycle.PER_METHOD)
public class DspMutableVariablePlanReuseTest extends DspExtInputTestSupport {

    private static final int BATCH = 2;
    private static final int IN = 4;
    private static final int OUT = 3;
    private static final int WARMUP_STEPS = 8;
    private static final int MUTATION_STEPS = 6;
    private static final double TOLERANCE = 1e-10;

    private SameDiff sd;
    private DataType previousDefaultType;
    private DataType previousFloatingPointType;

    @BeforeEach
    void setUp() {
        previousDefaultType = Nd4j.dataType();
        previousFloatingPointType = Nd4j.defaultFloatingPointType();
        // GradCheckUtil requires double precision; the reuse tests share the setting.
        Nd4j.setDefaultDataTypes(DataType.DOUBLE, DataType.DOUBLE);
    }

    @AfterEach
    void cleanup() {
        if (sd != null) {
            sd.close();
            sd = null;
        }
        Nd4j.setDefaultDataTypes(previousDefaultType, previousFloatingPointType);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Fixtures
    // ─────────────────────────────────────────────────────────────────────────

    private static INDArray initialWeights() {
        return Nd4j.linspace(DataType.DOUBLE, -0.6, 0.6, IN * OUT).reshape(IN, OUT);
    }

    private static INDArray initialBias() {
        return Nd4j.linspace(DataType.DOUBLE, 0.1, 0.3, OUT).reshape(1, OUT);
    }

    private static INDArray input() {
        return Nd4j.linspace(DataType.DOUBLE, -1.0, 1.0, BATCH * IN).reshape(BATCH, IN);
    }

    /** out = tanh(x · (w * 0.5) + b); loss = sum(out). {@code w * 0.5} depends on w only. */
    private static SameDiff buildGraph(INDArray wArr, INDArray bArr) {
        SameDiff g = SameDiff.create();
        SDVariable x = g.placeHolder("x", DataType.DOUBLE, BATCH, IN);
        SDVariable w = g.var("w", wArr.dup());
        SDVariable b = g.var("b", bArr.dup());
        SDVariable wScaled = w.mul("w_scaled", 0.5);
        SDVariable z = g.mmul("mm", x, wScaled).add("z", b);
        SDVariable out = g.math().tanh("out", z);
        out.sum("loss").markAsLoss();
        return g;
    }

    /** Host reference for {@link #buildGraph}. */
    private static INDArray reference(INDArray x, INDArray w, INDArray b) {
        INDArray z = x.mmul(w.mul(0.5)).addiRowVector(b);
        return Transforms.tanh(z, true);
    }

    /** Output of a freshly compiled plan (new SameDiff, new session) for the given values. */
    private INDArray freshPlanOutput(GraphExecutionMode mode, INDArray x, INDArray w, INDArray b) {
        SameDiff fresh = buildGraph(w, b);
        try {
            configureMode(fresh, mode);
            return fresh.output(singlePh("x", x), "out").get("out").dup();
        } finally {
            fresh.close();
        }
    }

    private static long planAddress(SameDiff graph) {
        Pointer handle = graph.dsp().getNativePlanHandle();
        assertNotNull(handle, "native plan handle is null after a DSP-routed output()");
        return handle.address();
    }

    /** One recorded step: the values the cached plan saw and what it returned. */
    private static final class Step {
        final INDArray w;
        final INDArray b;
        final INDArray out;

        Step(INDArray w, INDArray b, INDArray out) {
            this.w = w;
            this.b = b;
            this.out = out;
        }
    }

    /**
     * Mutate w and b in place MUTATION_STEPS times on the cached plan of {@link #sd}, asserting
     * per step that the output tracks the host write and the plan is the same one.
     */
    private List<Step> mutateOnCachedPlan(INDArray x, String context) {
        Map<String, INDArray> ph = singlePh("x", x);
        INDArray wLive = sd.getVariable("w").getArr();
        INDArray bLive = sd.getVariable("b").getArr();

        INDArray previous = sd.output(ph, "out").get("out").dup();
        DspHandle h = sd.dsp();
        DspPlanCompilation.requireCompiled(h, context);
        long address = planAddress(sd);
        int executeCountBefore = h.executeCount();
        int lastExecuteCount = executeCountBefore;

        List<Step> steps = new ArrayList<>();
        for (int k = 0; k < MUTATION_STEPS; k++) {
            long[] wIdx = {k % IN, k % OUT};
            wLive.putScalar(wIdx, wLive.getDouble(wIdx) + 0.15 * (k + 1));
            bLive.putScalar(new long[]{0, (k + 1) % OUT}, bLive.getDouble(0, (k + 1) % OUT) - 0.05 * (k + 1));

            INDArray actual = sd.output(ph, "out").get("out").dup();
            INDArray expected = reference(x, wLive, bLive);
            assertTrue(expected.equalsWithEps(actual, TOLERANCE),
                    context + " step " + k + ": cached plan output does not reflect the host write"
                            + "\nexpected=" + expected + "\nactual=" + actual);
            assertFalse(previous.equalsWithEps(actual, 1e-12),
                    context + " step " + k + ": output unchanged after an in-place write");

            assertEquals(address, planAddress(sd),
                    context + " step " + k + ": native plan handle changed — the plan was rebuilt "
                            + "instead of reused");
            int executeCount = sd.dsp().executeCount();
            assertTrue(executeCount >= lastExecuteCount,
                    context + " step " + k + ": execute count went backwards (" + lastExecuteCount
                            + " -> " + executeCount + ") — a re-created plan restarts its count");
            lastExecuteCount = executeCount;

            steps.add(new Step(wLive.dup(), bLive.dup(), actual));
            previous = actual;
        }
        assertTrue(lastExecuteCount > executeCountBefore,
                context + ": execute count did not advance across " + MUTATION_STEPS
                        + " reused executions (" + executeCountBefore + " -> " + lastExecuteCount + ")");
        return steps;
    }

    /** Compare every recorded cached-plan output against a freshly compiled plan. */
    private void assertMatchesFreshPlans(GraphExecutionMode mode, INDArray x, List<Step> steps, String context) {
        for (int k = 0; k < steps.size(); k++) {
            Step step = steps.get(k);
            INDArray fresh = freshPlanOutput(mode, x, step.w, step.b);
            assertTrue(fresh.equalsWithEps(step.out, TOLERANCE),
                    context + " step " + k + ": cached plan disagrees with a fresh plan"
                            + "\nfresh=" + fresh + "\ncached=" + step.out);
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Tests
    // ─────────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "markedBeforeFirstExecution mode={0}")
    @EnumSource(value = GraphExecutionMode.class, names = {"AUTO", "CUDA_GRAPHS"})
    @DisplayName("Variable marked before the first execution: host writes visible on the cached plan")
    void testMarkedBeforeFirstExecutionSeesHostWrites(GraphExecutionMode mode) {
        sd = buildGraph(initialWeights(), initialBias());
        configureMode(sd, mode);
        sd.markDynamicShapePlanInputsMutable(Arrays.asList("w", "b"));

        INDArray x = input();
        warmup(sd, singlePh("x", x), "out", WARMUP_STEPS);

        String context = "marked-before-first-execution mode=" + mode;
        List<Step> steps = mutateOnCachedPlan(x, context);
        assertMatchesFreshPlans(mode, x, steps, context);
    }

    @ParameterizedTest(name = "markedAfterSeal mode={0}")
    @EnumSource(value = GraphExecutionMode.class, names = {"AUTO", "CUDA_GRAPHS"})
    @DisplayName("Variable marked after the plan sealed: frozen state is dropped, plan is reused")
    void testMarkedAfterSealUnfreezesAndSeesHostWrites(GraphExecutionMode mode) {
        sd = buildGraph(initialWeights(), initialBias());
        configureMode(sd, mode);

        // Seal the plan while w and b are still immutable weights: w * 0.5 may be frozen
        // as a constant and captured graphs may be built around it.
        INDArray x = input();
        warmup(sd, singlePh("x", x), "out", WARMUP_STEPS);
        DspPlanCompilation.requireCompiled(sd.dsp(), "seal before mark, mode " + mode);
        long sealedAddress = planAddress(sd);

        sd.markDynamicShapePlanInputsMutable(Arrays.asList("w", "b"));

        String context = "marked-after-seal mode=" + mode;
        List<Step> steps = mutateOnCachedPlan(x, context);
        assertEquals(sealedAddress, planAddress(sd),
                context + ": marking after the seal must re-classify the existing plan, not rebuild it");
        assertMatchesFreshPlans(mode, x, steps, context);
    }

    @ParameterizedTest(name = "gradientCheckReusesPlan mode={0}")
    @EnumSource(value = GraphExecutionMode.class, names = {"AUTO", "CUDA_GRAPHS"})
    @DisplayName("GradCheckUtil passes while reusing one cached forward plan")
    void testGradientCheckReusesCachedPlan(GraphExecutionMode mode) {
        sd = buildGraph(initialWeights(), initialBias());
        configureMode(sd, mode);
        sd.createGradFunction();

        INDArray x = input();
        Map<String, INDArray> ph = singlePh("x", x);
        // Warm the exact plan GradCheckUtil's numerical passes use: requested outputs = losses.
        List<String> losses = sd.getLossVariables();
        for (int i = 0; i < WARMUP_STEPS; i++) {
            sd.output(ph, losses);
        }
        DspPlanCompilation.requireCompiled(sd.dsp(), "gradient-check warmup, mode " + mode);
        long address = planAddress(sd);
        int executeCountBefore = sd.dsp().executeCount();

        boolean passed = GradCheckUtil.checkGradients(sd, ph, 1e-6, 1e-5, 1e-8, false, false);
        assertTrue(passed, "gradient check failed with plan reuse, mode " + mode);

        // Every checked element costs two forward passes: w, b and the placeholder x.
        long perturbed = (long) IN * OUT + OUT + (long) BATCH * IN;
        assertEquals(address, planAddress(sd),
                "mode " + mode + ": the forward plan was rebuilt during the gradient check");
        int executeCountAfter = sd.dsp().executeCount();
        assertTrue(executeCountAfter - executeCountBefore >= perturbed,
                "mode " + mode + ": forward plan executed " + (executeCountAfter - executeCountBefore)
                        + " times across " + (2 * perturbed) + " numerical passes — the passes did not "
                        + "reuse the cached plan");
    }
}
