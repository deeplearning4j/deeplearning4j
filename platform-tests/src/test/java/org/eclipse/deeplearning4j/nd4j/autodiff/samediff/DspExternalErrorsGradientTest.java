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
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.util.SameDiffUtils;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.ExternalErrorsFunction;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Covers DSP ({@link org.nd4j.autodiff.samediff.execution.DynamicShapePlanCompiler}) support
 * for {@link ExternalErrorsFunction} (EEF): the gradient function instance ({@code sd.getFunction("grad")})
 * must compile the EEF node to an {@code identity} DAG-local slot fed directly by the EEF's
 * {@code <arg>-grad} placeholder, rather than the compiler bailing on the whole plan whenever an
 * EEF node is present in the DAG.
 *
 * <p>Every expected gradient value below is computed independently, via plain scalar chain-rule
 * arithmetic on the injected external gradient array, never by re-running the SameDiff graph a
 * second time.</p>
 *
 * <p>Repeated calls to {@code calculateGradients} on the same {@code SameDiff} instance drive the
 * underlying plan for {@code sd.getFunction("grad")} through
 * {@link PlanPhase#SLOT_BY_SLOT} &rarr; {@link PlanPhase#SHAPES_FROZEN} &rarr; {@link PlanPhase#REPLAYING}.
 * Each test asserts the plan actually reaches {@link PlanPhase#REPLAYING} (a null/never-compiled
 * plan makes {@code assertPhaseReached} throw), and that frozen/replaying plans still observe a
 * freshly supplied external gradient value on every call rather than replaying a stale cached one.</p>
 */
@Slf4j
@Tag(TagNames.FULL_CI)
@DisplayName("DSP ExternalErrorsFunction gradient support")
public class DspExternalErrorsGradientTest {

    private static final int REPLAY_WARMUP_CALLS = 8;

    private SameDiff sd;

    @BeforeEach
    void setUp() {
        Nd4j.getRandom().setSeed(42);
    }

    @AfterEach
    void tearDown() {
        if (sd != null) {
            sd.close();
            sd = null;
        }
    }

    /**
     * Ground-truth-equivalent graph (matches {@code SameDiffGradientTest#testExternalErrorsSimple}):
     * {@code out = x * 0.5}, external gradient injected directly on {@code out}. Independently
     * expected gradient on {@code x} is {@code externalGrad * 0.5} by the scalar-multiply chain rule.
     */
    @Test
    @DisplayName("Single EEF node: basic gradient injection, repeated calls reach REPLAYING")
    public void testExternalErrorsGradientBasicReachesReplay() {
        sd = SameDiff.create();
        INDArray xArr = Nd4j.linspace(1, 12, 12).reshape(3, 4);
        SDVariable x = sd.var("x", xArr);
        SDVariable out = x.mul("out", 0.5);

        ExternalErrorsFunction fn = SameDiffUtils.externalErrors(sd, null, out);
        String gradKey = fn.getGradPlaceholderName();
        assertEquals("out-grad", gradKey, "EEF grad placeholder name must be <arg>-grad");

        Map<String, INDArray> grads = null;
        for (int i = 0; i < REPLAY_WARMUP_CALLS; i++) {
            INDArray externalGrad = Nd4j.linspace(1, 12, 12).reshape(3, 4).addi(i);
            Map<String, INDArray> m = Collections.singletonMap(gradKey, externalGrad);
            grads = sd.calculateGradients(m, Collections.singletonList(x.name()));

            INDArray expected = externalGrad.mul(0.5);
            assertEquals(expected, grads.get(x.name()),
                    "gradient must equal externalGrad * 0.5 (independent eager math), iteration " + i);
        }

        SameDiff gradFn = sd.getFunction("grad");
        assertNotNull(gradFn, "gradient function must have been created by calculateGradients");
        DspPlanAssertions.assertPhaseReached(gradFn, PlanPhase.REPLAYING,
                "EEF basic gradient after " + REPLAY_WARMUP_CALLS + " identical-shape calls");
    }

    /**
     * Same graph as above, but split into warmup (reach REPLAYING) then a single call with a
     * sharply different external gradient value. Guards against the frozen/replaying plan path
     * replaying a stale cached external-gradient buffer instead of reading the freshly supplied
     * placeholder value.
     */
    @Test
    @DisplayName("Frozen/replaying plan observes a fresh external gradient value every call")
    public void testExternalErrorsGradientFreshValueAfterFreeze() {
        sd = SameDiff.create();
        INDArray xArr = Nd4j.linspace(1, 6, 6).reshape(2, 3);
        SDVariable x = sd.var("x", xArr);
        SDVariable out = x.mul("out", 3.0);

        ExternalErrorsFunction fn = SameDiffUtils.externalErrors(sd, null, out);
        String gradKey = fn.getGradPlaceholderName();

        // Warm up with an identical-shape, constant-valued gradient until the plan freezes/replays.
        INDArray warmupGrad = Nd4j.ones(2, 3);
        for (int i = 0; i < REPLAY_WARMUP_CALLS; i++) {
            sd.calculateGradients(Collections.singletonMap(gradKey, warmupGrad),
                    Collections.singletonList(x.name()));
        }
        SameDiff gradFn = sd.getFunction("grad");
        DspPlanAssertions.assertPhaseReached(gradFn, PlanPhase.REPLAYING,
                "EEF warmup before fresh-value check");

        // Now supply a materially different external gradient and confirm the output tracks it,
        // not the warmup value baked in during capture/freeze.
        INDArray freshGrad = Nd4j.linspace(10, 15, 6).reshape(2, 3);
        Map<String, INDArray> grads = sd.calculateGradients(
                Collections.singletonMap(gradKey, freshGrad), Collections.singletonList(x.name()));

        INDArray expected = freshGrad.mul(3.0);
        INDArray actual = grads.get(x.name());
        assertEquals(expected, actual, "replaying plan must honor the newly supplied external gradient");
        assertFalse(actual.equals(warmupGrad.mul(3.0)),
                "replayed gradient must not equal the stale warmup-derived value");
    }

    /**
     * A slightly deeper forward graph ({@code out = (x * 2) + 1}) so the EEF node sits inside a
     * multi-op DAG rather than being the sole producer op. Independently expected gradient on
     * {@code x} is {@code externalGrad * 2} (the add-by-scalar has local gradient 1, the
     * multiply-by-scalar has local gradient 2).
     */
    @Test
    @DisplayName("EEF node inside a multi-op forward graph compiles and matches eager chain rule")
    public void testExternalErrorsGradientMultiOpGraph() {
        sd = SameDiff.create();
        INDArray xArr = Nd4j.linspace(1, 8, 8).reshape(2, 4);
        SDVariable x = sd.var("x", xArr);
        SDVariable mid = x.mul("mid", 2.0);
        SDVariable out = mid.add("out", 1.0);

        ExternalErrorsFunction fn = SameDiffUtils.externalErrors(sd, null, out);
        String gradKey = fn.getGradPlaceholderName();

        Map<String, INDArray> grads = null;
        for (int i = 0; i < REPLAY_WARMUP_CALLS; i++) {
            INDArray externalGrad = Nd4j.linspace(1, 8, 8).reshape(2, 4).muli(i + 1);
            grads = sd.calculateGradients(Collections.singletonMap(gradKey, externalGrad),
                    Collections.singletonList(x.name()));

            INDArray expected = externalGrad.mul(2.0);
            assertEquals(expected, grads.get(x.name()),
                    "gradient through add+mul chain must equal externalGrad * 2, iteration " + i);
        }

        SameDiff gradFn = sd.getFunction("grad");
        DspPlanAssertions.assertPhaseReached(gradFn, PlanPhase.REPLAYING,
                "EEF multi-op graph after " + REPLAY_WARMUP_CALLS + " calls");
    }

    /**
     * Calling with two distinct external gradient values (not just a warmup ramp) and asserting
     * the two gradient results differ from one another by exactly the expected scalar-multiple
     * relationship. This directly covers the task's "multiple calls with different gradients"
     * requirement independent of the replay-phase check above.
     */
    @Test
    @DisplayName("Two calls with different external gradients produce correspondingly different results")
    public void testExternalErrorsGradientTwoDifferentValues() {
        sd = SameDiff.create();
        INDArray xArr = Nd4j.linspace(1, 9, 9).reshape(3, 3);
        SDVariable x = sd.var("x", xArr);
        SDVariable out = x.mul("out", 4.0);

        ExternalErrorsFunction fn = SameDiffUtils.externalErrors(sd, null, out);
        String gradKey = fn.getGradPlaceholderName();

        INDArray gradA = Nd4j.ones(3, 3);
        Map<String, INDArray> resultA = sd.calculateGradients(Collections.singletonMap(gradKey, gradA),
                Collections.singletonList(x.name()));
        assertEquals(gradA.mul(4.0), resultA.get(x.name()));

        INDArray gradB = Nd4j.ones(3, 3).muli(5.0);
        Map<String, INDArray> resultB = sd.calculateGradients(Collections.singletonMap(gradKey, gradB),
                Collections.singletonList(x.name()));
        assertEquals(gradB.mul(4.0), resultB.get(x.name()));

        assertTrue(!resultA.get(x.name()).equals(resultB.get(x.name())),
                "distinct external gradients must produce distinct results, not a cached first value");
    }
}
