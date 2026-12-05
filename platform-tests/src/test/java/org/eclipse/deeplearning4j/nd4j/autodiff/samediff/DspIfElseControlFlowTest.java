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

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.ControlFlow;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Covers DSP ({@link org.nd4j.autodiff.samediff.execution.DynamicShapePlanCompiler}) support for
 * a plain If/else control-flow frame: a {@code Switch}/{@code Merge} pair with no
 * {@code NextIteration} at all (the exact shape {@link ControlFlow#ifCond} builds), as opposed to
 * a while loop's Merge (fed by a NextIteration).
 *
 * <p>{@code compile()} used to decline (return null, falling back to the standard interpreted
 * path) for any Merge not fed by a NextIteration. That gate predates — or never accounted for —
 * the native slot-by-slot executor's generic dead-flag propagation
 * ({@code NativeDynamicShapePlan_segments.cpp}'s {@code CF_SWITCH}/{@code CF_MERGE} handling and
 * "dead propagation for regular ops in CF graphs"), which reads the Switch's predicate at
 * execution time, marks the untaken branch's slots dead, and skips (never executes) any op
 * reading a dead input — for the if-branch case exactly as it already did for a while loop's body
 * on its last pass. Segmentation also already treats every control-flow slot as non-capturable
 * ({@code NativeSlot::isFunctionalReplayable()}), so a Switch/Merge is always its own
 * slot-by-slot segment boundary regardless of loop-vs-if. See ADR-0153.
 *
 * <p>Every expected value below is computed independently via plain eager {@link INDArray}
 * arithmetic, never by a second invocation of the same if/else-based graph. Each test calls the
 * <em>same compiled plan</em> with inputs that flip the predicate across calls, which is the
 * part that actually exercises the native dead-flag re-evaluation per execution rather than a
 * decision baked in once at compile time.
 */
@Slf4j
@Tag(TagNames.FULL_CI)
@DisplayName("DSP if/else control flow")
public class DspIfElseControlFlowTest {

    private static final int REPLAY_WARMUP_CALLS = 8;

    private SameDiff sd;

    @BeforeEach
    void setUp() {
        Nd4j.getRandom().setSeed(42);
    }

    /**
     * A single captured variable routed through one Switch/Merge pair. Calls the same compiled
     * plan with a positive-sum input (predicate true, true branch: {@code x * 2}), then a
     * negative-sum input on the same plan (predicate false, false branch: {@code x * 10}), then
     * back to positive — proving the dead-flag state is correctly reset and re-evaluated every
     * execution, not just decided once.
     */
    @Test
    @DisplayName("Plain if/else compiles and replays both branches correctly on the same plan")
    public void testIfElseBothBranchesReplayCorrectly() {
        sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 2, 3);
        SDVariable cond = x.sum().gt(0.0);

        SDVariable result = ControlFlow.ifCond(sd, "result", "dspIfElse",
                s2 -> cond,
                s2 -> x.mul("trueBranch", 2.0),
                s2 -> x.mul("falseBranch", 10.0));

        INDArray positiveInput = Nd4j.ones(DataType.DOUBLE, 2, 3);
        INDArray negativeInput = Nd4j.ones(DataType.DOUBLE, 2, 3).negi();

        Map<String, INDArray> out = null;
        for (int i = 0; i < REPLAY_WARMUP_CALLS; i++) {
            out = sd.output(Collections.singletonMap("x", positiveInput), result.name());
            assertEquals(positiveInput.mul(2.0), out.get(result.name()).dup(),
                    "true-branch iteration " + i);
        }

        // Same compiled plan, opposite predicate: must take the false branch this time.
        out = sd.output(Collections.singletonMap("x", negativeInput), result.name());
        assertEquals(negativeInput.mul(10.0), out.get(result.name()).dup(),
                "false-branch replay on the same plan");

        // Back to true: the dead-flag state must re-evaluate per call, not stick to the last
        // decision.
        out = sd.output(Collections.singletonMap("x", positiveInput), result.name());
        assertEquals(positiveInput.mul(2.0), out.get(result.name()).dup(),
                "true-branch replay after a false-branch call");

        DspPlanAssertions.assertPhaseReached(sd, PlanPhase.SLOT_BY_SLOT,
                "if/else Switch/Merge compiled (single captured variable)");
    }

    /**
     * Two captured variables ({@code x}, {@code y}) routed through independent Switch ops that
     * all share the one predicate, converging into a single Merge for {@code result} — the
     * common multi-capture shape {@link ControlFlow#ifCond} produces (one Switch per captured
     * variable actually referenced in either branch).
     */
    @Test
    @DisplayName("if/else with multiple captured variables sharing one predicate")
    public void testIfElseMultipleCapturedVariablesReplayCorrectly() {
        sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 2, 2);
        SDVariable y = sd.placeHolder("y", DataType.DOUBLE, 2, 2);
        SDVariable cond = x.sum().gt(0.0);

        SDVariable result = ControlFlow.ifCond(sd, "result", "dspIfElseMulti",
                s2 -> cond,
                s2 -> x.add(y),
                s2 -> x.mul(y));

        INDArray xPos = Nd4j.ones(DataType.DOUBLE, 2, 2);
        INDArray xNeg = Nd4j.ones(DataType.DOUBLE, 2, 2).negi();
        INDArray yArr = Nd4j.create(new double[]{2.0, 3.0, 4.0, 5.0}, new long[]{2, 2});

        Map<String, INDArray> inputsPos = new HashMap<>();
        inputsPos.put("x", xPos);
        inputsPos.put("y", yArr);
        Map<String, INDArray> inputsNeg = new HashMap<>();
        inputsNeg.put("x", xNeg);
        inputsNeg.put("y", yArr);

        Map<String, INDArray> out = null;
        for (int i = 0; i < REPLAY_WARMUP_CALLS; i++) {
            out = sd.output(inputsPos, result.name());
            assertEquals(xPos.add(yArr), out.get(result.name()).dup(),
                    "true-branch (add) iteration " + i);
        }

        out = sd.output(inputsNeg, result.name());
        assertEquals(xNeg.mul(yArr), out.get(result.name()).dup(),
                "false-branch (mul) replay on the same plan");

        DspPlanAssertions.assertPhaseReached(sd, PlanPhase.SLOT_BY_SLOT,
                "if/else with multiple Switch/Merge pairs");
    }
}
