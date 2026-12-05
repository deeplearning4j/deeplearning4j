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
 * a requested output that is a bare external input (placeholder or variable) with no producing
 * op at all — e.g. {@code GradCheckUtil} requesting a gradient variable name that coincides with
 * the forward graph's own placeholder/variable name in the grad function's SameDiff.
 *
 * <p>{@code compile()} used to decline (return null) the moment any requested output had no
 * entry in {@code varToOutputSlot} but was a known external input. It now synthesizes one
 * {@code identity} op per such output ("Step 1d"), reading the external name and producing a
 * fresh internal name, so the request gets a real native slot instead of forcing the whole plan
 * back to the standard interpreted path.
 *
 * <p>Every expected value below is the literal input array fed in for that call, compared via
 * plain {@link INDArray} equality — never a second invocation of the same graph.
 */
@Slf4j
@Tag(TagNames.FULL_CI)
@DisplayName("DSP external-input-as-output passthrough")
public class DspExternalInputAsOutputTest {

    private static final int REPLAY_WARMUP_CALLS = 8;

    private SameDiff sd;

    @BeforeEach
    void setUp() {
        Nd4j.getRandom().setSeed(42);
    }

    /**
     * A placeholder requested as an output alongside a genuinely computed output, so the plan
     * has real work to do (one capturable op) in addition to the passthrough slot.
     */
    @Test
    @DisplayName("Bare placeholder requested as an output alongside a computed output")
    public void testPlaceholderAsOutputAlongsideComputedOutput() {
        sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 2, 3);
        SDVariable y = x.mul("y", 2.0);

        Map<String, INDArray> out = null;
        for (int i = 0; i < REPLAY_WARMUP_CALLS; i++) {
            INDArray input = Nd4j.ones(DataType.DOUBLE, 2, 3).muli(i + 1);
            out = sd.output(Collections.singletonMap("x", input), "y", "x");
            assertEquals(input.mul(2.0), out.get("y").dup(), "computed output y, iteration " + i);
            assertEquals(input, out.get("x").dup(), "passthrough output x, iteration " + i);
        }

        DspPlanAssertions.assertPhaseReached(sd, PlanPhase.SLOT_BY_SLOT,
                "external-input-as-output passthrough alongside a computed output");
    }

    /**
     * A trainable {@code VARIABLE} (not a placeholder) requested directly as an output, with no
     * op reading it at all. Exercises the SOURCE_VARIABLE external-input case of the passthrough,
     * as opposed to SOURCE_PLACEHOLDER above.
     */
    @Test
    @DisplayName("Bare variable requested as an output alongside a computed output")
    public void testVariableAsOutputAlongsideComputedOutput() {
        sd = SameDiff.create();
        INDArray wArr = Nd4j.linspace(1, 6, 6).reshape(2, 3).castTo(DataType.DOUBLE);
        SDVariable w = sd.var("w", wArr);
        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 2, 3);
        SDVariable y = x.add("y", w);

        Map<String, INDArray> out = null;
        for (int i = 0; i < REPLAY_WARMUP_CALLS; i++) {
            INDArray input = Nd4j.ones(DataType.DOUBLE, 2, 3).muli(i + 1);
            out = sd.output(Collections.singletonMap("x", input), "y", "w");
            assertEquals(input.add(wArr), out.get("y").dup(), "computed output y, iteration " + i);
            assertEquals(wArr, out.get("w").dup(), "passthrough output w, iteration " + i);
        }

        DspPlanAssertions.assertPhaseReached(sd, PlanPhase.SLOT_BY_SLOT,
                "external VARIABLE-as-output passthrough alongside a computed output");
    }

    /**
     * Two distinct bare external inputs requested as outputs in the same call, neither one
     * consumed by any op, to verify the synthesized passthrough slots do not collide with each
     * other (distinct synthetic internal names) even though neither original name is ever an op
     * output.
     */
    @Test
    @DisplayName("Two distinct bare external inputs requested as outputs together")
    public void testTwoExternalInputsAsOutputsTogether() {
        sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 2, 2);
        SDVariable z = sd.placeHolder("z", DataType.DOUBLE, 2, 2);
        SDVariable y = x.mul("y", 3.0);

        INDArray xInput = Nd4j.ones(DataType.DOUBLE, 2, 2);
        INDArray zInput = Nd4j.ones(DataType.DOUBLE, 2, 2).muli(5.0);
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", xInput);
        inputs.put("z", zInput);

        Map<String, INDArray> out = null;
        for (int i = 0; i < REPLAY_WARMUP_CALLS; i++) {
            out = sd.output(inputs, "y", "x", "z");
            assertEquals(xInput.mul(3.0), out.get("y").dup(), "computed output y, iteration " + i);
            assertEquals(xInput, out.get("x").dup(), "passthrough output x, iteration " + i);
            assertEquals(zInput, out.get("z").dup(), "passthrough output z, iteration " + i);
        }

        DspPlanAssertions.assertPhaseReached(sd, PlanPhase.SLOT_BY_SLOT,
                "two distinct external-input-as-output passthrough slots");
    }
}
