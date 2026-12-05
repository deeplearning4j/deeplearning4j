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
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArray;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayWrite;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * while + TensorArray: a list op mutating the SAME list across loop iterations, with a
 * dense (non-list) neighbour op in the same loop body — the scenario the DSP list-slot
 * design (requiresLiveHostExecution / isListOp gating) exists for: the list write must
 * run live on every iteration while the dense neighbour still gets captured/replayed.
 *
 * <p>Matches the Java per-frame/iteration semantics in
 * InferenceSession#getOutputsHelperTensorArrayOps (one {@code SDValue} list per
 * frame, carried across iterations via the TensorArrayWrite output -> next iteration's
 * flow input chain) — this test does not change that mechanism, it exercises it under DSP.</p>
 */
@Slf4j
@Tag(TagNames.FULL_CI)
@DisplayName("DSP TensorArray inside a while loop")
public class DspTensorArrayWhileLoopTest {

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
     * Loop {@code iterations} times; each iteration writes ONE new element
     * (iteration index * weight) into the SAME list, chaining the flow through the
     * loop's own loop-carried variable (mirrors the counter/accumulator threading in
     * existing whileLoop tests, e.g. TestVulkanOps#testGtScalarDrivesWhileLoop) — then,
     * after the loop, stacks every written element.
     *
     * <p>The TensorArrayWrite op is constructed directly against the loop body's own
     * SameDiff ({@code s}, the lambda's first argument) rather than through
     * {@code TensorArray#write(...)} (which would resolve its owning SameDiff via
     * {@code TensorArray#getSameDiff()}), the same explicit-ownership pattern
     * {@code testGtScalarDrivesWhileLoop} uses for its loop-condition op — the list
     * handle itself ({@code ta.getVar()}) still comes from the OUTER scope, since the
     * list is created once, outside the loop, and mutated every iteration.</p>
     */
    @Test
    @DisplayName("TensorArrayWrite inside a while loop mutates the same list every iteration; dense neighbour still replays")
    void testWriteInWhileLoopThenStack() {
        sd = SameDiff.create();

        TensorArray ta = sd.tensorArray(DataType.FLOAT);
        SDVariable initFlow = ta.getVar();
        SDVariable zero = sd.constant(0);
        final int iterations = 4;

        // Dense neighbour: a fixed weight multiplied by the (per-iteration) loop index.
        // Independent of any list bookkeeping -- its own segment must still reach the
        // CUDA-graph/Triton REPLAYING phase across repeated calls.
        SDVariable weight = sd.var("weight", Nd4j.create(new float[]{10f}));

        SDVariable[] loopOut = sd.whileLoop(
                new SDVariable[]{sd.constant(iterations), zero, initFlow},
                (s, vars) -> new DynamicCustomOp("gt_scalar", s, new SDVariable[]{vars[0], zero}) {
                    @Override
                    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
                        return Collections.singletonList(DataType.BOOL);
                    }
                }.outputVariable(),
                (s, vars) -> {
                    SDVariable counter = vars[0];
                    SDVariable idx = vars[1];
                    SDVariable flow = vars[2];

                    // Dense neighbour op, live every iteration, capturable/replayable
                    // independently of the list write below.
                    SDVariable denseVal = idx.castTo(DataType.FLOAT).mul(weight);

                    // List op: writes ONE element per iteration into the SAME list
                    // (ta.getVar() is the outer-scope list handle; flow/idx are this
                    // loop's own carried variables).
                    SDVariable newFlow = new TensorArrayWrite(s,
                            new SDVariable[]{ta.getVar(), idx, denseVal, flow}).outputVariable();

                    return new SDVariable[]{counter.sub(1), idx.add(1), newFlow};
                });

        SDVariable finalFlow = loopOut[2];
        SDVariable stacked = ta.concat(finalFlow);

        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);

        Map<String, INDArray> result = null;
        for (int i = 0; i < 5; i++) {
            result = sd.output(Collections.emptyMap(), stacked.name());
        }

        // Independent expectation: iteration idx writes element [idx * 10], for
        // idx = 0..iterations-1, in order -- computed here via plain INDArray math,
        // not by re-running any TensorArray/list op. Each element has shape [1];
        // TensorArrayConcat (TF TensorArrayConcatV3, InferenceSession's Concat(0)) joins
        // them along axis 0, giving shape [iterations].
        INDArray expected = Nd4j.create(new float[iterations]);
        for (int idx = 0; idx < iterations; idx++) {
            expected.putScalar(idx, idx * 10f);
        }

        assertEquals(expected, result.get(stacked.name()).dup(),
                "while-loop TensorArrayWrite must accumulate one element per iteration, in order, " +
                        "into the SAME list across iterations");

        // The list write must never be folded into a capturable segment (it must run
        // live every step); the dense neighbour (gt_scalar condition inputs aside, the
        // weight*idx multiply) is free to reach REPLAYING once shapes/pointers are stable.
        DspPlanAssertions.assertNoListSlotCaptured(sd, "while+TensorArray");
        DspPlanAssertions.assertFullyReplaying(sd, "while+TensorArray dense neighbour");
    }
}
