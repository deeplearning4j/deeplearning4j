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
import org.nd4j.autodiff.samediff.execution.DspDebugger;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.SlotState;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Plan-owned frozen-constant folding option ({@code Environment.dspFrozenConstantFolding()}).
 *
 * <p>The graph is {@code in0 -> mul_scalar -> rank -> out}. {@code rank} is a value-independent
 * shape output: with folding on, the plan seals its slot FROZEN_CONSTANT after warmup and a segment
 * made only of such slots dispatches nothing. With folding off no slot is sealed, so every segment
 * keeps dispatching on every call. The option is read when the plan classifies its slots, so each
 * test sets it before the graph's first execution.
 *
 * <p><b>Run:</b>
 * <pre>
 *   cd platform-tests && mvn test \
 *       -Dtest=DspFrozenConstantFoldingOptionTest \
 *       2>&1 | tee /tmp/frozen-constant-folding.log
 * </pre>
 */
@Slf4j
@Tag("dsp")
@Tag(TagNames.FULL_CI)
@DisplayName("DSP frozen constant folding option tests")
public class DspFrozenConstantFoldingOptionTest {

    private static final String INPUT = "in0";
    private static final String OUTPUT = "out";
    private static final String RANK_OP = "rank";

    /** Calls made before the plan is inspected: warmup, shape freeze and the first classification. */
    private static final int CALLS = 8;

    private boolean previousFolding;
    private boolean previousDynamicShapePlan;
    private SameDiff sd;

    @BeforeEach
    public void setUp() {
        previousFolding = Nd4j.getEnvironment().dspFrozenConstantFolding();
        previousDynamicShapePlan = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    @AfterEach
    public void tearDown() {
        try {
            if (sd != null) sd.close();
        } finally {
            sd = null;
            Nd4j.getEnvironment().setDspFrozenConstantFolding(previousFolding);
            InferenceSession.setDynamicShapePlanEnabled(previousDynamicShapePlan);
        }
    }

    @Test
    @DisplayName("Folding on: the rank slot is sealed FROZEN_CONSTANT after warmup")
    public void testFoldingOnSealsValueIndependentSlot() {
        Nd4j.getEnvironment().setDspFrozenConstantFolding(true);
        DspHandle handle = executeRankGraph();

        int rankSlot = handle.slotIndexForOp(RANK_OP);
        assertTrue(rankSlot >= 0, "no plan slot runs '" + RANK_OP + "'\n" + handle.planSummary());
        assertEquals(SlotState.FROZEN_CONSTANT.getNativeCode(), handle.slotState(rankSlot),
                "folding on: the value-independent rank slot must be FROZEN_CONSTANT\n" + handle.planSummary());

        // A segment of only frozen-constant slots reports FROZEN_CONSTANT and one holding a live
        // slot (mul_scalar reads a placeholder) does not, whichever segment the rank slot landed in.
        DspDebugger.SegmentReport segment = segmentOf(rankSlot);
        boolean segmentAllFrozen = isSegmentAllFrozenConstant(handle, segment);
        log.info("folding on: rank slot {} is in {} (all frozen constant: {})", rankSlot, segment, segmentAllFrozen);
        assertEquals(segmentAllFrozen,
                handle.segmentReplayMode(segment.index) == DspPlanAssertions.REPLAY_MODE_FROZEN_CONSTANT,
                "folding on: segment " + segment.index + " replay mode "
                        + handle.segmentReplayMode(segment.index) + " disagrees with its slot states\n"
                        + handle.planSummary());
    }

    @Test
    @DisplayName("Folding off: no slot is sealed, every segment dispatches, output equals native")
    public void testFoldingOffSealsNothing() {
        Nd4j.getEnvironment().setDspFrozenConstantFolding(false);
        DspHandle handle = executeRankGraph();

        int rankSlot = handle.slotIndexForOp(RANK_OP);
        assertTrue(rankSlot >= 0, "no plan slot runs '" + RANK_OP + "'\n" + handle.planSummary());
        assertNotEquals(SlotState.FROZEN_CONSTANT.getNativeCode(), handle.slotState(rankSlot),
                "folding off: the rank slot must not be sealed FROZEN_CONSTANT\n" + handle.planSummary());

        DspDebugger.SegmentReport segment = segmentOf(rankSlot);
        log.info("folding off: rank slot {} is in {}", rankSlot, segment);
        assertNotEquals(DspPlanAssertions.REPLAY_MODE_FROZEN_CONSTANT, handle.segmentReplayMode(segment.index),
                "folding off: segment " + segment.index + " holding the rank slot must still dispatch\n"
                        + handle.planSummary());
        for (int slot = segment.startSlot; slot <= segment.endSlot; slot++) {
            assertNotEquals(SlotState.FROZEN_CONSTANT.getNativeCode(), handle.slotState(slot),
                    "folding off: slot " + slot + " must not be sealed FROZEN_CONSTANT\n" + handle.planSummary());
        }
    }

    /**
     * Builds the graph, runs it {@link #CALLS} times comparing every output with a native
     * (plan-free) execution of the same graph, and returns the handle of the resulting plan.
     */
    private DspHandle executeRankGraph() {
        sd = SameDiff.create();
        buildRankGraph(sd);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        for (int call = 0; call < CALLS; call++) {
            INDArray input = Nd4j.rand(DataType.FLOAT, 3, 4);
            INDArray actual = sd.output(Collections.singletonMap(INPUT, input), OUTPUT).get(OUTPUT);
            assertEquals(nativeOutput(input), actual, "call " + call + ": plan output differs from native");
        }
        return sd.dsp();
    }

    private static void buildRankGraph(SameDiff graph) {
        SDVariable in0 = graph.placeHolder(INPUT, DataType.FLOAT, 3, 4);
        SDVariable scaled = in0.mul(1.0);
        graph.rank(OUTPUT, scaled);
    }

    private static INDArray nativeOutput(INDArray input) {
        final boolean previousPlan = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff reference = SameDiff.create()) {
            buildRankGraph(reference);
            return reference.output(Collections.singletonMap(INPUT, input), OUTPUT).get(OUTPUT).dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousPlan);
        }
    }

    private DspDebugger.SegmentReport segmentOf(int slot) {
        DspDebugger.SegmentReport segment = DspDebugger.attach(sd).analyzePlan().getSegmentForSlot(slot);
        assertNotNull(segment, "slot " + slot + " is not covered by any plan segment");
        return segment;
    }

    private static boolean isSegmentAllFrozenConstant(DspHandle handle, DspDebugger.SegmentReport segment) {
        for (int slot = segment.startSlot; slot <= segment.endSlot; slot++) {
            if (handle.slotState(slot) != SlotState.FROZEN_CONSTANT.getNativeCode()) return false;
        }
        return true;
    }
}
