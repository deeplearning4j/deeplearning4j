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

import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * {@link LaneUnderTest.LanePin} composition: the pins of two live plans compose in the process-wide
 * {@code nd4j.dsp.opBackendPriority} text, and each pin's close() removes exactly its own rules, whatever order the
 * pins close in -- a closed pin's rules never leak into a later compile.
 */
class LanePinCompositionTest {

    @Test
    void withoutRulesRemovesExactlyOneOccurrenceOfEachOwnRule() {
        assertEquals("b=X;c=Y", LaneUnderTest.withoutRules("a=X;b=X;c=Y", Collections.singletonList("a=X")));
        assertEquals("a=X;c=Y", LaneUnderTest.withoutRules("a=X;b=X;c=Y", Collections.singletonList("b=X")));
        // A key two live pins share: each close removes one occurrence, so the other pin's rule stays in force.
        assertEquals("a=X", LaneUnderTest.withoutRules("a=X;a=X", Collections.singletonList("a=X")));
        assertEquals("", LaneUnderTest.withoutRules("a=X", Collections.singletonList("a=X")));
        // A rule that is no longer in force: something replaced the text under a live pin.
        assertThrows(AssertionError.class, () -> LaneUnderTest.withoutRules("b=X", Collections.singletonList("a=X")));
    }

    @Test
    void pinsOfTwoLivePlansCloseOutOfOrder() {
        LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        lane.requireRunnable();
        Environment env = Nd4j.getEnvironment();
        String original = env.dspOpBackendPriority() == null ? "" : env.dspOpBackendPriority();
        try (SameDiff added = SameDiff.create(); SameDiff multiplied = SameDiff.create()) {
            SDVariable ax = added.placeHolder("x", DataType.FLOAT, 4);
            SDVariable ay = added.placeHolder("y", DataType.FLOAT, 4);
            ax.add(ay);
            SDVariable mx = multiplied.placeHolder("x", DataType.FLOAT, 4);
            SDVariable my = multiplied.placeHolder("y", DataType.FLOAT, 4);
            mx.mul(my);

            LaneUnderTest.LanePin first = lane.pinBeforeFirstCompile(added, "added");
            LaneUnderTest.LanePin second = lane.pinBeforeFirstCompile(multiplied, "multiplied");
            String both = env.dspOpBackendPriority();
            assertTrue(both.contains("declarable/add="), both);
            assertTrue(both.contains("declarable/multiply="), both);

            // Out of order: the FIRST pin closes while the second is still live.
            first.close();
            String afterFirst = env.dspOpBackendPriority();
            assertFalse(afterFirst.contains("declarable/add="), "the closed pin's rule stayed in force: " + afterFirst);
            assertTrue(afterFirst.contains("declarable/multiply="), "the live pin's rule was dropped: " + afterFirst);

            second.close();
            assertEquals(original, env.dspOpBackendPriority() == null ? "" : env.dspOpBackendPriority());
        } finally {
            env.setDspOpBackendPriority(original);
        }
    }
}
