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

package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * {@link HelperEngineTiming#capture}'s restore contract: a body that throws leaves op timing exactly as
 * capture() found it. Before the fix, the disable/reset lived in the export block's own finally, and a
 * throwing body propagated its exception out of the FIRST try/finally — so the reset never ran and native
 * op timing stayed enabled for the rest of the JVM (every op afterwards paid the timing overhead, and every
 * later capture's reset-at-entry silently hid the leak).
 *
 * <p>The discriminator is {@code isOpTimingEnabled()}: capture() enables timing, so a throwing body that
 * skips the reset leaves it on (1); the fixed capture() always disables it on the way out (0).
 */
public class HelperEngineTimingThrowingBodyTest extends BaseNd4jTestWithBackends {

    @Override
    public char ordering() {
        return 'c';
    }

    @Test
    void aThrowingBodyLeavesOpTimingDisabled() {
        final INDArray x = Nd4j.rand(DataType.FLOAT, 8, 8);
        final RuntimeException raised = assertThrows(RuntimeException.class, () ->
                HelperEngineTiming.capture("u34-throwing-body", () -> {
                    // Real work first, so the throwing capture has flushed timing rows behind it
                    Nd4j.sum(x, 1);
                    throw new IllegalStateException("the capture body's own failure");
                }));
        assertEquals("the capture body's own failure", raised.getMessage(),
                "the body's own exception is the one that propagates");

        // capture() disables timing on entry and must disable it on exit, whatever the body did
        assertEquals(0, NativeOpsHolder.getInstance().getDeviceNativeOps().isOpTimingEnabled(),
                "capture() left native op timing ENABLED after its body threw — every op the rest of "
                        + "the JVM runs would keep paying the timing overhead until some later capture "
                        + "silently disabled it");

        // And a healthy capture after the throwing one still functions end to end: it records the op it
        // ran (a non-empty export) and again leaves timing disabled
        final List<HelperEngineTiming.Row> rows = HelperEngineTiming.capture("u34-after-throwing-body",
                () -> Nd4j.sum(x, 1));
        assertTrue(rows.stream().anyMatch(row -> row.calls > 0),
                "the healthy capture recorded the sum it ran: " + rows);
        assertEquals(0, NativeOpsHolder.getInstance().getDeviceNativeOps().isOpTimingEnabled(),
                "a healthy capture must also leave timing disabled");
    }
}
