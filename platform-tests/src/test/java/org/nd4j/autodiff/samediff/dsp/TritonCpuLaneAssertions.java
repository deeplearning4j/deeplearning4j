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

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;

import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Ran-in-lane evidence for the Triton-CPU lane. A parity check alone proves nothing about the lane:
 * a segment the lane declined (or failed to publish) runs on another backend and still matches
 * native. These assertions read the plan's own per-segment audit
 * ({@code NativeDynamicShapePlan::getSegmentCompilationAudit}) for the invocation that just ran.
 */
final class TritonCpuLaneAssertions {

    /** {@code TritonCpuGraphBackend::name()}. */
    static final String TRITON_CPU = "Triton CPU";

    private TritonCpuLaneAssertions() {
    }

    /**
     * The last invocation of {@code sd} executed at least one segment compiled by Triton CPU, and
     * at least one op of it was emitted and executed by Triton CPU (not native-handled).
     */
    static void assertRanInTritonCpu(SameDiff sd, String context) {
        DspHandle handle = sd.dsp();
        assertNotNull(handle, context + ": no DSP plan was built");
        assertTrue(handle.numSegments() > 0, context + ": the DSP plan has no segments");
        boolean emittedAndExecuted = false;
        StringBuilder audits = new StringBuilder();
        for (int i = 0; i < handle.numSegments(); i++) {
            String json = handle.segmentCompilationAudit(i);
            audits.append(json).append('\n');
            if (json == null || json.isEmpty()) continue;
            JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
            if (!TRITON_CPU.equals(audit.get("compiledByBackend").getAsString())) continue;
            assertTrue(audit.get("backendExecutedThisInvocation").getAsBoolean()
                            && TRITON_CPU.equals(audit.get("executedByBackend").getAsString()),
                    context + ": a Triton CPU segment was compiled but not executed by Triton CPU in the "
                            + "last invocation: " + json);
            for (JsonElement entry : audit.getAsJsonArray("operations")) {
                if (entry.getAsJsonObject().get("emittedExecutedThisInvocation").getAsBoolean())
                    emittedAndExecuted = true;
            }
        }
        assertTrue(emittedAndExecuted, context + ": no op was compiled and executed by " + TRITON_CPU
                + " in the last invocation (the graph ran on another backend). Audits:\n" + audits);
    }
}
