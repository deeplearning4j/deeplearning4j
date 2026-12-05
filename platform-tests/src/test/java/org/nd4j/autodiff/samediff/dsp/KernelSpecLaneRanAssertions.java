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
 *  *  SPDX-License-Identifier: Apache-2.0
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
 * Ran-in-lane evidence, generic over the compiled-lane display name
 * ({@code GraphBackend::name()}). A parity check alone proves nothing about
 * which lane ran a graph: a segment one lane declined (or admitted but never
 * built -- see ADR-0115's trace, the two-part GRAPH_BACKEND /
 * DEVICE_REPLAY admission bug that silently ran a Vulkan GEM_TRITON request
 * on no lane at all while still reporting correct values) can run on another
 * backend and still match native, or reach a frozen/replaying state with zero
 * post-freeze executions. These assertions read the plan's own per-segment
 * audit ({@code NativeDynamicShapePlan::getSegmentCompilationAudit}) for the
 * invocation that just ran, the same evidence
 * {@link TritonCpuLaneAssertions#assertRanInTritonCpu} reads for the Triton
 * CPU lane specifically -- this is that same check, parameterized by backend
 * name, for every other compiled lane's own regression test (TPU StableHLO,
 * MLX Apple Silicon, Android NNAPI, Triton GPU) instead of one copy per lane.
 */
public final class KernelSpecLaneRanAssertions {

    private KernelSpecLaneRanAssertions() {
    }

    /**
     * The last invocation of {@code sd} executed at least one segment compiled
     * by {@code backendName} ({@code GraphBackend::name()}, e.g. {@code "TPU
     * StableHLO"}, {@code "MLX Apple Silicon"}, {@code "Android NNAPI"},
     * {@code "Triton GPU"}), and at least one op of it was emitted and executed
     * by that backend -- not merely admitted, not merely compiled, and not
     * silently run natively while the DSP plan still reports a clean frozen
     * state.
     */
    public static void assertRanInLane(SameDiff sd, String backendName, String context) {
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
            if (!backendName.equals(audit.get("compiledByBackend").getAsString())) continue;
            assertTrue(audit.get("backendExecutedThisInvocation").getAsBoolean()
                            && backendName.equals(audit.get("executedByBackend").getAsString()),
                    context + ": a " + backendName + " segment was compiled but not executed by " + backendName
                            + " in the last invocation: " + json);
            for (JsonElement entry : audit.getAsJsonArray("operations")) {
                if (entry.getAsJsonObject().get("emittedExecutedThisInvocation").getAsBoolean())
                    emittedAndExecuted = true;
            }
        }
        assertTrue(emittedAndExecuted, context + ": no op was compiled and executed by " + backendName
                + " in the last invocation (the graph ran on another backend, or admitted with nothing built). "
                + "Audits:\n" + audits);
    }
}
