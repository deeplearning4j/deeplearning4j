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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0115 regression gate, isolated from {@link StageScheduleGridStrideParityTest}'s
 * grid-stride scenario: {@code GraphExecutionMode.TRITON} requested on the Vulkan
 * backend must either run as a real compiled lane (when
 * {@code Nd4j.getNativeOps().isTritonAvailable()} is true, as it is on every Vulkan
 * build with the MLIR/SPIR-V runtime compiled in) or be rejected with a reason --
 * never silently admitted as {@code SelectedBackend::GRAPH_BACKEND} with zero
 * resolvable {@code GraphBackend} catalog candidates.
 *
 * <p>Root cause (see ADR-0115's trace): Vulkan registers no
 * Triton/NVRTC/PTX {@code GraphBackend} catalog candidate
 * ({@code dspGetTritonBackend()}/{@code dspGetNvrtcBackend()}/{@code dspGetPtxBackend()}
 * in {@code VulkanDspDispatch.cpp} all return {@code nullptr} -- Vulkan's compiled
 * JIT path was then a recorder outside that catalog), but {@code placeSegmentBackend()}
 * ({@code libnd4j/include/graph/impl/NativeDynamicShapePlan.cpp}) treated every
 * {@code requiresCompilation} mode (including {@code GEM_TRITON}) as serviced only
 * by that catalog. With zero candidates, the segment was placed at
 * {@code SelectedBackend::GRAPH_BACKEND} anyway and never resolved a backend, so it
 * never emitted a JIT event and never counted a post-freeze execution, even though
 * the plan still produced correct values. This is unconditional on disk-cache state
 * (reproduces on a plan's very first compile) -- it is a mode-admission bug, not a
 * {@code DspPlanDiskCache} model-identity key collision.
 *
 * <p>The first fix routed {@code GEM_TRITON} to the legacy Vulkan recorder through
 * {@code platformCompilerReplayBackend()}. Since ADR-0144 that recorder
 * is the catalog's {@code VulkanGraphBackend}, which resolves {@code GEM_TRITON}
 * itself -- the same compiler {@code isTritonAvailable()} promises services the
 * request -- so the segment is a {@code GRAPH_BACKEND} placement with a real
 * candidate. CUDA/CPU register their own catalog candidates for {@code GEM_TRITON};
 * this test simply confirms TRITON still works end to end there.
 *
 * <p><b>Run:</b>
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=VulkanTritonModeAdmissionRegressionTest \
 *       -Dbackend.artifactId=nd4j-vulkan \
 *       2&gt;&amp;1 | tee /tmp/vulkan-triton-mode-admission.log
 * </pre>
 */
@Slf4j
@Tag("dsp")
@DisplayName("GEM_TRITON admission on Vulkan must run as a real compiled lane, never a dead GRAPH_BACKEND placement")
public class VulkanTritonModeAdmissionRegressionTest {

    @BeforeEach
    void setUp() {
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    @Test
    @DisplayName("trivial add under GraphExecutionMode.TRITON freezes and executes post-freeze at least once")
    void tritonModeOnActiveBackendReachesPostFreezeExecution() {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(),
                "Triton is not available on this backend/build; nothing to regress here");

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope scope = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.JIT | DspDiagnostics.GRAPH_REPLAY);
             SameDiff sd = SameDiff.create()) {
            DspDiagnostics.setLevel(Math.max(Nd4j.getNativeOps().dspDiagGetLevel(), DspDiagnostics.LEVEL_DETAILED));

            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 4);
            x.add("out", 1.0);
            sd.setOutputs("out");
            sd.setGraphExecutionMode(GraphExecutionMode.TRITON);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> placeholders = new LinkedHashMap<>();
            try (INDArray input = Nd4j.ones(DataType.FLOAT, 4, 4)) {
                placeholders.put("x", input);
                // Warm-up call: compiles the plan but is not proof the compiled lane itself ran
                // (DspPlanCompilation#laneExecutedThisCall). The assertions below run on the
                // LANE'S OWN post-freeze result, not this warm-up's native/slot-by-slot output.
                sd.output(placeholders, "out");
                try (INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(sd.dsp(),
                        () -> sd.output(placeholders, "out").get("out"), "Vulkan TRITON admission").dup()) {
                    assertEquals(DataType.FLOAT, actual.dataType(), "output dtype");
                    assertEquals(2.0, actual.meanNumber().doubleValue(),
                            "sanity: ones + 1.0 == 2.0 everywhere");
                }
            }

            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled(), "TRITON: plan never compiled");
            assertTrue(handle.lifecycleSnapshot().isShapesFrozenOrReplaying(), "TRITON: never froze");
            assertTrue(handle.frozenExecCount() > 0,
                    "TRITON: no post-freeze execution -- the mode was admitted into a dead GRAPH_BACKEND "
                            + "placement with zero resolvable catalog candidates instead of running as a real "
                            + "compiled lane (ADR-0115)");
            assertEquals(0, handle.lastExecSegmentsFailed(), "TRITON: a segment failed during replay");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
