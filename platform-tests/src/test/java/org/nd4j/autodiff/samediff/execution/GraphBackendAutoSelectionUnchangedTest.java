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
package org.nd4j.autodiff.samediff.execution;

import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * ADR-0142 stage 1 runtime complement to {@code GraphBackendCostModelStage1Test}
 * ({@code org.nd4j.dsp.model}, a source-lint test proving {@code rankForAuto}'s body
 * never mutates its candidate list). That test is exhaustive over source but says
 * nothing about what the *compiled, resolved* backend actually is at runtime. This
 * test closes that gap on whichever backend this module is built against: CPU
 * ({@code nd4j-native}) or CUDA ({@code nd4j-cuda-12.9}) -- run once per backend, the
 * same source exercises both, exactly like {@link DynamicShapePlanExecutorModeResolutionTest}
 * in this package.
 *
 * <p>ADR-0061, as corrected by ADR-0142, documents that {@code MlirCpuGraphBackend}
 * ({@code name() == "MLIR CPU JIT"}) and {@code ArmHybridGraphBackend}
 * ({@code name() == "ARM MLIR CPU"}) are pushed onto the GEM_AUTO catalog
 * ({@code NativeDynamicShapePlan_segments.cpp}'s {@code getGraphBackendCandidates()})
 * only when a plan's {@code backendPriority_} explicitly names them -- never by
 * default admission the way OpenVINO/oneDNN/ACL/NNAPI (CPU) or Triton/NVRTC/PTX (CUDA)
 * are. {@code GraphBackendCostModel::rankForAuto} is an intentional stage-1 no-op, so
 * compiling a representative multi-op graph under plain {@link GraphExecutionMode#AUTO}
 * (no explicit backend-priority override) must still never resolve any segment to
 * either name. This holds trivially on a CUDA build (neither backend is even
 * registered there) and is the actual claim under test on a CPU build.
 */
class GraphBackendAutoSelectionUnchangedTest {

    private static final String MLIR_CPU_JIT = "MLIR CPU JIT";
    private static final String ARM_MLIR_CPU = "ARM MLIR CPU";

    @Test
    void defaultAutoResolutionNeverPicksMlirOrArmHybridByDefault() {
        try (SameDiff sd = SameDiff.create()) {
            // A two-op chain so the segment the resolver considers has something to
            // fuse (segSize >= 2) -- the exact case GraphBackendCostModel::
            // clearsProfitabilityFloor's "at least 2 ops" floor governs.
            SDVariable input = sd.placeHolder("input", DataType.FLOAT, 1, 4);
            input.add(1.0).mul(2.0).rename("out");

            GraphExecutionMode effective = sd.compileNativeDynamicShapePlan(
                    Collections.singletonList("out"), GraphExecutionMode.AUTO, true);
            assertNotNull(effective, "AUTO must reach the native plan and resolve to some mode");

            // compileNativeDynamicShapePlan serializes the plan only; the native plan handle (and
            // with it the resolved segments) comes from the shape-keyed native plan cache on the
            // first execution ("dispatch deferred to execute time", DynamicShapePlanExecutor).
            sd.output(Collections.singletonMap("input", Nd4j.ones(DataType.FLOAT, 1, 4)), "out");

            DspHandle handle = new DspHandle(sd);
            assertTrue(handle.isCompiled(),
                    "the first execution after compileNativeDynamicShapePlan must produce a native plan handle");

            int numSegments = handle.numSegments();
            for (int i = 0; i < numSegments; i++) {
                String backend = handle.segmentCompiledBackend(i);
                assertFalse(MLIR_CPU_JIT.equals(backend),
                        "segment " + i + " resolved to MLIR CPU JIT under plain AUTO with no "
                                + "explicit backendPriority_ override -- this must stay opt-in only "
                                + "until ADR-0142 stage 2 is authorized");
                assertFalse(ARM_MLIR_CPU.equals(backend),
                        "segment " + i + " resolved to ARM MLIR CPU under plain AUTO with no "
                                + "explicit backendPriority_ override -- this must stay opt-in only "
                                + "until ADR-0142 stage 2 is authorized");
            }
        }
    }
}
