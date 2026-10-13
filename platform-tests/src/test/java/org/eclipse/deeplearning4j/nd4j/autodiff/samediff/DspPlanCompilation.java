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

import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The single place a DSP test decides whether "the plan did not compile" is a failure or a
 * legitimate skip.
 *
 * <p>Every graph routed through DSP is executed by the native C++ plan executor, so the
 * question is not whether the backend has a capturing segment backend (CUDA graphs, Triton,
 * Vulkan compute, MLIR CPU JIT) but whether its binding implements native plan compilation
 * at all — {@link DynamicShapePlanExecutor#isNativePlanCompilationSupported()}. The CPU,
 * CUDA and Vulkan bindings all implement it ({@code legacy/cpu/NativeOps_dsp.cpp},
 * {@code legacy/cuda/NativeOps_dsp.cu}, {@code legacy/vulkan/NativeOps_dsp_plan.cpp}), so on
 * those backends an uncompiled plan after a DSP-routed {@code sd.output()} is a real failure
 * and must not be reported as skipped. Segment-backend availability (for example the MLIR CPU
 * JIT) is a separate, per-plan question answered by {@link DspHandle#availableBackends()}.
 */
public final class DspPlanCompilation {

    private DspPlanCompilation() {
    }

    /** Simple name of the active ND4J backend, for skip and failure messages. */
    public static String backendName() {
        return Nd4j.getBackend().getClass().getSimpleName();
    }

    /**
     * Skip only when the active backend has no native DSP plan compilation; otherwise fail
     * the test unless {@code handle} holds a compiled native plan.
     *
     * @param handle  handle obtained from {@code sd.dsp()} after the warm-up execution
     * @param context what the test was doing, included in the failure message
     */
    public static void requireCompiled(DspHandle handle, String context) {
        String backend = backendName();
        assumeTrue(DynamicShapePlanExecutor.isNativePlanCompilationSupported(),
                "Backend " + backend + " does not implement native DSP plan compilation "
                        + "(its binding inherits the NativeOps dispatchNativePlan default)");
        assertTrue(handle.isCompiled(),
                "DSP plan did not compile on " + backend + ", which implements native plan compilation ("
                        + context + "). DSP enabled=" + InferenceSession.isDynamicShapePlanEnabled()
                        + ". The warm-up output() either never routed through DSP or the native plan "
                        + "handle was dropped; this is a failure, not a missing capability.");
    }
}
