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

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.HashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assumptions.assumeTrue;
import static org.nd4j.autodiff.samediff.dsp.KernelSpecLaneRanAssertions.assertRanInLane;

/**
 * Item 3 regression (one admission unit at emission time): {@code TritonGraphBackend}'s segment
 * compiler (libnd4j/include/graph/gpu/TritonGraphBackend_compile.cu:437-438 for the initial
 * single-slot routing decision, :509 for every candidate the greedy range-growth loop considers)
 * gates through {@code kernelspec::admitRangeOnRegisteredLane(kernelspec::kEngineTriton, ...)} --
 * the identical call, on the identical {@code kEngineTriton} string,
 * {@link TritonCpuLaneCorrectnessTest#testGreedyRangeAdmissionGateDoesNotRejectValidFusedChain}
 * already regresses for the CPU Triton backend (TritonCpuGraphBackend_compile.cpp's mirror-image
 * code at the same two call sites). This is that same gate reached through the GPU backend
 * instead, proving GPU and CPU Triton do not maintain two independently-drifting admission
 * copies merely because they target different devices.
 *
 * <p>Gated on {@code Nd4j.getNativeOps().isTritonAvailable()} (Triton is multi-backend; this is
 * the one correct availability gate, not a build-info flag) AND the CUDA backend specifically --
 * {@code TritonCpuLaneCorrectnessTest} already owns the CPU case, so this test must not silently
 * re-run the same scenario there and call it GPU coverage. Skips on a CPU/Vulkan backend or when
 * Triton itself is unavailable; runs for real on CUDA with Triton compiled in.
 */
class TritonGpuLaneRangeAdmissionRegressionTest {

    private static final String TRITON_GPU_BACKEND = "Triton GPU";

    // The CUDA backend class is org.nd4j.linalg.jcublas.JCublasBackend: its name never contains
    // "cuda", so a class-name check skipped this test on the one backend it exists for.
    private static boolean isCudaBackend() {
        return Nd4j.backends().isCudaAvailable();
    }

    private static boolean isTritonAvailable() {
        try {
            return Nd4j.getNativeOps().isTritonAvailable();
        } catch (Throwable t) {
            return false;
        }
    }

    @Test
    void addMulChainAdmitsAndExecutesOnTritonGpu() {
        assumeTrue(isCudaBackend(), "this test is the CUDA/Triton-GPU case; TritonCpuLaneCorrectnessTest owns CPU");
        assumeTrue(isTritonAvailable(), "Triton unavailable on this build");

        final boolean prevCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        try {
            Nd4j.getEnvironment().setTritonCompileAll(true);

            INDArray x = Nd4j.linspace(-3, 3, 24, DataType.FLOAT).reshape(4, 6);
            INDArray y = Nd4j.linspace(0.1, 2.4, 24, DataType.FLOAT).reshape(4, 6);

            SameDiff sd = SameDiff.create();
            SDVariable px = sd.placeHolder("x", DataType.FLOAT, 4, 6);
            SDVariable py = sd.placeHolder("y", DataType.FLOAT, 4, 6);
            SDVariable out = px.add(1.0).mul(py).rename("out");
            sd.setGraphExecutionMode(GraphExecutionMode.TRITON);

            Map<String, INDArray> feeds = new HashMap<>();
            feeds.put("x", x);
            feeds.put("y", y);
            // The first invocation is the segment's warmup (the DSP executor lifecycle runs it
            // natively; the compiled Triton kernel serves the later executions), so the lane
            // evidence of a single invocation is necessarily "nothing ran on Triton". Run the
            // steady state the same way TritonCpuLaneCorrectnessTest's lane-ran tests do, and
            // assert on the last invocation.
            INDArray actual = null;
            for (int i = 0; i < 4; i++) {
                actual = sd.output(feeds, "out").get("out");
            }

            assertRanInLane(sd, TRITON_GPU_BACKEND, "Triton GPU add+mul range admission");

            INDArray expected = x.add(1.0).mul(y);
            KernelCatalogComparison.assertBitExact("Triton GPU add+mul chain vs native", expected, actual);
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(prevCompileAll);
        }
    }
}
