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
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.HashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assumptions.assumeTrue;
import static org.nd4j.autodiff.samediff.dsp.KernelSpecLaneRanAssertions.assertRanInLane;

/**
 * Item 3 regression (one admission unit at emission time): {@code MlxIRBuilder::buildGraph}
 * (libnd4j/include/graph/cpu/MlxIRBuilder.cpp:260-277) gates the whole range it is about to bind
 * and emit through {@code admitRangeOnRegisteredLane(kEngineMlx, rangeMembers, published)} --
 * the SAME shared primitive the planner's {@code laneSegmentAdmission} (RowDispatchBackend.cpp)
 * uses, not a second, independently-maintained MLX-only admission copy (a rejection there throws,
 * per that file's own comment, rather than silently emitting an unadmitted range). This test is
 * the MLX analogue of {@link TritonCpuLaneCorrectnessTest#testGreedyRangeAdmissionGateDoesNotRejectValidFusedChain}:
 * a positive-regression case proving a trivially admissible two-op chain reaches that shared gate
 * and is accepted, with {@link KernelSpecLaneRanAssertions#assertRanInLane} reading the plan's own
 * per-segment audit to prove the MLX lane -- not a native fallback -- actually compiled and
 * executed it.
 *
 * <p>Gated on {@code HAVE_MLX} via {@link Environment#buildInfoDeclares}, the same build-info
 * convention {@code NativeRegionStagingByteExactTest}/{@code VendorCentralArtifactEvidenceTest}
 * already use for OpenVINO/ACL -- buildInfo() did not emit {@code HAVE_MLX} (or
 * {@code HAVE_NNAPI}/{@code HAVE_TPU}/{@code HAVE_OPENVINO}) before this change; it does now
 * (build_info.cpp). {@code MetalEnvironment.isMlxAvailable()} is a different, OS/arch-level check
 * for the separate nd4j-metal backend, not this DSP lane's own compiled-in fact, so this test uses
 * the same buildInfo mechanism every other compiled lane's test does instead. This skips on every
 * non-Apple-Silicon host and runs for real on an MLX-enabled build.
 */
class MlxLaneRangeAdmissionRegressionTest {

    private static final String MLX_BACKEND = "MLX Apple Silicon";

    @Test
    void addMulChainAdmitsAndExecutesOnMlx() {
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_MLX"),
                "HAVE_MLX not compiled into this artifact");

        INDArray x = Nd4j.linspace(-3, 3, 24, DataType.FLOAT).reshape(4, 6);
        INDArray y = Nd4j.linspace(0.1, 2.4, 24, DataType.FLOAT).reshape(4, 6);

        SameDiff sd = SameDiff.create();
        SDVariable px = sd.placeHolder("x", DataType.FLOAT, 4, 6);
        SDVariable py = sd.placeHolder("y", DataType.FLOAT, 4, 6);
        // ADD then MUL: both directly translated (MlxKernelExprLane.cpp's
        // ExprOp::ADD / ExprOp::MUL cases) -- no composition, so this chain
        // exercises the range-level admission gate itself.
        SDVariable out = px.add(1.0).mul(py).rename("out");
        sd.setGraphExecutionMode(GraphExecutionMode.MLX);

        Map<String, INDArray> feeds = new HashMap<>();
        feeds.put("x", x);
        feeds.put("y", y);
        // The first invocation is the segment's native warmup: the lane compiles in it and
        // runs its artifact from the next one on. The lane evidence below is read from the
        // last invocation, so the graph runs more than once, as its Triton CPU analogue does.
        INDArray actual = null;
        for (int i = 0; i < 4; i++) {
            actual = sd.output(feeds, "out").get("out");
        }

        assertRanInLane(sd, MLX_BACKEND, "MLX add+mul range admission");

        INDArray expected = x.add(1.0).mul(y);
        KernelCatalogComparison.assertBitExact("MLX add+mul chain vs native", expected, actual);
    }
}
