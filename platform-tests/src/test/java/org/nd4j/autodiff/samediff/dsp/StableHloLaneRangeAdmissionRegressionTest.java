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
 * Item 3 regression (one admission unit at emission time): {@code StableHloGraphLowering}'s
 * module-emitting entry (libnd4j/include/graph/tpu/StableHloGraphLowering.cpp:140-142) gates the
 * exact live range it is about to emit through
 * {@code kernelspec::admitRangeOnRegisteredLane(kernelspec::kEngineStableHlo, members, published)}
 * -- the SAME shared primitive the planner's {@code laneSegmentAdmission} (RowDispatchBackend.cpp)
 * uses, in addition to (never instead of) the per-member {@code admitOnRegisteredLane} loop above
 * it, because this eager caller has no plan-time shape cache to run the full planner admission
 * against. This test is the TPU/StableHLO analogue of
 * {@link TritonCpuLaneCorrectnessTest#testGreedyRangeAdmissionGateDoesNotRejectValidFusedChain}:
 * a positive-regression case proving a trivially admissible two-op chain reaches that shared gate
 * and is accepted, with {@link KernelSpecLaneRanAssertions#assertRanInLane} reading the plan's own
 * per-segment audit to prove the TPU StableHLO lane -- not a native fallback -- actually compiled
 * and executed it.
 *
 * <p>Gated on {@code HAVE_TPU} via {@link Environment#buildInfoDeclares}, the same build-info
 * convention {@code NativeRegionStagingByteExactTest}/{@code VendorCentralArtifactEvidenceTest}
 * already use for OpenVINO/ACL -- buildInfo() did not emit {@code HAVE_TPU} (or
 * {@code HAVE_NNAPI}/{@code HAVE_MLX}/{@code HAVE_OPENVINO}) before this change; it does now
 * (build_info.cpp), reading {@code SD_TPU} (BuildTPU.cmake's own compile definition -- TPU has no
 * config.h-generated {@code HAVE_TPU} macro the way OPENVINO/NNAPI/MLX each do) while still
 * emitting the {@code "HAVE_TPU"} line for consistency with every other lane's build-info test.
 * This skips on every host without a PJRT/TPU-chip build and runs for real on one.
 */
class StableHloLaneRangeAdmissionRegressionTest {

    private static final String TPU_BACKEND = "TPU StableHLO";

    @Test
    void addMulChainAdmitsAndExecutesOnStableHlo() {
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_TPU"),
                "HAVE_TPU not compiled into this artifact");

        INDArray x = Nd4j.linspace(-3, 3, 24, DataType.FLOAT).reshape(4, 6);
        INDArray y = Nd4j.linspace(0.1, 2.4, 24, DataType.FLOAT).reshape(4, 6);

        SameDiff sd = SameDiff.create();
        SDVariable px = sd.placeHolder("x", DataType.FLOAT, 4, 6);
        SDVariable py = sd.placeHolder("y", DataType.FLOAT, 4, 6);
        // ADD then MUL: both directly translated (StableHloKernelExprEmitter.cpp's
        // ExprOp::ADD / ExprOp::MUL opcode cases) -- no composition, so this chain
        // exercises the range-level admission gate itself.
        SDVariable out = px.add(1.0).mul(py).rename("out");
        sd.setGraphExecutionMode(GraphExecutionMode.TPU);

        Map<String, INDArray> feeds = new HashMap<>();
        feeds.put("x", x);
        feeds.put("y", y);
        INDArray actual = sd.output(feeds, "out").get("out");

        assertRanInLane(sd, TPU_BACKEND, "TPU StableHLO add+mul range admission");

        INDArray expected = x.add(1.0).mul(y);
        KernelCatalogComparison.assertBitExact("TPU StableHLO add+mul chain vs native", expected, actual);
    }
}
