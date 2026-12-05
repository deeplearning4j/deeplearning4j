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
 * Item 3 regression (one admission unit at emission time): {@code NnapiGraphBackend::buildModel}
 * (libnd4j/include/graph/cpu/NnapiGraphBackend.cpp) gates the whole range it is about to
 * build through {@code kernelspec::admitRangeOnRegisteredLane(kernelspec::kEngineNnapi, rangeMembers,
 * published)} -- the SAME shared primitive {@code NativeDynamicShapePlan::placeSegmentBackend} /
 * {@code laneSegmentAdmission} (RowDispatchBackend.cpp) uses for the planner-time admission
 * decision, not a second, independently-maintained NNAPI-only admission copy. This test is the
 * NNAPI analogue of {@link TritonCpuLaneCorrectnessTest#testGreedyRangeAdmissionGateDoesNotRejectValidFusedChain}:
 * a positive-regression case proving a trivially admissible two-op chain reaches that shared gate
 * and is accepted, with {@link KernelSpecLaneRanAssertions#assertRanInLane} reading the plan's own
 * per-segment audit to prove the NNAPI lane -- not a native fallback -- actually compiled and
 * executed it.
 *
 * <p>Gated on {@code HAVE_NNAPI} via {@link Environment#buildInfoDeclares}, the same build-info
 * convention {@code NativeRegionStagingByteExactTest}/{@code VendorCentralArtifactEvidenceTest}/
 * {@code OneDnnGraphPartitionCountGateTest}/{@code LaneUnderTest} already use for OpenVINO/ACL --
 * buildInfo() did not emit {@code HAVE_NNAPI} (or {@code HAVE_MLX}/{@code HAVE_TPU}/
 * {@code HAVE_OPENVINO}) before this change; it does now (build_info.cpp). This skips on every
 * desktop host (no Android/NNAPI toolchain compiled in) and runs for real on an NNAPI-enabled
 * Android artifact.
 */
class NnapiLaneRangeAdmissionRegressionTest {

    private static final String NNAPI_BACKEND = "Android NNAPI";

    @Test
    void addMulChainAdmitsAndExecutesOnNnapi() {
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_NNAPI"),
                "HAVE_NNAPI not compiled into this artifact");

        INDArray x = Nd4j.linspace(-3, 3, 24, DataType.FLOAT).reshape(4, 6);
        INDArray y = Nd4j.linspace(0.1, 2.4, 24, DataType.FLOAT).reshape(4, 6);

        SameDiff sd = SameDiff.create();
        SDVariable px = sd.placeHolder("x", DataType.FLOAT, 4, 6);
        SDVariable py = sd.placeHolder("y", DataType.FLOAT, 4, 6);
        // ADD then MUL: both directly MAP/ADMIT-ed by SD_NNAPI_EXPR_TRANSLATIONS
        // (NnapiLaneMetadata.h) -- no composition, so this chain exercises the
        // range-level admission gate itself, not a composed-op fallback decision.
        SDVariable out = px.add(1.0).mul(py).rename("out");
        sd.setGraphExecutionMode(GraphExecutionMode.NNAPI);

        Map<String, INDArray> feeds = new HashMap<>();
        feeds.put("x", x);
        feeds.put("y", y);
        INDArray actual = sd.output(feeds, "out").get("out");

        assertRanInLane(sd, NNAPI_BACKEND, "NNAPI add+mul range admission");

        INDArray expected = x.add(1.0).mul(y);
        KernelCatalogComparison.assertBitExact("NNAPI add+mul chain vs native", expected, actual);
    }
}
