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

package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.MatrixBandPart;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.HashMap;
import java.util.Map;

import static org.eclipse.deeplearning4j.nd4j.linalg.ops.GatherDeviceIndexRecordTest.withCudaGraphReplayEnvironment;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.KvWindowAdmissionTest.nextOp;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.KvWindowAdmissionTest.refusalMessage;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.MatrixBandBoundDeviceRecordTest.band;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.MatrixBandBoundDeviceRecordTest.expectedBandRefusal;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The compiled half of the band record (F-b4a5): a DSP CUDA-graph replay of {@code matrix_band_part} over placeholder
 * bound tensors (EXTERNAL_INPUT operands). Warmups feed host-written bounds, so the plan's host guard checks them. A
 * later replay is fed a bound written by a device op: its host copy is stale, so the guard leaves it to the device
 * (guard-A's DEVICE_RESIDENT verdict), and the captured kernel -- a compiled BAND_MASK lane's position program
 * (PositionRefusal) or the native kernel -- records the refusal (KERNEL_STATUS_MATRIX_BAND_LOWER) with the op's own
 * text; the next replay with valid host bounds is green on the same plan and applies them.
 *
 * <ul>
 *   <li>INT64 bounds: a device-written lower bound 5 over 4 rows is refused as 5.</li>
 *   <li>UINT64 bounds: a device-written 2^64 - 1 is refused as 9223372036854775807 (saturated), never read as the
 *       wrapped -1 that would keep the whole side.</li>
 * </ul>
 * CUDA only (CPU has no device-resident operand: its host guard refuses at the call, MatrixBandBoundDeviceRecordTest).
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class CompiledBandBoundRecordTest extends BaseNd4jTestWithBackends {

    private static final int ROWS = 4;
    private static final int COLS = 4;

    private static INDArray input() {
        return Nd4j.linspace(DataType.FLOAT, 1, 1, ROWS * COLS).reshape(ROWS, COLS);
    }

    private static void replayRefusesADeviceWrittenBound(DataType boundType, INDArray deviceWrittenLower,
                                                         long namedLower) {
        withCudaGraphReplayEnvironment(() -> {
            try (SameDiff sd = SameDiff.create()) {
                final INDArray data = input();
                final SDVariable x = sd.placeHolder("data", DataType.FLOAT, ROWS, COLS);
                final SDVariable lower = sd.placeHolder("lower", boundType);
                final SDVariable upper = sd.placeHolder("upper", boundType);
                new MatrixBandPart(sd, x, lower, upper).outputVariable().add("out", 0.25);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.compileDynamicShapePlan("out");
                sd.compileNativeDynamicShapePlan("out");

                final Map<String, INDArray> feeds = new HashMap<>(Map.of("data", data,
                        "lower", Nd4j.scalar(DataType.LONG, 1L).castTo(boundType),
                        "upper", Nd4j.scalar(DataType.LONG, 0L).castTo(boundType)));
                // Host-actual bounds through warmup and capture: the host guard checks them.
                feeds.get("lower").getLong(0);
                feeds.get("upper").getLong(0);
                for (int warmup = 0; warmup < 12; warmup++) {
                    final INDArray out = sd.output(feeds, "out").get("out");
                    Nd4j.getExecutioner().commit();
                    assertEquals(band(data, 1, 0).add(0.25), out, boundType + " warmup " + warmup);
                    out.close();
                }
                DspPlanAssertions.assertTotalGraphReplaysAtLeast(sd, 1,
                        "the band must reach CUDA-graph replay over its placeholder bounds");
                DspPlanAssertions.assertNoCaptureFailures(sd, "captured band over placeholder bounds");

                // A device-written lower bound: the host guard cannot read it, the captured kernel records it.
                feeds.put("lower", deviceWrittenLower);
                final String context = boundType + " replayed band, device-written lower bound " + namedLower;
                final String surfaced = refusalMessage(context, false,
                        () -> sd.output(feeds, "out").values().forEach(INDArray::close));
                final String expected = expectedBandRefusal("lower", namedLower, ROWS);
                assertTrue(surfaced.contains(expected),
                        context + ": expected \"" + expected + "\" in \"" + surfaced + "\"");

                // Valid host bounds on the same plan: green, applied, and the next op succeeds.
                final INDArray two = Nd4j.scalar(DataType.LONG, 2L).castTo(boundType);
                two.getLong(0);
                feeds.put("lower", two);
                final INDArray out = sd.output(feeds, "out").get("out");
                Nd4j.getExecutioner().commit();
                nextOp();
                assertEquals(band(data, 2, 0).add(0.25), out, boundType + ": valid replay after a recorded bound");
                out.close();
                DspPlanAssertions.assertNoCaptureFailures(sd, "band after a recorded bound");
            }
        });
    }

    @ParameterizedTest
    @MethodSource("configs")
    public void aReplayedBandRecordsADeviceWrittenPlaceholderBound(Nd4jBackend backend) {
        assumeTrue(Nd4j.getExecutioner().getClass().getSimpleName().startsWith("Cuda"), "CUDA-graph replay");
        final INDArray five = Nd4j.scalar(DataType.LONG, 4L);
        five.addi(1);
        replayRefusesADeviceWrittenBound(DataType.LONG, five, 5);
    }

    @ParameterizedTest
    @MethodSource("configs")
    public void aReplayedBandRefusesADeviceWrittenUint64BoundAboveTheSignedRangeSaturated(Nd4jBackend backend) {
        assumeTrue(Nd4j.getExecutioner().getClass().getSimpleName().startsWith("Cuda"), "CUDA-graph replay");
        // 2^64 - 1, written by a device cast: its host copy is stale.
        final INDArray huge = Nd4j.scalar(DataType.LONG, -1L).castTo(DataType.UINT64);
        replayRefusesADeviceWrittenBound(DataType.UINT64, huge, Long.MAX_VALUE);
    }
}
