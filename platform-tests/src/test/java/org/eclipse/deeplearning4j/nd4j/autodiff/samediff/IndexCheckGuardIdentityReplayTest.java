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
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.shape.Gather;
import org.nd4j.linalg.api.ops.impl.shape.GatherNd;
import org.nd4j.linalg.factory.Nd4j;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Isolates {@link IndexCheckGuardLaneParityTest}'s DEVICE_PRODUCED replay case: the gather's index
 * operand is {@code identity(indicesRaw)}, so a fresh index value reaches the gather only through
 * the identity's output slot. With CPU-MLIR selected for the plan after the first call, a bad value
 * fed once the plan has frozen must still fail closed with native's checkIndices message. The
 * {@code throughIdentity=false} control feeds the placeholder to the gather directly. Both use the
 * parity test's call sequence: one good feed reused for four calls, then a fresh bad feed.
 */
@Slf4j
class IndexCheckGuardIdentityReplayTest {

    private static final long ROWS = 6, COLS = 4;
    private static final int[] GOOD_IDX = {0, 2, 5};
    private static final int[] BAD_IDX = {0, 7, 9};
    private static final int GOOD_RUNS = 4;

    static Stream<Arguments> cases() {
        return Stream.of(
                Arguments.of("gather", false), Arguments.of("gather", true),
                Arguments.of("gather_nd", false), Arguments.of("gather_nd", true));
    }

    @ParameterizedTest(name = "{0} throughIdentity={1}")
    @MethodSource("cases")
    void replayRevalidatesFreshIndices(String opName, boolean throughIdentity) {
        LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        lane.requireRunnable();
        boolean nd = opName.equals("gather_nd");
        long[] indexShape = nd ? new long[]{GOOD_IDX.length, 1} : new long[]{GOOD_IDX.length};
        String feedName = throughIdentity ? "indicesRaw" : "indices";
        String context = opName + " throughIdentity=" + throughIdentity;
        String expectedMessage = opName.toUpperCase(Locale.ROOT) + " OP: please check elements of indices-array, "
                + "total number of wrong elements is 2!";

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        LaneUnderTest.LanePin pin = null;
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.ALL)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            SDVariable fed = sd.placeHolder(feedName, DataType.INT32, indexShape);
            SDVariable indices = throughIdentity ? sd.identity("indices", fed) : fed;
            SDVariable input = sd.placeHolder("input", DataType.FLOAT, ROWS, COLS);
            DynamicCustomOp op = nd ? new GatherNd(sd, input, indices) : new Gather(sd, input, indices, 0, false);
            op.addBArgument(true);
            sd.updateVariableNameAndReference(op.outputVariable(), "out");
            sd.setGraphExecutionMode(lane.mode);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
            // Pinned before the first, compiling call: when throughIdentity=false (external placeholder indices),
            // pinForVerdict holds the admitted op EXCLUSIVE to the lane; when throughIdentity=true (in-plan indices),
            // ADR-0145 case (iii) intentionally declines the gather on CPU_MLIR so native validates fresh indices on
            // every replay call, which requires a PREFERRED pin (lane, then native).
            pin = throughIdentity
                    ? lane.preferredPin(sd, context)
                    : lane.pinForVerdict(sd, opName, DataType.FLOAT, context);

            Map<String, INDArray> goodFeed = feed(feedName, indexShape, GOOD_IDX);
            for (int run = 0; run < GOOD_RUNS; run++) {
                try {
                    sd.output(goodFeed, "out");
                } catch (RuntimeException failure) {
                    throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey(opName), context);
                }
                if (run == 0) {
                    List<String> declines = lane.selectForPlan(sd.dsp(), context);
                    if (throughIdentity) {
                        assertTrue(declines.stream().anyMatch(d -> d.contains("ADR-0145 case (iii)")),
                                context + ": expected ADR-0145 case (iii) decline on in-plan indices, got " + declines);
                        log.info("{}: lane declined in-plan indices as required: {}", context, declines);
                    } else {
                        String declineCause = lane.declineRoutingCause(opName, DataType.FLOAT, declines, context);
                        log.info("{}: lane decline after the first call: {}", context, declineCause);
                    }
                }
            }
            DspHandle handle = sd.dsp();
            log.info("{}: before the bad feed: {}", context, planReport(handle));

            Map<String, INDArray> badFeed = feed(feedName, indexShape, BAD_IDX);
            Throwable thrown = assertThrows(Throwable.class, () -> sd.output(badFeed, "out"),
                    () -> context + ": replay with a newly-bad index value must fail closed, not silently write; "
                            + planReport(handle) + "\n" + DspDiagnostics.getJsonReport());
            StringBuilder text = new StringBuilder();
            for (Throwable cur = thrown; cur != null; cur = cur.getCause()) {
                if (cur.getMessage() != null) text.append(cur.getMessage()).append('\n');
            }
            assertTrue(text.toString().contains(expectedMessage),
                    context + ": the replay failure is not native's checkIndices message:\n" + text);
        } finally {
            if (pin != null) pin.close();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static Map<String, INDArray> feed(String indexName, long[] indexShape, int[] index) {
        Map<String, INDArray> feed = new LinkedHashMap<>();
        feed.put(indexName, Nd4j.createFromArray(index).castTo(DataType.INT32).reshape(indexShape));
        double[] values = new double[(int) (ROWS * COLS)];
        for (int i = 0; i < values.length; i++) values[i] = 1.0 + 0.25 * i;
        feed.put("input", Nd4j.createFromArray(values).castTo(DataType.FLOAT).reshape(ROWS, COLS));
        return feed;
    }

    private static String planReport(DspHandle handle) {
        StringBuilder sb = new StringBuilder("phase=").append(handle.planPhase())
                .append(" frozenExecCount=").append(handle.frozenExecCount())
                .append(" segments=").append(handle.numSegments());
        for (int i = 0; i < handle.numSegments(); i++) {
            sb.append("\n  segment ").append(i).append(" backend=").append(handle.segmentCompiledBackend(i))
                    .append(" audit=").append(handle.segmentCompilationAudit(i));
        }
        return sb.toString();
    }
}
