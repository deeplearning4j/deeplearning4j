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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * simpo_loss_bp's batch divisor (KernelSpecOpTable.cpp's simpo_loss_bp row): native divides by
 * {@code static_cast<X>(double(chosenLP.lengthOf()))} (helpers/cpu/simpo_loss.cpp) and reads element 0 of
 * gradOut whatever its length. The row states that as a unit-denominator length ratio over input 0, rounded to
 * output 0's storage, and gradOut as FIRST_ELEMENT.
 *
 * <p>HALF, batch 2049, chosen = rejected = 0, beta = 1, gamma = 0, gradOut[0] = 4096: diff = 0, so the sigmoid
 * is exactly 0.5 and dChosen = 4096 / N * 0.5. At native's N = half(2049) = 2048 that is exactly 1.0; a lane that
 * divides by the unrounded 2049 stores 0.99951171875, and one that divides by len(chosen) / len(gradOut) stores
 * something else again for the three-element gradOut. The native oracle is held to +1 / -1 exactly, and every
 * lane to the oracle's raw bits, with each lane's COVERAGE verdict proven.
 */
class SimpoLossBpBatchLengthTest {

    private static final String ROW = "simpo_loss_bp";
    private static final DataType DTYPE = DataType.HALF;
    private static final int BATCH = 2049;
    private static final double GRAD = 4096.0;

    static final class Case {
        final LaneUnderTest lane;
        final int gradLength;

        Case(LaneUnderTest lane, int gradLength) {
            this.lane = lane;
            this.gradLength = gradLength;
        }

        @Override
        public String toString() {
            return lane + "/" + ROW + "/" + DTYPE + "/batch=" + BATCH + "/gradOut[" + gradLength + "]";
        }
    }

    static Stream<Case> cases() {
        List<Case> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values()) {
            cases.add(new Case(lane, 1));
            cases.add(new Case(lane, 3));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void batchDivisorIsChosenLengthRoundedThroughStorage(Case c) {
        c.lane.requireRunnable();
        String verdict = c.lane.coverageVerdict(ROW, DTYPE);
        // The census cell the case is held to names it, so a red says which verdict and cause it held the lane to.
        final String cause = c.lane.coverageCause(ROW, DTYPE);
        final String context = c + " (COVERAGE " + verdict + (cause.isEmpty() ? "" : ": " + cause) + ")";
        Map<String, INDArray> feed = feed(c.gradLength);

        INDArray[] expected;
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        final boolean previousDspRef = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            Nd4j.getEnvironment().allowHelpers(false);
            build(reference, c.gradLength);
            Map<String, INDArray> out = reference.output(feed, "dChosen", "dRejected");
            expected = new INDArray[] {out.get("dChosen").dup(), out.get("dRejected").dup()};
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDspRef);
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
        // Native's own divisor: half(2049) = 2048, so 4096 / 2048 * 0.5 is exactly one.
        assertAll(context + " native dChosen", expected[0], 1.0);
        assertAll(context + " native dRejected", expected[1], -1.0);

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        LaneUnderTest.LanePin pin = null;
        try (DspDiagnostics.Scope diagScope = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.FUSION | DspDiagnostics.JIT
                             | DspDiagnostics.FALLBACK | DspDiagnostics.GRAPH_REPLAY);
             SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();

            build(sd, c.gradLength);
            sd.setGraphExecutionMode(c.lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            final boolean declined = "DECLINE".equals(verdict);
            pin = declined ? c.lane.preferBeforeFirstCompile(sd, ROW, DTYPE, context)
                    : c.lane.pinBeforeFirstCompile(sd, context);
            if (c.lane.declineFailsClosed(ROW, DTYPE)) {
                // The lane's mode lowers every range or fails the plan: a cell the census declines cannot run native
                // under it, so the case holds the plan to that loud failure naming the lane's own decline.
                c.lane.assertDeclineFailsClosed(sd, () -> sd.output(feed, "dChosen", "dRejected"), ROW, DTYPE, ROW,
                        context);
                return;
            }

            List<String> declines = new ArrayList<>();
            for (int it = 0; it < 2; it++) {
                Map<String, INDArray> actual;
                try {
                    actual = sd.output(feed, "dChosen", "dRejected");
                } catch (RuntimeException failure) {
                    throw pin.attributed(failure, null, context + " iteration " + it);
                }
                assertRawBitsEqual(context + " iteration " + it + " dChosen", expected[0], actual.get("dChosen"));
                assertRawBitsEqual(context + " iteration " + it + " dRejected", expected[1], actual.get("dRejected"));
                if (it == 0 && !declined) {
                    declines = c.lane.selectForPlan(sd.dsp(), context);
                    // The call after selectForPlan only warms up and compiles the pinned lane: absorb it so
                    // iteration 1 is a post-override execution.
                    DspPlanCompilation.executeUntilLaneExecuted(sd.dsp(),
                            () -> sd.output(feed, "dChosen", "dRejected"), context + " settle after lane pin");
                }
            }
            c.lane.assertCoverageVerdict(sd.dsp(), ROW, verdict, null, declines, DspDiagnostics.getJsonReport(),
                    c.lane.coverageContext(context + " op " + ROW, ROW, DTYPE, verdict));
        } finally {
            if (pin != null) pin.close();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static Map<String, INDArray> feed(int gradLength) {
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("chosen", Nd4j.zeros(DTYPE, BATCH));
        feed.put("rejected", Nd4j.zeros(DTYPE, BATCH));
        double[] grad = new double[gradLength];
        grad[0] = GRAD;
        // Elements past 0 are never read by native; distinct values make a positional read visible.
        for (int i = 1; i < gradLength; i++) grad[i] = 7.0 * i;
        feed.put("gradOut", Nd4j.createFromArray(grad).castTo(DTYPE));
        return feed;
    }

    private static void build(SameDiff sd, int gradLength) {
        SDVariable chosen = sd.placeHolder("chosen", DTYPE, BATCH);
        SDVariable rejected = sd.placeHolder("rejected", DTYPE, BATCH);
        SDVariable gradOut = sd.placeHolder("gradOut", DTYPE, gradLength);
        // A by-name op carries no Java dtype rule: each gradient has its input's type (the native shape function).
        DynamicCustomOp op = new DynamicCustomOp(ROW, sd, new SDVariable[] {chosen, rejected, gradOut}, false) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                return Arrays.asList(DTYPE, DTYPE);
            }

            @Override
            public int getNumOutputs() {
                return 2;
            }
        };
        // beta = 1, gamma = 0.
        op.addTArgument(1.0, 0.0);
        SDVariable[] outputs = op.outputVariables();
        sd.renameVariable(outputs[0].name(), "dChosen");
        sd.renameVariable(outputs[1].name(), "dRejected");
        sd.setOutputs("dChosen", "dRejected");
    }

    private static void assertAll(String context, INDArray actual, double value) {
        assertEquals(DTYPE, actual.dataType(), context + ": dtype");
        double[] values = actual.castTo(DataType.DOUBLE).dup().data().asDouble();
        assertEquals(BATCH, values.length, context + ": length");
        for (int i = 0; i < values.length; i++)
            assertEquals(value, values[i], 0.0, context + "[" + i + "]");
    }

    private static void assertRawBitsEqual(String context, INDArray expected, INDArray actual) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertEquals(Arrays.toString(expected.shape()), Arrays.toString(actual.shape()), context + ": shape");
        double[] e = expected.castTo(DataType.DOUBLE).dup().data().asDouble();
        double[] a = actual.castTo(DataType.DOUBLE).dup().data().asDouble();
        for (int i = 0; i < e.length; i++)
            assertEquals(Double.doubleToRawLongBits(e[i]), Double.doubleToRawLongBits(a[i]),
                    context + "[" + i + "] expected=" + e[i] + " actual=" + a[i]);
    }
}
