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

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.controlflow.Select;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Task 309: independent branch oracle for warmup, compiled execution and replay. */
class SelectDeviceLaneRegressionTest {
    private static Stream<Object[]> lanesAndTypes() {
        List<Object[]> cases = new ArrayList<>();
        DataType[] types = {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE,
                DataType.INT, DataType.LONG, DataType.BYTE, DataType.BOOL, DataType.SHORT,
                DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64};
        for (LaneUnderTest lane : LaneUnderTest.values()) {
            if (!lane.available() || lane.coverageEngineName == null) continue;
            for (DataType type : types)
                if (lane.takes("select", type)) cases.add(new Object[]{lane, type});
        }
        assertTrue(!cases.isEmpty(), "No available lane admits select (CENTRAL_TYPED_ADMISSION) at any swept type");
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/{1}/independent-select-309")
    @MethodSource("lanesAndTypes")
    void selectsFromIndependentOracle309(LaneUnderTest lane, DataType type) {
        lane.requireRunnable();
        boolean previous = InferenceSession.isDynamicShapePlanEnabled();
        int previousLevel = Nd4j.getNativeOps().dspDiagGetLevel();
        try (DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.COMPILE
                | DspDiagnostics.FUSION | DspDiagnostics.JIT | DspDiagnostics.BACKEND
                | lane.proofDiagnosticCategories());
             SameDiff sd = SameDiff.create()) {
            DspDiagnostics.setLevel(Math.max(previousLevel, DspDiagnostics.LEVEL_DETAILED));
            InferenceSession.setDynamicShapePlanEnabled(true);
            SDVariable cond = sd.placeHolder("cond", DataType.BOOL, 4, 64);
            SDVariable x = sd.placeHolder("x", type, 4, 64);
            SDVariable y = sd.placeHolder("y", type, 4, 64);
            SDVariable paddedCond = sd.math().and(cond, cond);
            new Select(sd, new SDVariable[]{paddedCond, x, y}).outputVariable().rename("out");
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            try (LaneUnderTest.LanePin pin = lane.pinBeforeFirstCompile(sd, "select309")) {
                for (int it = 0; it < 8; it++) {
                    boolean[] flags = new boolean[256];
                    double[] xv = new double[256], yv = new double[256], want = new double[256];
                    for (int i = 0; i < 256; i++) {
                        flags[i] = (i + it) % 3 == 0;
                        xv[i] = type == DataType.BOOL ? (i % 5 == 0 ? 1 : 0) : 1 + i % 17;
                        yv[i] = type == DataType.BOOL ? (i % 7 == 0 ? 1 : 0) : 33 + i % 19;
                        want[i] = flags[i] ? xv[i] : yv[i];
                    }
                    try (INDArray c = Nd4j.createFromArray(flags).reshape(4, 64);
                         INDArray a = Nd4j.createFromArray(xv).reshape(4, 64).castTo(type);
                         INDArray b = Nd4j.createFromArray(yv).reshape(4, 64).castTo(type)) {
                        Map<String, INDArray> feeds = new HashMap<>();
                        feeds.put("cond", c);
                        feeds.put("x", a);
                        feeds.put("y", b);
                        INDArray actual;
                        try {
                            actual = sd.output(feeds, "out").get("out");
                        } catch (RuntimeException failure) {
                            throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey("select"), "select309");
                        }
                        try (INDArray host = actual.castTo(DataType.DOUBLE).dup('c')) {
                            assertArrayEquals(want, host.data().asDouble(),
                                    lane + "/" + type + " select invocation=" + it);
                        }
                        if (it == 0) assertTrue(lane.selectForPlan(sd.dsp(), "select309").isEmpty());
                    }
                }
            }
            lane.assertEmittedInLane(sd.dsp(), "select", DspDiagnostics.getJsonReport(), "select309");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previous);
        }
    }
}
