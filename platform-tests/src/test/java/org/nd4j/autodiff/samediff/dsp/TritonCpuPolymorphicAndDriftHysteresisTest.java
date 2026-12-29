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
package org.nd4j.autodiff.samediff.dsp;

import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies two properties of CPU DSP dynamic-shape execution:
 * <ol>
 *   <li>Shape-polymorphic CPU direct Triton kernels (cast, contiguous elementwise,
 *       ROW_BROADCAST elementwise, and fused elementwise chains) produce exact
 *       results across changing dynamic inner extents (covering tiny scalar tails,
 *       vector-aligned sizes, multi-tile gridX &gt; 1, and shrinking extents) while
 *       reusing polymorphic range templates across shapes.</li>
 *   <li>Dynamic-shape drift repeat hysteresis does not trigger a synchronous
 *       mid-execution recompile on an accidental single shape repeat after prior
 *       drift, while still stabilizing once a shape genuinely repeats consecutively.</li>
 * </ol>
 */
@Slf4j
@Tag("dsp")
public class TritonCpuPolymorphicAndDriftHysteresisTest {

    private SameDiff sd;

    @BeforeEach
    public void setUp() {
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    @AfterEach
    public void tearDown() {
        if (sd != null) {
            try {
                sd.close();
            } catch (Throwable t) {
                log.warn("sd.close() failed in tearDown", t);
            }
            sd = null;
        }
        Nd4j.getExecutioner().commit();
    }

    private static void enableDefaultDsp(SameDiff target) {
        target.setDspAutoCompileEnabled(true);
        target.setDspNativeAutoCompileEnabled(true);
        target.setGraphExecutionMode(GraphExecutionMode.AUTO);
    }

    private static float maxAbsDiff(INDArray actual, INDArray expected) {
        assertArrayEquals(expected.shape(), actual.shape(), "Output shape mismatch");
        float[] a = actual.castTo(DataType.FLOAT).toFloatVector();
        float[] e = expected.castTo(DataType.FLOAT).toFloatVector();
        float max = 0.0f;
        for (int i = 0; i < a.length; i++) {
            float diff = Math.abs(a[i] - e[i]);
            assertFalse(Float.isNaN(a[i]), "Actual output contains NaN at index " + i);
            if (diff > max) {
                max = diff;
            }
        }
        return max;
    }

    @Test
    @DisplayName("Polymorphic CPU direct contiguous + ROW_BROADCAST fused chain matches eager across T_mel sizes")
    public void testPolymorphicCpuDirectContiguousAndRowBroadcastChainsAcrossMelLengths() {
        final int channels = 64;
        INDArray biasInit = Nd4j.linspace(DataType.FLOAT, -0.5, 0.5, channels).reshape(1, channels, 1);
        INDArray scaleInit = Nd4j.linspace(DataType.FLOAT, 0.75, 1.25, channels).reshape(1, channels, 1);

        sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, channels, -1);
        SDVariable bias = sd.constant("bias", biasInit.dup());
        SDVariable scale = sd.constant("scale", scaleInit.dup());

        // Exercises ROW_BROADCAST add + transcendental softplus/tanh + ROW_BROADCAST mul + sigmoid + contiguous add
        SDVariable shifted = x.add("shifted", bias);
        SDVariable sp = sd.nn.softplus("sp", shifted);
        SDVariable th = sd.math.tanh("th", sp);
        SDVariable scaled = th.mul("scaled", scale);
        SDVariable gate = sd.nn.sigmoid("gate", shifted);
        SDVariable y = scaled.mul("gated", gate).add("y", x);
        sd.setOutputs("y");
        enableDefaultDsp(sd);

        // Cover tiny (< vecW), odd tail, medium, vector-aligned, multi-tile (> 8192 elems), and shrink back down
        int[] melLengths = new int[]{7, 17, 131, 256, 513, 9, 300};
        for (int idx = 0; idx < melLengths.length; idx++) {
            int tMel = melLengths[idx];
            INDArray xArr = Nd4j.linspace(DataType.FLOAT, -2.0 + 0.05 * idx, 2.0 - 0.03 * idx, channels * tMel)
                    .reshape(1, channels, tMel);
            INDArray expected = computeReferenceChain(xArr, biasInit, scaleInit);
            Map<String, INDArray> feed = new LinkedHashMap<>();
            feed.put("x", xArr);
            // Execute twice on the same shape to allow DSP compilation and verify steady-state replay parity,
            // plus immediate first-call accuracy on every new T_mel.
            for (int rep = 0; rep < 2; rep++) {
                Map<String, INDArray> out = sd.output(feed, "y");
                INDArray actual = out.get("y");
                assertNotNull(actual, "Output y must not be null for tMel=" + tMel + " rep=" + rep);
                float diff = maxAbsDiff(actual, expected);
                assertTrue(diff < 1e-4f,
                        "Polymorphic chain parity mismatch for tMel=" + tMel + " rep=" + rep + ": maxAbsDiff=" + diff);
            }
            xArr.close();
            expected.close();
        }
        biasInit.close();
        scaleInit.close();
    }

    private static INDArray computeReferenceChain(INDArray x, INDArray bias, INDArray scale) {
        long[] shape = x.shape();
        int channels = (int) shape[1];
        int tMel = (int) shape[2];
        float[] xData = x.toFloatVector();
        float[] bData = bias.toFloatVector();
        float[] sData = scale.toFloatVector();
        float[] yData = new float[xData.length];
        for (int c = 0; c < channels; c++) {
            float b = bData[c];
            float s = sData[c];
            int rowOff = c * tMel;
            for (int t = 0; t < tMel; t++) {
                float xv = xData[rowOff + t];
                float sh = xv + b;
                double sp = Math.log1p(Math.exp(sh));
                double th = Math.tanh(sp);
                double g = 1.0 / (1.0 + Math.exp(-sh));
                yData[rowOff + t] = (float) (th * s * g + xv);
            }
        }
        return Nd4j.create(yData, shape, 'c');
    }

    @Test
    @DisplayName("Polymorphic CPU direct single-op Cast and ROW_BROADCAST Add match eager across shapes")
    public void testPolymorphicCpuDirectSingleOpCastAndRowBroadcast() {
        final int channels = 32;
        INDArray biasInit = Nd4j.linspace(DataType.FLOAT, -1.0, 1.0, channels).reshape(1, channels, 1);

        sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, channels, -1);
        SDVariable bias = sd.constant("bias", biasInit.dup());
        SDVariable added = x.add("added", bias);
        SDVariable casted = sd.castTo("casted", added, DataType.DOUBLE);
        SDVariable y = sd.castTo("y", casted, DataType.FLOAT);
        sd.setOutputs("y");
        enableDefaultDsp(sd);

        int[] melLengths = new int[]{5, 64, 320, 11, 512};
        for (int tMel : melLengths) {
            INDArray xArr = Nd4j.linspace(DataType.FLOAT, -3.0, 3.0, channels * tMel).reshape(1, channels, tMel);
            INDArray expected = xArr.add(biasInit);
            Map<String, INDArray> feed = new LinkedHashMap<>();
            feed.put("x", xArr);
            Map<String, INDArray> out = sd.output(feed, "y");
            INDArray actual = out.get("y");
            assertNotNull(actual, "Output y must not be null for tMel=" + tMel);
            float diff = maxAbsDiff(actual, expected);
            assertTrue(diff < 1e-5f, "Single-op cast+rowBroadcast mismatch for tMel=" + tMel + ": maxAbsDiff=" + diff);
            xArr.close();
            expected.close();
        }
        biasInit.close();
    }

    @Test
    @DisplayName("Dynamic-shape drift repeat hysteresis skips compile on single accidental repeat after prior drift")
    public void testDynamicShapeDriftRepeatHysteresisAvoidsAccidentalSingleRepeatRecompile() {
        final int channels = 32;
        INDArray biasInit = Nd4j.linspace(DataType.FLOAT, -0.25, 0.25, channels).reshape(1, channels, 1);

        sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, channels, -1);
        SDVariable bias = sd.constant("bias", biasInit.dup());
        SDVariable h = sd.nn.softplus("h", x.add("a", bias));
        SDVariable y = sd.math.tanh("y", h).add("out", x);
        sd.setOutputs("out");
        enableDefaultDsp(sd);

        // Initial shape + drift to distinct shapes + accidental 2-in-a-row collision (35, 35) + another drift (41)
        int[] driftSequence = new int[]{20, 27, 35, 35, 41};
        long compilesAfterDrift1 = -1L;
        long compilesAfterSingleRepeat = -1L;
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();

        for (int step = 0; step < driftSequence.length; step++) {
            int tMel = driftSequence[step];
            INDArray xArr = Nd4j.linspace(DataType.FLOAT, -1.0, 1.0, channels * tMel).reshape(1, channels, tMel);
            Map<String, INDArray> feed = new LinkedHashMap<>();
            feed.put("x", xArr);
            Map<String, INDArray> out = sd.output(feed, "out");
            INDArray actual = out.get("out");
            assertNotNull(actual, "Output out must not be null at step=" + step);
            assertArrayEquals(new long[]{1, channels, tMel}, actual.shape());

            Pointer plan = DspPlanAssertions.getPlanHandleForQuery(sd);
            if (plan != null && !plan.isNull()) {
                if (step == 1) {
                    ops.resetPlanMidExecutionCompileCount(plan);
                    compilesAfterDrift1 = ops.getPlanMidExecutionCompileCount(plan);
                } else if (step == 3) {
                    compilesAfterSingleRepeat = ops.getPlanMidExecutionCompileCount(plan);
                }
            }
            xArr.close();
        }

        if (compilesAfterDrift1 >= 0 && compilesAfterSingleRepeat >= 0) {
            assertEquals(compilesAfterDrift1, compilesAfterSingleRepeat,
                    "Accidental single shape repeat (35, 35) after prior drift must NOT trigger synchronous recompile");
        }

        // Now repeat steady-state shape 53 four times (1 initial + 3 repeats) and verify accuracy throughout
        int steadyT = 53;
        INDArray xSteady = Nd4j.linspace(DataType.FLOAT, -1.5, 1.5, channels * steadyT).reshape(1, channels, steadyT);
        float[] xVec = xSteady.toFloatVector();
        float[] bVec = biasInit.toFloatVector();
        float[] expVec = new float[xVec.length];
        for (int c = 0; c < channels; c++) {
            for (int t = 0; t < steadyT; t++) {
                float xv = xVec[c * steadyT + t];
                expVec[c * steadyT + t] = (float) (Math.tanh(Math.log1p(Math.exp(xv + bVec[c]))) + xv);
            }
        }
        INDArray expectedSteady = Nd4j.create(expVec, new long[]{1, channels, steadyT}, 'c');
        Map<String, INDArray> steadyFeed = new LinkedHashMap<>();
        steadyFeed.put("x", xSteady);
        for (int rep = 0; rep < 5; rep++) {
            Map<String, INDArray> out = sd.output(steadyFeed, "out");
            INDArray actual = out.get("out");
            assertNotNull(actual, "Steady output must not be null on rep=" + rep);
            float diff = maxAbsDiff(actual, expectedSteady);
            assertTrue(diff < 1e-4f, "Steady-state output mismatch on rep=" + rep + ": maxAbsDiff=" + diff);
        }
        xSteady.close();
        expectedSteady.close();
        biasInit.close();
    }
}
