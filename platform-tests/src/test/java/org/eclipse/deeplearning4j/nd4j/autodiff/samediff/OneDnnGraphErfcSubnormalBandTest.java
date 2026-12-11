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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Which stage of oneDNN Graph's erfc composition loses a subnormal result.
 *
 * <p>k13f's {@code OneDnnGraphKernelExprLaneParityTest#admissionDecidedRowMatchesNativeEitherWay} ERFC cell failed at
 * iteration 1, element 370: x = (float) 10^(586/1009 * 12 - 6), about 9.318. Native erfcf returns 1.2023e-39 there,
 * a subnormal, and the lane returned +0. A subnormal result is held to native's bits, not to the ULP bound.
 *
 * <p>The float32 erfc tail is {@code exp(-z*z - 0.5625) * exp((z - x)(z + x) + R/S) / x}
 * (KernelExprMath.cpp's erfTail). At this x the first exp is about exp(-87.29), which is 1.24e-38: a normal result
 * inside the band the lane's EXP tail covers (kexprExpLeaf: below -125 ln 2 and above ln FLT_MIN). The product of the
 * two exps, about 1.1e-38, is subnormal, and the quotient is about 1.2e-39.
 *
 * <p>Each {@link Stage} runs one op under strict ONEDNN against the eager native reference (DSP off, helpers off):
 * <ul>
 *   <li>ERFC over x across erfc's subnormal-output band, element 370's x included;</li>
 *   <li>EXP across the EXP tail's band and below it;</li>
 *   <li>MULTIPLY with normal operands and subnormal products;</li>
 *   <li>DIVIDE with subnormal dividends and normal divisors.</li>
 * </ul>
 * The stage that fails names the op that flushes.
 *
 * <p>Select it with {@code -Dtest=OneDnnGraphErfcSubnormalBandTest#*} on {@code -Dbackend.artifactId=nd4j-native}.
 */
class OneDnnGraphErfcSubnormalBandTest {

    /** The x of k13f's failing element: OneDnnGraphKernelExprLaneParityTest#floatOperand's case-1 sweep at step 586. */
    private static final float SWEEP_ELEMENT_370 = (float) Math.pow(10.0, 586 / 1009.0 * 12.0 - 6.0);

    enum Stage {
        /** erfc's subnormal-output band: erfcf(x) is below FLT_MIN from about 9.19 and reaches 0 near 10.05. */
        ERFC("erfc", new float[] {9.1f, 9.2f, 9.25f, SWEEP_ELEMENT_370, 9.4f, 9.6f, 9.8f, 10.0f}, null),
        /** -125 ln 2 is -86.64 and ln FLT_MIN is -87.34; the tail rescales every exponent below -86.64. */
        EXP("exp", new float[] {-86.5f, -86.7f, -87.0f, -87.285f, -87.33f, -87.4f, -88.0f, -95.0f, -103.0f}, null),
        /** Normal operands whose product is subnormal: erfc's exp(-z*z - 0.5625) * exp(...) at this band. */
        MULTIPLY("multiply", new float[] {1.24e-38f, 1.2e-38f, 1.18e-38f, 1.3e-38f, Float.MIN_NORMAL, 2.0e-38f},
                new float[] {0.9f, 0.88f, 0.95f, 0.5f, 0.75f, 0.25f}),
        /** Subnormal dividends over a normal divisor: the tail's final division by x. */
        DIVIDE("divide", new float[] {1.1e-38f, 1.0e-38f, 1.15e-38f, 9.0e-39f, 5.0e-39f, 1.12e-38f},
                new float[] {SWEEP_ELEMENT_370, 9.6f, 9.2f, 10.0f, 9.4f, 9.318f});

        final String row;
        final float[] x;
        final float[] y;

        Stage(String row, float[] x, float[] y) {
            this.row = row;
            this.x = x;
            this.y = y;
        }

        SDVariable build(SameDiff sd) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, this.x.length);
            switch (this) {
                case ERFC: return sd.math().erfc("out", x);
                case EXP: return sd.math().exp("out", x);
                case MULTIPLY: return x.mul("out", sd.placeHolder("y", DataType.FLOAT, this.y.length));
                default: return x.div("out", sd.placeHolder("y", DataType.FLOAT, this.y.length));
            }
        }

        Map<String, INDArray> feed() {
            Map<String, INDArray> feed = new HashMap<>();
            feed.put("x", Nd4j.createFromArray(x));
            if (y != null) feed.put("y", Nd4j.createFromArray(y));
            return feed;
        }
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(Stage.class)
    void stageKeepsNativesSubnormalResultUnderStrictOneDnn(Stage stage) {
        LaneUnderTest.ONEDNN_GRAPH.requireRunnable();
        final INDArray expected;
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            Nd4j.getEnvironment().allowHelpers(false);
            stage.build(reference);
            reference.setOutputs("out");
            expected = reference.output(stage.feed(), "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }

        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getEnvironment().allowHelpers(false);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            stage.build(sd);
            sd.setOutputs("out");
            sd.output(stage.feed(), "out");
            final INDArray actual = sd.output(stage.feed(), "out").get("out");
            final String context = "ONEDNN_GRAPH " + stage + " x=" + Arrays.toString(stage.x)
                    + (stage.y == null ? "" : " y=" + Arrays.toString(stage.y));
            if (stage == Stage.MULTIPLY || stage == Stage.DIVIDE) {
                KernelCatalogComparison.assertBitExact(context, expected, actual);
            } else {
                KernelCatalogComparison.assertLaneMatchesNative(LaneUnderTest.ONEDNN_GRAPH, List.of(stage.row), context,
                        expected, actual);
            }
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
