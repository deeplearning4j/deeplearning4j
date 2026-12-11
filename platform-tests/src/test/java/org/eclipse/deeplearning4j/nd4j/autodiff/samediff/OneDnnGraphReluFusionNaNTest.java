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

import java.util.HashMap;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2D.Pooling2DType;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0159 B7: {@code OneDnnGraphKernelExprLane.cpp} folds {@code relu}'s
 * {@code select(x &lt; threshold, threshold, x)} body to a single oneDNN Graph {@code Maximum} node
 * with threshold first, data second -- the operand order the compile-time ordered-pick contract
 * ({@code kOneDnnOrderedPick}: x86-64's vmaxps returns its second source on a NaN and on a tie) makes
 * bit-exact against native over NaN/+-0/+-Inf/denormals; the reversed order "clobbers NaN with the
 * threshold". The fold is registered only where that contract is a slot rule, so a target where it
 * would not hold (aarch64 FMAX/FMAXNM do not share x64 vmaxps's NaN propagation) runs relu as its
 * select over CMP_LT, carried by the exact comparison builder, instead of emitting a Maximum node that
 * would silently disagree with native on NaN inputs. This build is x64, so relu folds to Maximum
 * here, and the lane keeps it from ever being fused as a post-op of an in-island producer:
 * the produced value would then bind to the Maximum's accumulator slot, where a NaN resolves to the
 * threshold. {@code OneDnnGraphBackend.cpp} opens a new graph island at the relu, so the pooled
 * value is a partition input and the relu compiles to a partition of its own. What this test proves
 * is the invariant the contract and the island split exist to guarantee: relu immediately after a
 * NaN-producing op (maxpool2d, whose window-seed composition can itself emit NaN) is bit-exact
 * against native -- the one thing that must never happen is a silently wrong NaN value from an
 * unsafe fusion.
 */
class OneDnnGraphReluFusionNaNTest {

    private static boolean nativeOneDnnAvailable() {
        String backendName = Nd4j.getBackend().getClass().getName().toLowerCase();
        return (backendName.contains("cpu") || backendName.contains("native"))
                && Nd4j.getBackend().buildInfo().contains("HAVE_ONEDNN");
    }

    /** batch=1, channels=2, 6x6 spatial, NCHW, with NaN/+-Infinity so maxpool2d's own seed-pick
     * composition can propagate a NaN into relu's input -- the exact case the ordered-pick contract guards. */
    private static INDArray maxPoolReluInput() {
        int n = 1 * 2 * 6 * 6;
        float[] values = new float[n];
        for (int i = 0; i < n; i++) {
            values[i] = (float) (((i * 11 + 5) % 19) - 9);
        }
        values[0] = Float.NaN;
        values[3] = -0.0f;
        values[9] = Float.POSITIVE_INFINITY;
        values[18] = Float.NEGATIVE_INFINITY;
        values[27] = Float.NaN;
        values[33] = 0.0f;
        return Nd4j.createFromArray(values).reshape(1, 2, 6, 6).castTo(DataType.FLOAT);
    }

    private static void buildMaxPoolReluGraph(SameDiff sd, double threshold) {
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 2, 6, 6);
        Pooling2DConfig cfg = Pooling2DConfig.builder()
                .kH(2).kW(2).sH(2).sW(2).pH(0).pW(0).dH(1).dW(1)
                .type(Pooling2DType.AVG)
                .paddingMode(PaddingMode.VALID)
                .isNHWC(false)
                .build();
        SDVariable pooled = sd.cnn().avgPooling2d("pooled", x, cfg);
        sd.nn().relu(pooled, threshold).rename("out");
        sd.setOutputs("out");
    }

    private static Map<String, INDArray> input(INDArray x) {
        Map<String, INDArray> placeholders = new HashMap<>();
        placeholders.put("x", x);
        return placeholders;
    }

    private static void assertBitExact(String context, INDArray expected, INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        float[] e = expected.dup().data().asFloat();
        float[] a = actual.dup().data().asFloat();
        StringBuilder report = new StringBuilder();
        int mismatches = 0;
        for (int i = 0; i < e.length; i++) {
            if (Float.floatToIntBits(e[i]) != Float.floatToIntBits(a[i])) {
                if (mismatches++ < 8) {
                    report.append("\n  [").append(i).append("] native=").append(e[i])
                            .append(" oneDNN-graph=").append(a[i]);
                }
            }
        }
        if (mismatches > 0) {
            fail(context + ": " + mismatches + "/" + e.length + " elements differ:" + report);
        }
    }

    /**
     * maxpool2d -> relu(threshold=0) under strict {@code GraphExecutionMode.ONEDNN}, against a
     * SLOT_BY_SLOT native reference, over an input engineered so maxpool2d's own NaN/+-0 seed-pick
     * composition feeds relu a NaN. relu's Maximum compiles to its own oneDNN Graph partition (the lane opens a
     * new island at it), never as a post-op of the pooling partition, and the result must be bit-exact. No
     * audit entry of the plan may be native-handled: the lane supplies no native region.
     */
    @Test
    void maxPoolThenReluIsBitExactWithNaNPropagatedFromPooling() {
        assumeTrue(nativeOneDnnAvailable(), "oneDNN Graph relu/maxpool fusion targets the native CPU oneDNN build");

        INDArray x = maxPoolReluInput();
        INDArray expected;
        boolean previousDspRef = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            reference.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
            buildMaxPoolReluGraph(reference, 0.0);
            expected = reference.output(input(x), "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDspRef);
        }

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            buildMaxPoolReluGraph(sd, 0.0);

            INDArray actual = sd.output(input(x), "out").get("out");
            assertBitExact("maxpool2d+relu with NaN propagated from pooling", expected, actual);

            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled(), "strict oneDNN plan was not compiled for maxpool2d+relu");
            for (int i = 0; i < handle.numSegments(); i++) {
                String audit = handle.segmentCompilationAudit(i);
                assertTrue(audit == null || (!audit.contains("\"isNativeHandled\":true")
                                && !audit.contains("NativeSlotRegion") && !audit.contains("\"wasCompiled\":false")),
                        "a delegation lane compiles every slot it admits and supplies no native region "
                                + "(segment " + i + "): " + audit);
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * Same chain at a nonzero threshold (2.5), so relu's Maximum idiom composes with a non-trivial
     * literal rather than the degenerate threshold=0 case: the idiom folds any threshold, not just zero.
     */
    @Test
    void maxPoolThenReluIsBitExactAtNonZeroThreshold() {
        assumeTrue(nativeOneDnnAvailable(), "oneDNN Graph relu/maxpool fusion targets the native CPU oneDNN build");

        INDArray x = maxPoolReluInput();
        final double threshold = 2.5;
        INDArray expected;
        boolean previousDspRef = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            reference.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
            buildMaxPoolReluGraph(reference, threshold);
            expected = reference.output(input(x), "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDspRef);
        }

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            buildMaxPoolReluGraph(sd, threshold);

            INDArray actual = sd.output(input(x), "out").get("out");
            assertBitExact("maxpool2d+relu(threshold=2.5) with NaN propagated from pooling", expected, actual);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
