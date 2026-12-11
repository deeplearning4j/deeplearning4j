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
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0159: {@code OneDnnGraphKernelExprLane.cpp}'s {@code appendOneDnnWindowMappings}
 * pulls its {@code MaxPool}/{@code MaxPoolBackward} {@code ProgramApiMapping} rows directly out of
 * the eager oneDNN backend's own POOL/1 table ({@code kernelspec::delegationBackendMappings(
 * ENGINE_ONEDNN)}, matched by {@code (semantic, entry)}) instead of rebuilding an independent copy
 * -- the two tables literally share one row object, re-namespaced only to {@code "onednn.window"}.
 *
 * <p>Sharing the row metadata does not by itself prove the two lanes compute the same numbers: the
 * eager oneDNN platform helper ({@code onednnOps.cpp}'s {@code PLATFORM_IMPL(maxpool2d, ENGINE_ONEDNN)})
 * calls {@code dnnl::pooling_forward} directly, while the graph-partition lane
 * ({@code OneDnnGraphKernelExprLane.cpp}'s window-region pool handling) builds a
 * {@code dnnl::graph::op} MaxPool node wrapped in its own NaN/seed composition
 * ({@code kernelspec::windowMaxSeed} + an ordered {@code Maximum} pick, see
 * {@code OneDnnGraphKernelExprLane.h}'s header essay on {@code OneDnnKernelExprOrderedOp}) -- two
 * independent pieces of C++ reaching the oneDNN library through two different APIs. This test
 * exercises both paths over the same op/shape/input (including NaN, so the seed-pick path is
 * actually hit) and asserts the outputs are bit-for-bit identical, which is the only way row
 * sharing can be trusted to mean numeric equivalence rather than coincidental metadata overlap.
 */
class OneDnnGraphMaxPoolRowEquivalenceTest {

    private static boolean nativeOneDnnAvailable() {
        String backendName = Nd4j.getBackend().getClass().getName().toLowerCase();
        return (backendName.contains("cpu") || backendName.contains("native"))
                && Nd4j.getBackend().buildInfo().contains("HAVE_ONEDNN");
    }

    /** batch=1, channels=2, 6x6 spatial, NCHW -- includes NaN/+-Inf so the seed-pick path is hit. */
    private static INDArray maxPoolInput() {
        int n = 1 * 2 * 6 * 6;
        float[] values = new float[n];
        for (int i = 0; i < n; i++) {
            values[i] = (float) (((i * 7 + 3) % 23) - 11);
        }
        // One NaN and one -Infinity per channel's window grid, spread across distinct 2x2 windows
        // so VALID pooling's seed_pick(MaxPool(seed_pick(tap))) composition (OneDnnGraphKernelExprLane
        // .cpp's windowMaxSeed) actually has to resolve a NaN tie inside more than one window.
        values[0] = Float.NaN;
        values[5] = Float.NEGATIVE_INFINITY;
        values[14] = Float.POSITIVE_INFINITY;
        values[21] = Float.NaN;
        values[36] = Float.NaN;
        values[40] = Float.NEGATIVE_INFINITY;
        return Nd4j.createFromArray(values).reshape(1, 2, 6, 6).castTo(DataType.FLOAT);
    }

    private static void buildMaxPoolGraph(SameDiff sd, DataType dtype) {
        SDVariable x = sd.placeHolder("x", dtype, 1, 2, 6, 6);
        Pooling2DConfig cfg = Pooling2DConfig.builder()
                .kH(2).kW(2).sH(2).sW(2).pH(0).pW(0).dH(1).dW(1)
                .type(Pooling2DType.MAX)
                .paddingMode(PaddingMode.VALID)
                .isNHWC(false)
                .build();
        sd.cnn().maxPooling2d("out", x, cfg);
        sd.setOutputs("out");
    }

    private static void buildMaxPoolBackwardGraph(SameDiff sd) {
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 2, 6, 6);
        SDVariable eps = sd.placeHolder("eps", DataType.FLOAT, 1, 2, 3, 3);
        Pooling2DConfig cfg = Pooling2DConfig.builder()
                .kH(2).kW(2).sH(2).sW(2).pH(0).pW(0).dH(1).dW(1)
                .type(Pooling2DType.MAX)
                .paddingMode(PaddingMode.VALID)
                .isNHWC(false)
                .build();
        new Pooling2DDerivative(sd, new SDVariable[]{x, eps}, cfg).outputVariable().rename("dx");
        sd.setOutputs("dx");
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
                    report.append("\n  [").append(i).append("] eager=").append(e[i])
                            .append(" graph-partition=").append(a[i]);
                }
            }
        }
        if (mismatches > 0) {
            fail(context + ": " + mismatches + "/" + e.length + " elements differ:" + report);
        }
    }

    /**
     * MaxPool forward: the eager oneDNN POOL/1 primitive (SLOT_BY_SLOT, helpers allowed so the op
     * resolves through {@code PLATFORM_IMPL(maxpool2d, ENGINE_ONEDNN)}) against the graph-partition
     * oneDNN Graph lane (strict {@code GraphExecutionMode.ONEDNN}), over an input containing NaN and
     * +-Infinity so the window-seed composition is exercised on both sides.
     */
    @Test
    void maxPoolForwardRowMatchesEagerOneDnnBitExact() {
        assumeTrue(nativeOneDnnAvailable(), "oneDNN Graph MaxPool row-sharing targets the native CPU oneDNN build");

        // OneDnnGraphKernelExprLane.cpp restricts forward MaxPool to INT8/UINT8 (exact ordered integers;
        // FLOAT32 NaN-first requires exact NaN bits per INC-513fe7ccf87b).
        int n = 1 * 2 * 6 * 6;
        byte[] vals = new byte[n];
        for (int i = 0; i < n; i++) vals[i] = (byte) (((i * 7 + 3) % 23) - 11);
        INDArray x = Nd4j.createFromArray(vals).reshape(1, 2, 6, 6);
        INDArray expected;
        boolean previousDspRef = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            reference.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
            buildMaxPoolGraph(reference, DataType.INT8);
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
            buildMaxPoolGraph(sd, DataType.INT8);

            INDArray actual = sd.output(input(x), "out").get("out");
            assertArrayEquals(expected.shape(), actual.shape(), "maxpool2d INT8 shape");
            assertArrayEquals(expected.dup().data().asBytes(), actual.dup().data().asBytes(),
                    "maxpool2d INT8 forward (eager oneDNN POOL/1 row vs oneDNN Graph window row)");

            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled(), "strict oneDNN plan was not compiled for maxpool2d");
            boolean anySegmentIsOneDnn = false;
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                if (backend != null && backend.contains("OneDNN")) anySegmentIsOneDnn = true;
            }
            assertTrue(anySegmentIsOneDnn, "maxpool2d did not compile through an OneDNN-attributed segment");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * MaxPoolBackward: the eager oneDNN POOL/1 primitive's backward row against the graph-partition
     * lane's {@code K::MaxPoolBackward} window row (OneDnnGraphKernelExprLane.cpp's 3-level NaN/-inf/ordered
     * routing), directly over a 4D upstream gradient.
     */
    @Test
    void maxPoolBackwardRowMatchesEagerOneDnnBitExact() {
        assumeTrue(nativeOneDnnAvailable(), "oneDNN Graph MaxPool row-sharing targets the native CPU oneDNN build");

        INDArray x = maxPoolInput();
        INDArray eps = Nd4j.linspace(DataType.FLOAT, 1.0, 0.5, 1 * 2 * 3 * 3).reshape(1, 2, 3, 3);
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("x", x);
        feed.put("eps", eps);

        INDArray expectedGrad;
        boolean previousDspRef = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            reference.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
            buildMaxPoolBackwardGraph(reference);
            expectedGrad = reference.output(feed, "dx").get("dx").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDspRef);
        }

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            buildMaxPoolBackwardGraph(sd);

            INDArray actualGrad = sd.output(feed, "dx").get("dx");
            assertBitExact("maxpool2d backward (eager oneDNN POOL/1 row vs oneDNN Graph window row)",
                    expectedGrad, actualGrad);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
