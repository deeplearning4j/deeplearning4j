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
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0201 Decision 4.2 (DWU-1.3): a vendor fusion that binds an ordered pick must return native's operand on a NaN
 * and on a +0/-0 tie. Native {@code maximum}/{@code minimum} are sd_max/sd_min, {@code a > b ? a : b}: the SECOND
 * operand wins a NaN in either operand and a tie (FusionHazards.h exprOpOrderedPick). oneDNN Graph's Maximum/Minimum
 * returns its second source on both ({@code kOneDnnOrderedPick}), so the anchored binding is exact, but fusing the
 * pick as a post-op of an in-partition producer makes that producer the first source (the accumulator) and flips the
 * winner whenever the producer is native's second operand. The lane must then emit the anchored (unfused) binding --
 * a lowering rule on the same lane, never a decline and never a native region.
 *
 * <p>The producer here is {@code p = a + b} with {@code b = -0.0} everywhere, so {@code p} carries {@code a}'s exact
 * value, NaN and both signed zeros included (x + (-0) == x bit for bit). Every pick is checked in both operand orders
 * ({@code max(p, y)} puts the producer first, {@code max(y, p)} second) against a SLOT_BY_SLOT native reference, bit
 * for bit.
 */
class OneDnnGraphFusedPickNaNTieTest {

    private static final String[] OUTPUTS = {"maxPY", "maxYP", "minPY", "minYP"};

    private static boolean nativeOneDnnAvailable() {
        String backendName = Nd4j.getBackend().getClass().getName().toLowerCase();
        return (backendName.contains("cpu") || backendName.contains("native"))
                && Nd4j.getBackend().buildInfo().contains("HAVE_ONEDNN");
    }

    /** Column by column: NaN vs finite, finite vs NaN, +0 vs -0, -0 vs +0, NaN vs NaN, equal values, infinities. */
    private static Map<String, INDArray> inputs() {
        float nan = Float.NaN;
        float inf = Float.POSITIVE_INFINITY;
        float[] a = {nan, 1f, 0.0f, -0.0f, 2f, nan, -0.0f, 0.0f, 3f, -3f, -inf, inf};
        float[] y = {1f, nan, -0.0f, 0.0f, nan, nan, -0.0f, 0.0f, 3f, -inf, inf, -inf};
        float[] b = new float[a.length];
        for (int i = 0; i < b.length; i++) b[i] = -0.0f;
        Map<String, INDArray> placeholders = new HashMap<>();
        placeholders.put("a", Nd4j.createFromArray(a).reshape(2, 6).castTo(DataType.FLOAT));
        placeholders.put("b", Nd4j.createFromArray(b).reshape(2, 6).castTo(DataType.FLOAT));
        placeholders.put("y", Nd4j.createFromArray(y).reshape(2, 6).castTo(DataType.FLOAT));
        return placeholders;
    }

    private static void buildGraph(SameDiff sd) {
        SDVariable a = sd.placeHolder("a", DataType.FLOAT, 2, 6);
        SDVariable b = sd.placeHolder("b", DataType.FLOAT, 2, 6);
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, 2, 6);
        SDVariable p = a.add("p", b);
        sd.math().max("maxPY", p, y);
        sd.math().max("maxYP", y, p);
        sd.math().min("minPY", p, y);
        sd.math().min("minYP", y, p);
        sd.setOutputs(OUTPUTS);
    }

    private static void assertBitExact(String context, INDArray expected, INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        float[] e = expected.dup().data().asFloat();
        float[] a = actual.dup().data().asFloat();
        StringBuilder report = new StringBuilder();
        int mismatches = 0;
        for (int i = 0; i < e.length; i++) {
            if (Float.floatToRawIntBits(e[i]) != Float.floatToRawIntBits(a[i])) {
                if (mismatches++ < 12) {
                    report.append("\n  [").append(i).append("] native=").append(e[i])
                            .append(" (0x").append(Integer.toHexString(Float.floatToRawIntBits(e[i])))
                            .append(") oneDNN-graph=").append(a[i])
                            .append(" (0x").append(Integer.toHexString(Float.floatToRawIntBits(a[i]))).append(')');
                }
            }
        }
        if (mismatches > 0) fail(context + ": " + mismatches + "/" + e.length + " elements differ:" + report);
    }

    /**
     * add -> maximum/minimum, both operand orders, under strict {@code GraphExecutionMode.ONEDNN} against a
     * SLOT_BY_SLOT native reference: every pick equals native bit for bit on NaN, the +0/-0 tie and the infinities,
     * and the lane compiles every slot (no native region).
     */
    @Test
    void fusedMaxMinAfterInIslandProducerIsBitExactOnNaNAndSignedZero() {
        assumeTrue(nativeOneDnnAvailable(), "oneDNN Graph pick fusion targets the native CPU oneDNN build");

        Map<String, INDArray> expected = new HashMap<>();
        boolean previousDspRef = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            reference.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
            buildGraph(reference);
            Map<String, INDArray> out = reference.output(inputs(), OUTPUTS);
            for (String name : OUTPUTS) expected.put(name, out.get(name).dup());
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDspRef);
        }

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            buildGraph(sd);

            Map<String, INDArray> actual = sd.output(inputs(), OUTPUTS);
            for (String name : OUTPUTS)
                assertBitExact(name + " (p = a + (-0), producer in island)", expected.get(name), actual.get(name));

            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled(), "strict oneDNN plan was not compiled for add + maximum/minimum");
            for (int i = 0; i < handle.numSegments(); i++) {
                String audit = handle.segmentCompilationAudit(i);
                assertTrue(audit == null || (!audit.contains("\"isNativeHandled\":true")
                                && !audit.contains("NativeSlotRegion") && !audit.contains("\"wasCompiled\":false")),
                        "the pick must stay on the oneDNN Graph lane (anchored binding), never a native region "
                                + "(segment " + i + "): " + audit);
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
