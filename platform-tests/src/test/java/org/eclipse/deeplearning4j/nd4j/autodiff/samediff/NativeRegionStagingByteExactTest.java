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
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0159: {@code graph/NativeRegionStaging.h}'s {@code isDenseCOrderOperand} /
 * {@code makeDenseNativeRegionInput} is the one shared "is this NDArray's buffer already dense
 * C-order, and if not, stage a copy" decision the operand marshaling of the graph-partition
 * backends that host native regions reads ({@code NnapiGraphBackend.cpp}'s and
 * {@code MlxIRBuilder.cpp}'s own copies of the same predicate, and {@code AclGraphBackend.cpp}'s
 * {@code copyAclTensorBytes} dense fast path).
 *
 * <p>oneDNN Graph is a delegation lane (ADR-0184): it hosts no native region, so it stages no copy.
 * {@code OneDnnGraphBackend.cpp} compiles each partition against the exact strides of the real arrays
 * and binds a non-dense view in place. The first test here forces that path from Java, on the one lane
 * that is always present in a CPU/native test run (oneDNN Graph), by feeding a transposed (F-order
 * view, non-dense-C) {@link INDArray} as a placeholder value of an op the lane lists, and checking
 * the compiled result is byte-for-byte identical to the same computation run eagerly over the
 * identical view -- i.e. the partition reads the view's logical values exactly, not just its shape.
 *
 * <p>OpenVINO's {@code ovCopyPhysical}/{@code ovStageInput} staging is a strictly more general,
 * separate mechanism (binds a non-dense array zero-copy at ANY physical order matching its own
 * descending strides, not only dense C -- see ADR-0159) applied at the whole island's I/O
 * boundary rather than only to a native-region operand; the second test here
 * exercises that boundary the same way, through the existing AUTO/OpenVINO-attribution pattern this
 * suite already uses ({@code DspOpenVinoAccuracyTest}), since a single add has no internal
 * approximation for a tolerance check to paper over a staging bug.
 *
 * <p>NNAPI's driver-padding staging and ACL's overlap-safe staging are structurally distinct again
 * (ADR-0159): NNAPI's only exists past Android's NNAPI driver, and ACL's overlap case needs a
 * forwarded in-place input/output alias this suite's tensors never create, so neither has a
 * same-process Java reproduction here; both are covered at the C++ level by the shared predicate
 * fold itself plus the existing {@code assumeTrue}-gated device-qualification tests named in
 * ADR-0159.
 */
class NativeRegionStagingByteExactTest {

    private static boolean nativeOneDnnAvailable() {
        String backendName = Nd4j.getBackend().getClass().getName().toLowerCase();
        return (backendName.contains("cpu") || backendName.contains("native"))
                && Nd4j.getBackend().buildInfo().contains("HAVE_ONEDNN");
    }

    private static boolean isNativeBackend() {
        String backendName = Nd4j.getBackend().getClass().getName().toLowerCase();
        return backendName.contains("cpu") || backendName.contains("native");
    }

    /**
     * Same build-capability probe {@code VendorCentralArtifactEvidenceTest} and
     * {@code OneDnnGraphPartitionCountGateTest} use for their vendor-backend gates: a static
     * {@code HAVE_OPENVINO} fact read from {@link Environment#buildInfoDeclares}, checked before
     * anything compiles. A runtime {@code segmentCompiledBackend} check after compiling cannot
     * stand in for this -- on a build that never had OpenVINO, "did not compile through OpenVINO"
     * and "OpenVINO is unavailable" are indistinguishable, so gating the skip there would also
     * skip over a real regression that stops {@code add(x,y)} from compiling through OpenVINO on
     * a build that does have it.
     */
    private static boolean openVinoAvailable() {
        return isNativeBackend()
                && Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_OPENVINO");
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
                    report.append("\n  [").append(i).append("] expected=").append(e[i])
                            .append(" actual=").append(a[i]);
                }
            }
        }
        if (mismatches > 0) {
            fail(context + ": " + mismatches + "/" + e.length + " elements differ:" + report);
        }
    }

    /**
     * {@code add} is on the oneDNN Graph lane's list (the vendor Add), so a one-op {@code add(x, y)}
     * graph with a transposed view as {@code x} compiles under the strict
     * {@code GraphExecutionMode.ONEDNN} to a partition whose input tensor carries the view's own
     * strides, and the lane stages no copy of it. The plan is run until a call is proven to have
     * executed the compiled partition (the call that warms the plan up runs natively), and that
     * call's output must equal the eager reference bit for bit: an add has no internal
     * approximation, so any difference can only come from the partition reading the view at the
     * wrong offsets.
     */
    @Test
    void oneDnnBindsATransposedViewByItsOwnStrides() {
        assumeTrue(nativeOneDnnAvailable(), "the exact-stride binding targets the native CPU oneDNN build");

        // Build [6,4] dense, then transpose to a logical [4,6] F-order view: non-dense-C by
        // construction (isDenseCOrderOperand must return false for this array).
        INDArray dense = Nd4j.linspace(DataType.FLOAT, -11.5, 1.0, 24).reshape(6, 4);
        INDArray transposedView = dense.transpose();
        assertTrue(transposedView.ordering() != 'c',
                "sanity: transpose() must yield a non-C-ordered view for this test to exercise the strides");
        INDArray y = Nd4j.linspace(DataType.FLOAT, 0.25, 0.25, 24).reshape(4, 6);

        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", transposedView);
        inputs.put("y", y);

        INDArray expected;
        boolean previousDspRef = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            reference.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
            SDVariable x = reference.placeHolder("x", DataType.FLOAT, 4, 6);
            SDVariable yy = reference.placeHolder("y", DataType.FLOAT, 4, 6);
            x.add(yy).rename("out");
            reference.setOutputs("out");
            expected = reference.output(inputs, "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDspRef);
        }

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 6);
            SDVariable yy = sd.placeHolder("y", DataType.FLOAT, 4, 6);
            x.add(yy).rename("out");
            sd.setOutputs("out");

            sd.output(inputs, "out");
            DspHandle handle = sd.dsp();
            INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(inputs, "out").get("out"), "add(transposed-view x, y) on oneDNN Graph");
            assertBitExact("add(transposed-view x, y) via the oneDNN partition's own strides", expected, actual);

            for (int segment = 0; segment < handle.numSegments(); segment++) {
                String backend = handle.segmentCompiledBackend(segment);
                assertTrue(backend != null && backend.contains("OneDNN"),
                        "strict oneDNN plan segment " + segment + " was not owned by OneDNN: " + backend);
                String audit = handle.segmentCompilationAudit(segment);
                assertFalse(audit != null && (audit.contains("\"isNativeHandled\":true")
                                || audit.contains("NativeSlotRegion")),
                        "a delegation lane stages and runs no native region (segment " + segment + "): " + audit);
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * OpenVINO's island-boundary staging ({@code ovStageInput}/{@code ovCopyPhysical}) is exercised
     * the same way DSP+OpenVINO accuracy is already checked elsewhere in this suite
     * ({@code DspOpenVinoAccuracyTest}, {@code VendorCentralArtifactEvidenceTest}): skip only on the
     * static {@link #openVinoAvailable()} build-capability probe, checked before anything compiles;
     * once that probe passes, AUTO mode, compare against an eager reference, and assert (not assume)
     * that the segment actually compiled through OpenVINO rather than falling back -- a build-time
     * skip and a compile-time regression must never collapse into the same outcome. A plain add has
     * no internal numeric approximation, so any divergence here is a staging bug, not compute noise.
     */
    @Test
    void openVinoIslandStagingMatchesEagerForTransposedInput() {
        assumeTrue(openVinoAvailable(), "OpenVINO island staging requires a native build with HAVE_OPENVINO");

        INDArray dense = Nd4j.linspace(DataType.FLOAT, -5.5, 0.5, 24).reshape(6, 4);
        INDArray transposedView = dense.transpose();
        INDArray y = Nd4j.linspace(DataType.FLOAT, 0.25, 0.25, 24).reshape(4, 6);

        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", transposedView);
        inputs.put("y", y);

        INDArray expected;
        boolean previousDspRef = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            reference.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
            SDVariable x = reference.placeHolder("x", DataType.FLOAT, 4, 6);
            SDVariable yy = reference.placeHolder("y", DataType.FLOAT, 4, 6);
            x.add(yy).rename("out");
            reference.setOutputs("out");
            expected = reference.output(inputs, "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDspRef);
        }

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            InferenceSession.setDynamicShapePlanEnabled(true);
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 6);
            SDVariable yy = sd.placeHolder("y", DataType.FLOAT, 4, 6);
            x.add(yy).rename("out");
            sd.setOutputs("out");

            INDArray actual = null;
            for (int i = 0; i < 3; i++) {
                actual = sd.output(inputs, "out").get("out");
            }
            assertBitExact("add(transposed-view x, y) via OpenVINO island staging", expected, actual);

            String backend = sd.dsp() != null ? sd.dsp().segmentCompiledBackend(0) : null;
            assertTrue(backend != null && backend.contains("OpenVINO"),
                    "add(x,y) did not compile through OpenVINO on a build that declares HAVE_OPENVINO "
                            + "(compiled backend: " + backend + ") -- the island staging path was not exercised");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
