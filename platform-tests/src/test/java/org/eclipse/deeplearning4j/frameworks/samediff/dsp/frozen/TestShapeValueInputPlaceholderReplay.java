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
package org.eclipse.deeplearning4j.frameworks.samediff.dsp.frozen;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TopK;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Per-family "placeholder-control replay" regression tests.
 *
 * <p>Each test below wires an op's shape-controlling input (gather's axis,
 * permute/transpose's permutation, top_k's k) as a PLACEHOLDER, not a
 * constant or iArg — exactly the wiring that {@code setShapeValueInputs(...)}
 * in the corresponding native {@code .cpp} (gather.cpp, permute.cpp,
 * transpose.cpp, top_k.cpp) declares as a shape-value input. The same
 * {@link SameDiff}/DSP plan is then executed twice with two DIFFERENT
 * control values, end-to-end through {@code isExternalShapeControlInput}
 * and {@code computeSegmentShapeKey}:</p>
 *
 * <ul>
 *   <li>The DSP output for each control value must be raw-bit identical to
 *       the helpers-off eager oracle for that same value — not merely
 *       within tolerance, since these ops only move/select data and never
 *       perform floating-point arithmetic, so bit-exact agreement is the
 *       correct bar.</li>
 *   <li>The output SHAPE legitimately differs between the two control
 *       values (by construction below) while the CONTROL INPUT'S OWN shape
 *       stays fixed. A plan keyed on shapes alone (ignoring the control
 *       input's value) would wrongly treat both executions as the same
 *       plan and either throw a lifecycle error or silently return a
 *       stale shape — this is the concrete manifestation of "plan must
 *       re-key, not reuse a stale shape" for these op families.</li>
 * </ul>
 *
 * <p>Run from platform-tests:</p>
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=TestShapeValueInputPlaceholderReplay \
 *       -Dbackend.artifactId=nd4j-native \
 *       2&gt;&amp;1 | tee /tmp/shape-value-input-placeholder-replay.log
 * </pre>
 */
@Slf4j
@NativeTag
@Tag(TagNames.SAMEDIFF)
@DisplayName("DSP shape-value-input placeholder-control replay")
public class TestShapeValueInputPlaceholderReplay {

    private static final int WARMUP_ITERS = 2;
    private static final int FROZEN_ITERS = 3;

    private SameDiff sd;

    @AfterEach
    public void teardown() {
        Nd4j.getEnvironment().allowHelpers(true);
        InferenceSession.setDynamicShapePlanEnabled(true);
        Nd4j.getExecutioner().commit();
        if (sd != null) {
            try {
                sd.close();
            } catch (Exception ignored) {
            }
            sd = null;
        }
    }

    // ── Shared harness ──────────────────────────────────────────────────

    /** Oracle: eager (no DSP), helpers OFF — the "native op" reference. */
    private INDArray runEagerHelpersOff(SameDiff graph, Map<String, INDArray> inputs, String output) {
        boolean prevHelpers = Nd4j.getEnvironment().helpersAllowed();
        boolean prevDsp = InferenceSession.isDynamicShapePlanEnabled();
        try {
            Nd4j.getEnvironment().allowHelpers(false);
            InferenceSession.setDynamicShapePlanEnabled(false);
            graph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
            return graph.output(inputs, output).get(output).dup();
        } finally {
            Nd4j.getEnvironment().allowHelpers(prevHelpers);
            InferenceSession.setDynamicShapePlanEnabled(prevDsp);
        }
    }

    /** DSP AUTO, warmup + frozen iterations on the SAME plan; returns the steady-state output. */
    private INDArray runDspAuto(SameDiff graph, Map<String, INDArray> inputs, String output) {
        Nd4j.getEnvironment().allowHelpers(true);
        InferenceSession.setDynamicShapePlanEnabled(true);
        graph.setDspAutoCompileEnabled(true);
        graph.setDspNativeAutoCompileEnabled(true);
        graph.setGraphExecutionMode(GraphExecutionMode.AUTO);

        INDArray result = null;
        for (int i = 0; i < WARMUP_ITERS + FROZEN_ITERS; i++) {
            result = graph.output(inputs, output).get(output);
        }
        return result.dup();
    }

    /** Raw-bit (not tolerance-based) comparison: exact for integer dtypes, bit-pattern exact
     *  for float/double via {@code floatToRawIntBits}/{@code doubleToRawLongBits}. */
    private static void assertRawBitsEqual(String label, INDArray expected, INDArray actual) {
        assertNotNull(actual, label + ": actual output is null");
        assertTrue(expected.equalShapes(actual),
                label + ": shape mismatch — expected " + Arrays.toString(expected.shape())
                        + " got " + Arrays.toString(actual.shape())
                        + " (a stale/cached plan would reuse the wrong shape here)");

        INDArray expFlat = expected.dup().reshape(-1);
        INDArray actFlat = actual.dup().reshape(-1);
        long n = expFlat.length();
        DataType dt = expected.dataType();
        for (long i = 0; i < n; i++) {
            if (dt == DataType.FLOAT) {
                int e = Float.floatToRawIntBits(expFlat.getFloat(i));
                int a = Float.floatToRawIntBits(actFlat.getFloat(i));
                assertEquals(e, a, label + ": raw bits differ at flat index " + i
                        + " expected=" + expFlat.getFloat(i) + " actual=" + actFlat.getFloat(i));
            } else if (dt == DataType.DOUBLE) {
                long e = Double.doubleToRawLongBits(expFlat.getDouble(i));
                long a = Double.doubleToRawLongBits(actFlat.getDouble(i));
                assertEquals(e, a, label + ": raw bits differ at flat index " + i
                        + " expected=" + expFlat.getDouble(i) + " actual=" + actFlat.getDouble(i));
            } else {
                long e = expFlat.getLong(i);
                long a = actFlat.getLong(i);
                assertEquals(e, a, label + ": value differs at flat index " + i);
            }
        }
    }

    private static Map<String, INDArray> mapOf(Object... kv) {
        Map<String, INDArray> m = new LinkedHashMap<>();
        for (int i = 0; i < kv.length; i += 2) {
            m.put((String) kv[i], (INDArray) kv[i + 1]);
        }
        return m;
    }

    // ── gather(params, indices, axisTensor) ─────────────────────────────

    @Test
    @DisplayName("gather: axis placeholder VALUE changes (0 then 1) — DSP re-keys, raw-bit matches eager helpers-off")
    public void testGatherAxisPlaceholderReplay() {
        sd = SameDiff.create();
        SDVariable params = sd.placeHolder("params", DataType.FLOAT, 5, 4, 3);
        SDVariable indices = sd.placeHolder("indices", DataType.INT32, -1);
        SDVariable axis = sd.placeHolder("axis", DataType.INT32, 1);
        SDVariable out = new DynamicCustomOp("gather", sd, new SDVariable[]{params, indices, axis})
                .outputVariable();
        sd.setOutputs(out.name());

        INDArray paramsVal = Nd4j.rand(DataType.FLOAT, 5, 4, 3);
        Map<String, INDArray> axis0 = mapOf("params", paramsVal, "indices", Nd4j.createFromArray(0, 2),
                "axis", Nd4j.createFromArray(0));
        Map<String, INDArray> axis1 = mapOf("params", paramsVal, "indices", Nd4j.createFromArray(0, 2),
                "axis", Nd4j.createFromArray(1));

        INDArray expected0 = runEagerHelpersOff(sd, axis0, out.name());
        INDArray expected1 = runEagerHelpersOff(sd, axis1, out.name());

        INDArray actual0 = runDspAuto(sd, axis0, out.name());
        INDArray actual1 = runDspAuto(sd, axis1, out.name());

        assertFalse(Arrays.equals(expected0.shape(), expected1.shape()),
                "test construction error: axis=0 and axis=1 must legitimately produce different "
                        + "output shapes here ([2,4,3] vs [5,2,3]), or this isn't exercising re-keying");

        assertRawBitsEqual("gather axis=0", expected0, actual0);
        assertRawBitsEqual("gather axis=1", expected1, actual1);
    }

    // ── permute(x, dimsTensor) ───────────────────────────────────────────

    @Test
    @DisplayName("permute: permutation placeholder VALUE changes — DSP re-keys, raw-bit matches eager helpers-off")
    public void testPermuteDimsPlaceholderReplay() {
        sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 4, 5);
        SDVariable dims = sd.placeHolder("dims", DataType.INT32, -1);
        SDVariable out = sd.permute("out", x, dims);
        sd.setOutputs("out");

        INDArray xVal = Nd4j.rand(DataType.FLOAT, 3, 4, 5);
        Map<String, INDArray> permA = mapOf("x", xVal, "dims", Nd4j.createFromArray(1, 0, 2));
        Map<String, INDArray> permB = mapOf("x", xVal, "dims", Nd4j.createFromArray(2, 0, 1));

        INDArray expectedA = runEagerHelpersOff(sd, permA, "out");
        INDArray expectedB = runEagerHelpersOff(sd, permB, "out");

        INDArray actualA = runDspAuto(sd, permA, "out");
        INDArray actualB = runDspAuto(sd, permB, "out");

        assertFalse(Arrays.equals(expectedA.shape(), expectedB.shape()),
                "test construction error: dims=[1,0,2] and dims=[2,0,1] must legitimately produce "
                        + "different output shapes here ([4,3,5] vs [5,3,4])");

        assertRawBitsEqual("permute dims=[1,0,2]", expectedA, actualA);
        assertRawBitsEqual("permute dims=[2,0,1]", expectedB, actualB);
    }

    // ── transpose(x, permTensor) ─────────────────────────────────────────

    @Test
    @DisplayName("transpose: permutation-tensor placeholder VALUE changes — DSP re-keys, raw-bit matches eager helpers-off")
    public void testTransposePermPlaceholderReplay() {
        sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 4, 5);
        SDVariable perm = sd.placeHolder("perm", DataType.INT32, -1);
        SDVariable out = new DynamicCustomOp("transpose", sd, new SDVariable[]{x, perm}).outputVariable();
        sd.setOutputs(out.name());

        INDArray xVal = Nd4j.rand(DataType.FLOAT, 3, 4, 5);
        Map<String, INDArray> permA = mapOf("x", xVal, "perm", Nd4j.createFromArray(1, 0, 2));
        Map<String, INDArray> permB = mapOf("x", xVal, "perm", Nd4j.createFromArray(2, 1, 0));

        INDArray expectedA = runEagerHelpersOff(sd, permA, out.name());
        INDArray expectedB = runEagerHelpersOff(sd, permB, out.name());

        INDArray actualA = runDspAuto(sd, permA, out.name());
        INDArray actualB = runDspAuto(sd, permB, out.name());

        assertFalse(Arrays.equals(expectedA.shape(), expectedB.shape()),
                "test construction error: perm=[1,0,2] and perm=[2,1,0] must legitimately produce "
                        + "different output shapes here ([4,3,5] vs [5,4,3])");

        assertRawBitsEqual("transpose perm=[1,0,2]", expectedA, actualA);
        assertRawBitsEqual("transpose perm=[2,1,0]", expectedB, actualB);
    }

    // ── top_k(x, kTensor) ─────────────────────────────────────────────────

    @Test
    @DisplayName("top_k: k placeholder VALUE changes (3 then 5) — DSP re-keys, raw-bit matches eager helpers-off")
    public void testTopKPlaceholderReplay() {
        sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 6, 10);
        SDVariable k = sd.placeHolder("k", DataType.INT32, 1);
        SDVariable out = new TopK(sd, x, k, true).outputVariables()[0];
        sd.setOutputs(out.name());

        INDArray xVal = Nd4j.rand(DataType.FLOAT, 6, 10);
        Map<String, INDArray> k3 = mapOf("x", xVal, "k", Nd4j.createFromArray(3));
        Map<String, INDArray> k5 = mapOf("x", xVal, "k", Nd4j.createFromArray(5));

        INDArray expected3 = runEagerHelpersOff(sd, k3, out.name());
        INDArray expected5 = runEagerHelpersOff(sd, k5, out.name());

        INDArray actual3 = runDspAuto(sd, k3, out.name());
        INDArray actual5 = runDspAuto(sd, k5, out.name());

        assertFalse(Arrays.equals(expected3.shape(), expected5.shape()),
                "test construction error: k=3 and k=5 must legitimately produce different output "
                        + "shapes here ([6,3] vs [6,5])");

        assertRawBitsEqual("top_k k=3", expected3, actual3);
        assertRawBitsEqual("top_k k=5", expected5, actual5);
    }
}
