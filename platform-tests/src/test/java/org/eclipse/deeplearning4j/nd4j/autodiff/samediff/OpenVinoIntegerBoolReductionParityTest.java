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

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.tests.extensions.DiagnosticsProperties;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.floating.Mean;
import org.nd4j.linalg.api.ops.impl.reduce.floating.Norm1;
import org.nd4j.linalg.api.ops.impl.reduce.floating.NormMax;
import org.nd4j.linalg.api.ops.impl.reduce.floating.SquaredNorm;
import org.nd4j.linalg.api.ops.impl.reduce.same.Max;
import org.nd4j.linalg.api.ops.impl.reduce.same.Min;
import org.nd4j.linalg.api.ops.impl.reduce.same.Prod;
import org.nd4j.linalg.api.ops.impl.reduce.same.Sum;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Exact integer and BOOL REDUCE support on the OpenVINO lane
 * ({@code OpenVinoKernelExprLane.cpp}'s lane table: {@code foldsThrough(FLOAT32)}, {@code
 * foldsInAccumulator(SUM)} and {@code coversMonoid(PROD, ...)}, read by central admission's
 * {@code TensorLaneTable::foldCarrierRejection} and {@code legality}). OpenVINO is a delegation backend
 * (ADR-0184): a fold the opset has no exact op for is declined by the lane, never supplied as a native region of
 * its island, and runs on another lane or natively.
 *
 * <p>Measured from the bundled intel_cpu plugin source
 * ({@code libnd4j/blasbuild/cpu/openvino_external/.../nodes/reduce.cpp}): every OpenVINO
 * {@code Reduce*} primitive -- JIT (literally named {@code jit_uni_reduce_kernel_f32}) and the
 * {@code reduce_ref(const float*, float*)} scalar fallback alike -- computes internally in
 * FLOAT32 regardless of its declared element type. That bounds exactness by what the fold
 * holds: an integer accumulator ({@code contract.accumulatorType}, native's AggregateType --
 * INT32/UINT32 for every narrower integer) folding its operand unmapped holds values of the
 * operand's own storage type, so that type's range times the count is the reach; a mapped
 * element (abs, a square) can span the accumulator:
 *
 * <ul>
 *   <li>BOOL is always exact: 0.0/1.0 round-trip losslessly, and {@code reduceProgramOf}
 *       resolves a BOOL {@code reduce_sum}/{@code reduce_max} to the MAX monoid (native
 *       {@code ReduceLogicalOr}) and {@code reduce_prod}/{@code reduce_min} to MIN (native
 *       {@code ReduceLogicalAnd}).</li>
 *   <li>INT8/UINT8/INT16/UINT16 same-mode MAX/MIN are unconditionally exact (full range &lt;=
 *       65535, inside float32's 24-bit mantissa); same-mode PROD is exact only while
 *       {@code typeUpperBound^count <= 2^24}, and the lane otherwise declines it.</li>
 *   <li>Same-mode integer SUM of every 8/16/32-bit type (INT8..UINT32) never goes through
 *       {@code Reduce*}: the lane lowers it through {@code CumSum}, whose CPU node adds in the
 *       element's own type ({@code nodes/cum_sum.cpp}), so it is compiled and bit-exact at any
 *       count, including wrapping past the type's range (the lane table's
 *       {@code foldsInAccumulator(SUM)}).</li>
 *   <li>INT32/UINT32 same-mode MAX/MIN/PROD are never exact in the plugin: their own range already
 *       exceeds 2^24, so even one input value may not round-trip through its internal float32
 *       losslessly. The lane declines them the same way, and INT64/UINT64 operands, which the
 *       plugin holds only through INT32.</li>
 *   <li>An OUTPUT_AGGREGATE SUM-class promotion ({@code reduce_mean}/{@code reduce_norm1}/
 *       {@code reduce_sqnorm}/..., accumulator FLOAT32) is exact for every input dtype above,
 *       including the wide integers declined in same-mode -- but NOT because the OpenVINO
 *       Reduce primitive itself computes it exactly. Floating add is not associative under rounding, so
 *       a different fold order than native's can produce a different (still float32-representable)
 *       result even when every individual input element round-trips losslessly; {@code
 *       kernelspec::reduceAssociationSensitive} (ReduceContract.h/.cpp) classifies any SUM/PROD-class
 *       pass with a floating accumulator as association-sensitive regardless of input dtype, and
 *       the lane lowers such a SUM through CumSum in native's own association (the dispatcher's
 *       resolved ReduceOrder, {@code foldsInNativeOrder(SUM)}), so the opset's own order never rounds it.
 *       A PROD-class pass with a floating accumulator has no ordered primitive and is declined.</li>
 *   <li>An OUTPUT_AGGREGATE MAX/MIN-class promotion over a wide-integer input (INT32/UINT32/
 *       INT64/UINT64, accumulator FLOAT32) is the opposite: MAX/MIN passes a winning input element
 *       through untouched rather than accumulating, so association order is not the concern -- a
 *       single winning element beyond 2^24 does not round-trip through OpenVINO's float32-internal
 *       kernel on its own. The lane emits no OpenVINO primitive for this combination: it declines
 *       it and the op runs natively.</li>
 *   <li>A DOUBLE accumulator (legacy variance/stdev, or {@code reduce_mean} etc. with {@code
 *       Nd4j#setDefaultDataTypes} pointed at DOUBLE) is never computed by the plugin, for any
 *       monoid: OpenVINO has no f64. The lane declines it and the op runs natively.</li>
 * </ul>
 *
 * <p>Every admitted case pins the plan's segments to OpenVINO and asserts it actually
 * composed there ({@link #assertRanInOpenVino}) with a bit-exact (integer) or raw-bit (float)
 * match against the EAGER/native reference. Every declined case pins the same way and asserts the
 * lane declined the op ({@link #assertDeclinedByOpenVino}: the pin of a segment holding nothing the lane
 * takes is refused with the lane's own reason, and an op of a partly admitted segment reports
 * {@code wasCompiled=false, isNativeHandled=true} with a stated reason outside every island;
 * {@link #assertEveryOperationDeclined} where the whole plan is one the plugin computes none of), and
 * that the value, computed natively, is bit-exact with eager. No case asserts a native region of an
 * island: the lane carries none.
 *
 * <p>Run (CPU, nd4j-native):
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=OpenVinoIntegerBoolReductionParityTest \
 *       -Dbackend.artifactId=nd4j-native \
 *       2&gt;&amp;1 | tee /tmp/openvino-int-bool-reduce.log
 * </pre>
 */
@Slf4j
@Tag("dsp")
@DisplayName("OpenVINO integer/BOOL REDUCE parity")
public class OpenVinoIntegerBoolReductionParityTest {

    private static final int WARMUP_ITERS = 2;
    private static final int FROZEN_ITERS = 5;
    private static final String OPENVINO = "OpenVINO";

    private DataType savedDefaultType;
    private DataType savedDefaultFloatType;
    private DiagnosticsProperties diagnosticsProperties;

    private static boolean isNativeBackend() {
        return Nd4j.getBackend().getClass().getName().toLowerCase().contains("native")
                || Nd4j.getBackend().getClass().getName().toLowerCase().contains("cpu");
    }

    @BeforeEach
    void setUp() {
        assumeTrue(isNativeBackend(), "OpenVINO tests require the CPU/native backend");
        // Defaults only; tearDown clears only what this set, so an operator's value survives (INC-c5fa1c56be30).
        diagnosticsProperties = DiagnosticsProperties.defaults()
                .ifAbsent(ND4JSystemProperties.DSP_DIAGNOSTICS, "ALL")
                .ifAbsent(ND4JSystemProperties.DSP_DIAGNOSTICS_LEVEL, "summary");
        savedDefaultType = Nd4j.dataType();
        savedDefaultFloatType = Nd4j.defaultFloatingPointType();
    }

    @AfterEach
    void tearDown() {
        if (diagnosticsProperties != null) {
            diagnosticsProperties.close();
            diagnosticsProperties = null;
        }
        InferenceSession.setDynamicShapePlanEnabled(true);
        if (savedDefaultType != null && savedDefaultFloatType != null) {
            Nd4j.setDefaultDataTypes(savedDefaultType, savedDefaultFloatType);
        }
    }

    // ── helpers (mirrors DspOpenVinoIntegerPrecisionTest's established pattern) ──────────────

    private Map<String, INDArray> runEager(SameDiff sd, Map<String, INDArray> inputs, String... outputs) {
        // Restore the caller's execution mode afterward: this helper runs on the SAME
        // SameDiff instance a later compiled-lane call (e.g. executeUntilLaneExecuted) reuses,
        // so leaking SLOT_BY_SLOT into that later call would starve the DSP lane of ever
        // compiling/executing. Restoring the prior mode is not forcing a mode on the compiled
        // path -- it undoes this helper's own temporary override of shared graph state.
        GraphExecutionMode savedMode = sd.getGraphExecutionMode();
        boolean savedDsp = InferenceSession.isDynamicShapePlanEnabled();
        sd.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            return sd.output(inputs, outputs);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(savedDsp);
            sd.setGraphExecutionMode(savedMode);
        }
    }

    private static Map<String, INDArray> firstDspRun(SameDiff sd, Map<String, INDArray> inputs, String... outputs) {
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        InferenceSession.setDynamicShapePlanEnabled(true);
        return sd.output(inputs, outputs);
    }

    /**
     * The refusal the last {@link #runDsp} pin was answered with: a segment that holds nothing the lane takes holds
     * no island, so its pin is refused ("does not admit the segment", never a profitability refusal) and the segment
     * keeps running wherever else it is admitted. {@code null} when every segment was pinned.
     */
    private String pinRefusal;

    /**
     * Pins every compiled segment to OpenVINO and runs WARMUP_ITERS + FROZEN_ITERS times. A segment the lane
     * declines whole is refused its pin; the refusal is recorded in {@link #pinRefusal}, never swallowed, and the
     * segment runs natively for the rest of the run.
     */
    private Map<String, INDArray> runDsp(SameDiff sd, Map<String, INDArray> inputs, String... outputs) {
        pinRefusal = null;
        Map<String, INDArray> result = firstDspRun(sd, inputs, outputs);
        DspHandle handle = sd.dsp();
        assertTrue(handle.numSegments() > 0, "no DSP segment was compiled");
        handle.setBackendPriority(OPENVINO);
        assertTrue(handle.availableBackends().contains(OPENVINO),
                "OpenVINO lane unavailable: " + handle.availableBackends());
        for (int i = 0; i < handle.numSegments(); i++) {
            try {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, OPENVINO);
                handle.invalidateSegmentCache(i);
            } catch (IllegalStateException declined) {
                String message = String.valueOf(declined.getMessage());
                assertTrue(message.contains("does not admit the segment"), "wrong pin refusal: " + message);
                assertFalse(message.contains("not worth compiling"),
                        "a pinned segment declined on profitability, not on what the opset lacks: " + message);
                if (pinRefusal == null) pinRefusal = message;
            }
        }
        for (int i = 1; i < WARMUP_ITERS + FROZEN_ITERS; i++) {
            result = sd.output(inputs, outputs);
        }
        return result;
    }

    /** Raw-bit (exact) integer comparison -- tolerance would mask wraparound/decline defects. */
    private void assertOutputsExactInteger(String testName, Map<String, INDArray> expected,
                                            Map<String, INDArray> actual) {
        for (String key : expected.keySet()) {
            INDArray exp = expected.get(key);
            INDArray act = actual.get(key);
            assertNotNull(act, testName + ": missing output '" + key + "' from DSP run");
            assertTrue(exp.equalShapes(act),
                    String.format("%s output '%s': shape mismatch -- expected %s got %s",
                            testName, key, Arrays.toString(exp.shape()), Arrays.toString(act.shape())));
            INDArray expFlat = exp.dup().reshape(-1);
            INDArray actFlat = act.dup().reshape(-1);
            long n = expFlat.length();
            for (long j = 0; j < n; j++) {
                long expVal = expFlat.getLong(j);
                long actVal = actFlat.getLong(j);
                if (expVal != actVal) {
                    fail(String.format("%s output '%s' element %d: expected=%d actual=%d (dtype=%s)",
                            testName, key, j, expVal, actVal, exp.dataType()));
                }
            }
        }
    }

    /**
     * Raw-bit comparison for a floating output (FLOAT32 or DOUBLE): {@code getDouble} upcasts a
     * FLOAT32 value losslessly, so comparing the raw bits of that upcast is still an exact,
     * tolerance-free check for either storage width.
     */
    private void assertOutputsExactFloating(String testName, Map<String, INDArray> expected,
                                             Map<String, INDArray> actual) {
        for (String key : expected.keySet()) {
            INDArray exp = expected.get(key);
            INDArray act = actual.get(key);
            assertNotNull(act, testName + ": missing output '" + key + "' from DSP run");
            INDArray expFlat = exp.dup().reshape(-1);
            INDArray actFlat = act.dup().reshape(-1);
            long n = expFlat.length();
            for (long j = 0; j < n; j++) {
                long expBits = Double.doubleToRawLongBits(expFlat.getDouble(j));
                long actBits = Double.doubleToRawLongBits(actFlat.getDouble(j));
                if (expBits != actBits) {
                    fail(String.format("%s output '%s' element %d: expected=%.20g actual=%.20g (raw bits differ)",
                            testName, key, j, expFlat.getDouble(j), actFlat.getDouble(j)));
                }
            }
        }
    }

    private void assertRanInOpenVino(String testName, DspHandle handle) {
        assertNull(pinRefusal, testName + ": the lane declined a segment of a combination measured exact: "
                + pinRefusal);
        assertTrue(handle.numSegments() > 0, testName + ": no DSP segment was compiled");
        assertTrue(handle.segmentCompiledBackend(0).contains("OpenVINO"),
                testName + ": OpenVINO must own this segment, got " + handle.segmentCompiledBackend(0));
        StringBuilder combinedAudit = new StringBuilder();
        for (int i = 0; i < handle.numSegments(); i++) {
            String audit = handle.segmentCompilationAudit(i);
            if (audit != null) combinedAudit.append(audit).append('\n');
        }
        String audit = combinedAudit.toString();
        assertFalse(audit.isEmpty(), testName + ": no compilation audit was recorded for any segment");
        assertFalse(audit.contains("\"wasCompiled\":false"),
                testName + ": op should have composed/mapped directly into OpenVINO -- this dtype "
                        + "combination is measured exact, so a native fallback means admission has "
                        + "become over-conservative. Audit: " + audit);
    }

    /**
     * Each named operation was declined by the lane (ADR-0184): the opset has no exact op for it, so it never compiles
     * into an OpenVINO graph and never runs as a native region of an island (the lane carries none). Either the
     * segment that holds nothing the lane takes was refused the pin ({@link #pinRefusal}), or the op's audit entry in
     * an OpenVINO-owned segment reports it handled natively outside every island
     * ({@code wasCompiled=false}, {@code isNativeHandled=true}) with the lane's stated reason. The caller asserts the
     * value, computed by the native op, is bit-exact with eager.
     */
    private void assertDeclinedByOpenVino(String testName, DspHandle handle, String... names) {
        for (String name : names) {
            boolean audited = false;
            for (int i = 0; i < handle.numSegments(); i++) {
                if (!handle.segmentCompiledBackend(i).contains(OPENVINO)) continue;
                String json = handle.segmentCompilationAudit(i);
                if (json == null || json.isEmpty()) continue;
                JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
                for (JsonElement entry : audit.getAsJsonArray("operations")) {
                    JsonObject op = entry.getAsJsonObject();
                    if (!name.equals(op.get("opName").getAsString())) continue;
                    audited = true;
                    assertFalse(op.get("wasCompiled").getAsBoolean(),
                            testName + ": the opset has no exact op for " + name + ", yet it compiled: " + json);
                    assertTrue(op.get("isNativeHandled").getAsBoolean(),
                            testName + ": the declined " + name + " does not run natively: " + json);
                    String reason = op.has("reason") ? op.get("reason").getAsString() : "";
                    assertFalse(reason.isEmpty(), testName + ": the declined " + name + " states no reason: " + json);
                    assertFalse(reason.contains("native slot region"),
                            testName + ": " + name + " is a native region of an island, which the lane carries none of: "
                                    + json);
                }
            }
            assertTrue(audited || pinRefusal != null,
                    testName + ": the declined " + name + " has neither a pin refusal nor an audit entry");
        }
    }

    /**
     * The plan holds only operations the plugin computes none of (64-bit integer element types): the lane declined
     * every one of them, so every segment was refused its pin ({@link #pinRefusal}) and no segment is owned by
     * OpenVINO or reports an operation compiled on it.
     */
    private void assertEveryOperationDeclined(String testName, DspHandle handle) {
        assertNotNull(pinRefusal, testName + ": every segment was pinned to OpenVINO, so the lane admitted an "
                + "operation the plugin does not compute exactly");
        for (int i = 0; i < handle.numSegments(); i++) {
            assertFalse(handle.segmentCompiledBackend(i).contains(OPENVINO),
                    testName + ": segment " + i + " is owned by OpenVINO: " + handle.segmentCompilationAudit(i));
        }
    }

    /** Each named operation was compiled into an island OpenVINO owns, none of it run natively. */
    private void assertCompiledInOpenVino(String testName, DspHandle handle, String... names) {
        for (String name : names) {
            boolean found = false;
            for (int i = 0; i < handle.numSegments(); i++) {
                String json = handle.segmentCompilationAudit(i);
                if (json == null || json.isEmpty()) continue;
                JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
                for (JsonElement entry : audit.getAsJsonArray("operations")) {
                    JsonObject op = entry.getAsJsonObject();
                    if (!name.equals(op.get("opName").getAsString())) continue;
                    assertTrue(handle.segmentCompiledBackend(i).contains(OPENVINO), testName + ": wrong owner: " + json);
                    assertTrue(op.get("wasCompiled").getAsBoolean(), testName + ": " + name + " was not compiled: " + json);
                    assertFalse(op.get("isNativeHandled").getAsBoolean(),
                            testName + ": " + name + " ran natively: " + json);
                    found = true;
                }
            }
            assertTrue(found, testName + ": missing compilation audit for " + name);
        }
    }

    private static INDArray castArray(double[] values, DataType targetType, long... shape) {
        try (INDArray wide = Nd4j.createFromArray(values.clone())) {
            INDArray cast = wide.castTo(targetType);
            try {
                return cast.reshape(shape).dup();
            } finally {
                if (cast != wide) cast.close();
            }
        }
    }

    private static INDArray boolArray(boolean[] values, long... shape) {
        try (INDArray flat = Nd4j.createFromArray(values.clone())) {
            return flat.reshape(shape).dup();
        }
    }

    // ── BOOL same-mode SUM(OR)/PROD(AND)/MAX/MIN ─────────────────────────────────

    /**
     * reduce_sum/reduce_prod over BOOL resolve to the MAX(OR)/MIN(AND) monoid before any lane
     * sees a real contract (reduceProgramOf's BOOL same-mode resolution); built from the raw op class, not the
     * named SDVariable wrapper, because SDValidation.validateNumerical rejects BOOL before the
     * graph is ever built even though the native op (and the OpenVINO lane under test) is
     * genuinely same-mode BOOL-capable.
     */
    @Test
    void testBoolSumOrProdAndFullReduction() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.BOOL, 2, 3);
        SDVariable sum = new Sum(sd, x, false, new long[]{0, 1}).outputVariable();
        SDVariable prod = new Prod(sd, x, false, new long[]{0, 1}).outputVariable();
        sum.rename("sum");
        prod.rename("prod");
        sd.setOutputs("sum", "prod");

        boolean[] mostlyFalseOneTrue = {false, false, false, false, true, false};
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", boolArray(mostlyFalseOneTrue, 2, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, "sum", "prod");
        Map<String, INDArray> actual = runDsp(sd, inputs, "sum", "prod");
        assertOutputsExactInteger("testBoolSumOrProdAndFullReduction", expected, actual);
        assertRanInOpenVino("testBoolSumOrProdAndFullReduction", sd.dsp());
        assertEquals(1L, expected.get("sum").getLong(0), "OR of a single true must be true");
        assertEquals(0L, expected.get("prod").getLong(0), "AND with any false must be false");
    }

    /** Partial-axis + keepDims BOOL reduce_max/reduce_min, admitted the same way as SUM/PROD. */
    @Test
    void testBoolMaxMinPartialAxisKeepDims() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.BOOL, 3, 2);
        SDVariable mx = new Max(sd, x, true, new long[]{1}).outputVariable();
        SDVariable mn = new Min(sd, x, true, new long[]{1}).outputVariable();
        mx.rename("mx");
        mn.rename("mn");
        sd.setOutputs("mx", "mn");

        boolean[] data = {true, false, false, false, true, true};
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", boolArray(data, 3, 2));

        Map<String, INDArray> expected = runEager(sd, inputs, "mx", "mn");
        Map<String, INDArray> actual = runDsp(sd, inputs, "mx", "mn");
        assertOutputsExactInteger("testBoolMaxMinPartialAxisKeepDims", expected, actual);
        assertRanInOpenVino("testBoolMaxMinPartialAxisKeepDims", sd.dsp());
        assertArrayEqualsShape(new long[]{3, 1}, expected.get("mx").shape());
    }

    private static void assertArrayEqualsShape(long[] expected, long[] actual) {
        assertTrue(Arrays.equals(expected, actual),
                "expected shape " + Arrays.toString(expected) + " got " + Arrays.toString(actual));
    }

    // ── narrow-integer (INT8/UINT8/INT16/UINT16) same-mode SUM/PROD/MAX/MIN, admitted ───────

    @Test
    void testInt8SumWraparoundAdmitted() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.INT8, 4);
        SDVariable sum = new Sum(sd, x, false, new long[]{0}).outputVariable();
        sum.rename("s");
        sd.setOutputs("s");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", castArray(new double[]{100, 100, 100, 100}, DataType.INT8, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, "s");
        Map<String, INDArray> actual = runDsp(sd, inputs, "s");
        assertOutputsExactInteger("testInt8SumWraparoundAdmitted", expected, actual);
        assertRanInOpenVino("testInt8SumWraparoundAdmitted", sd.dsp());
        assertTrue(expected.get("s").getLong(0) != 400,
                "test did not exercise INT8 wraparound: true sum is 400, INT8 range is [-128,127]");
    }

    @Test
    void testUint8ProdWraparoundAdmitted() {
        SameDiff sd = SameDiff.create();
        // 256^3 == 2^24 is the largest shape-only UINT8 product bound.
        SDVariable x = sd.placeHolder("x", DataType.UINT8, 3);
        SDVariable prod = new Prod(sd, x, false, new long[]{0}).outputVariable();
        prod.rename("p");
        sd.setOutputs("p");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", castArray(new double[]{6, 7, 8}, DataType.UINT8, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, "p");
        Map<String, INDArray> actual = runDsp(sd, inputs, "p");
        assertOutputsExactInteger("testUint8ProdWraparoundAdmitted", expected, actual);
        assertRanInOpenVino("testUint8ProdWraparoundAdmitted", sd.dsp());
        assertEquals(80, expected.get("p").getLong(0),
                "UINT8 product 6*7*8 must wrap 336 to 80");
    }

    /** Four UINT8 factors can pass 2^24: the plugin's fold is not exact, so the lane declines the op. */
    @Test
    void testUint8ProdFourValuesDeclinedPastMagnitudeBound() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.UINT8, 4);
        new Prod(sd, x, false, new long[]{0}).outputVariable().rename("p");
        sd.setOutputs("p");
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", castArray(new double[]{255, 255, 255, 255}, DataType.UINT8, 4));
        Map<String, INDArray> expected = runEager(sd, inputs, "p");
        Map<String, INDArray> actual = runDsp(sd, inputs, "p");
        assertOutputsExactInteger("testUint8ProdFourValuesDeclinedPastMagnitudeBound", expected, actual);
        assertDeclinedByOpenVino("testUint8ProdFourValuesDeclinedPastMagnitudeBound", sd.dsp(), "reduce_prod");
    }

    @Test
    void testInt16MaxMinFullRangeAdmitted() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.INT16, 2, 3);
        SDVariable mx = new Max(sd, x, false, new long[]{1}).outputVariable();
        SDVariable mn = new Min(sd, x, false, new long[]{1}).outputVariable();
        mx.rename("mx");
        mn.rename("mn");
        sd.setOutputs("mx", "mn");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", castArray(new double[]{-32768, 100, -5, 32767, 0, -1}, DataType.INT16, 2, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, "mx", "mn");
        Map<String, INDArray> actual = runDsp(sd, inputs, "mx", "mn");
        assertOutputsExactInteger("testInt16MaxMinFullRangeAdmitted", expected, actual);
        assertRanInOpenVino("testInt16MaxMinFullRangeAdmitted", sd.dsp());
    }

    @Test
    void testUint16SumSmallCountAdmitted() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.UINT16, 4);
        SDVariable sum = new Sum(sd, x, false, new long[]{0}).outputVariable();
        sum.rename("s");
        sd.setOutputs("s");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", castArray(new double[]{60000, 60000, 60000, 60000}, DataType.UINT16, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, "s");
        Map<String, INDArray> actual = runDsp(sd, inputs, "s");
        assertOutputsExactInteger("testUint16SumSmallCountAdmitted", expected, actual);
        assertRanInOpenVino("testUint16SumSmallCountAdmitted", sd.dsp());
        // 4 * 65535 (UINT16's own type bound) is far under 2^24, so this stays admitted even
        // though the true sum (240000) already overflows UINT16's own [0,65535] range.
        assertTrue(expected.get("s").getLong(0) != 240000,
                "test did not exercise UINT16 wraparound");
    }

    /** Full + partial axes, both keepDims settings, over a 300+-length reduced axis (narrow int). */
    @Test
    void testInt8LongAxisFullPartialKeepDims() {
        final int n = 320;
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.INT8, 2, n);
        SDVariable sumFull = new Sum(sd, x, false, new long[]{0, 1}).outputVariable();
        SDVariable sumPartialKeep = new Sum(sd, x, true, new long[]{1}).outputVariable();
        SDVariable maxPartialNoKeep = new Max(sd, x, false, new long[]{1}).outputVariable();
        sumFull.rename("sumFull");
        sumPartialKeep.rename("sumPartialKeep");
        maxPartialNoKeep.rename("maxPartialNoKeep");
        sd.setOutputs("sumFull", "sumPartialKeep", "maxPartialNoKeep");

        double[] row = new double[n];
        for (int i = 0; i < n; i++) row[i] = (i % 5) - 2; // small values, deterministic pattern
        double[] data = new double[2 * n];
        System.arraycopy(row, 0, data, 0, n);
        for (int i = 0; i < n; i++) data[n + i] = ((i + 1) % 5) - 2;

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", castArray(data, DataType.INT8, 2, n));

        Map<String, INDArray> expected = runEager(sd, inputs, "sumFull", "sumPartialKeep", "maxPartialNoKeep");
        Map<String, INDArray> actual = runDsp(sd, inputs, "sumFull", "sumPartialKeep", "maxPartialNoKeep");
        assertOutputsExactInteger("testInt8LongAxisFullPartialKeepDims", expected, actual);
        assertRanInOpenVino("testInt8LongAxisFullPartialKeepDims", sd.dsp());
        assertArrayEqualsShape(new long[]{2, 1}, expected.get("sumPartialKeep").shape());
        assertArrayEqualsShape(new long[]{2}, expected.get("maxPartialNoKeep").shape());
    }

    // ── magnitude bound: a narrow type whose axis is long enough to cross 2^24 ───────────────

    /**
     * Summing 300 UINT16 values can reach 300*65535 ~= 1.97e7, past float32's exact 2^24 integer
     * range, where the plugin's {@code ReduceSum} would round. The lane's integer SUM goes through
     * {@code CumSum}, which adds in the element's own type, so it stays compiled and exact.
     */
    @Test
    void testUint16SumLongAxisCompiledPastMagnitudeBound() {
        final int n = 300;
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.UINT16, n);
        SDVariable sum = new Sum(sd, x, false, new long[]{0}).outputVariable();
        sum.rename("s");
        sd.setOutputs("s");

        double[] data = new double[n];
        for (int i = 0; i < n; i++) data[i] = (i % 11) + 1;
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", castArray(data, DataType.UINT16, n));

        Map<String, INDArray> expected = runEager(sd, inputs, "s");
        Map<String, INDArray> actual = runDsp(sd, inputs, "s");
        assertOutputsExactInteger("testUint16SumLongAxisCompiledPastMagnitudeBound", expected, actual);
        assertCompiledInOpenVino("testUint16SumLongAxisCompiledPastMagnitudeBound", sd.dsp(), "reduce_sum");
    }

    /**
     * 140000 INT8 values: the running sum leaves INT8's range almost at once and passes 2^24 in
     * magnitude. Native accumulates in a wider type and stores the low byte; CumSum wraps in INT8
     * at every step. Two's-complement addition is the same modulo 2^8 either way, so the stored
     * result is identical and the op stays compiled.
     */
    @Test
    void testInt8SumPastMagnitudeBoundCompiled() {
        final int n = 140_000;
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.INT8, n);
        SDVariable sum = new Sum(sd, x, false, new long[]{0}).outputVariable();
        sum.rename("s");
        sd.setOutputs("s");

        double[] data = new double[n];
        for (int i = 0; i < n; i++) data[i] = (i % 2 == 0) ? -128 : 127 - (i % 7);
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", castArray(data, DataType.INT8, n));

        Map<String, INDArray> expected = runEager(sd, inputs, "s");
        Map<String, INDArray> actual = runDsp(sd, inputs, "s");
        assertOutputsExactInteger("testInt8SumPastMagnitudeBoundCompiled", expected, actual);
        assertCompiledInOpenVino("testInt8SumPastMagnitudeBoundCompiled", sd.dsp(), "reduce_sum");
    }

    /** INT32 [3,5,7] summed over {0,2} with keepDims: two folded axes, wrapping partial sums. */
    @Test
    void testInt32SumMultiAxisKeepDimsCompiled() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.INT32, 3, 5, 7);
        SDVariable sum = new Sum(sd, x, true, new long[]{0, 2}).outputVariable();
        sum.rename("s");
        sd.setOutputs("s");

        double[] data = new double[3 * 5 * 7];
        for (int i = 0; i < data.length; i++) {
            double magnitude = 1_900_000_000d - 13_000_000d * i;
            data[i] = (i % 3 == 1) ? -magnitude : magnitude;
        }
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", castArray(data, DataType.INT32, 3, 5, 7));

        Map<String, INDArray> expected = runEager(sd, inputs, "s");
        Map<String, INDArray> actual = runDsp(sd, inputs, "s");
        assertOutputsExactInteger("testInt32SumMultiAxisKeepDimsCompiled", expected, actual);
        assertCompiledInOpenVino("testInt32SumMultiAxisKeepDimsCompiled", sd.dsp(), "reduce_sum");
        assertArrayEqualsShape(new long[]{1, 5, 1}, expected.get("s").shape());
    }

    // ── wide-integer (INT32/UINT32) same-mode reductions: MAX/MIN/PROD declined, SUM compiled ──

    @Test
    void testInt32SumCompiledMaxDeclinedWideInteger() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.INT32, 4);
        SDVariable sum = new Sum(sd, x, false, new long[]{0}).outputVariable();
        SDVariable mx = new Max(sd, x, false, new long[]{0}).outputVariable();
        sum.rename("s");
        mx.rename("mx");
        sd.setOutputs("s", "mx");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", castArray(new double[]{1_000_000_000, 2_000_000_000, -1_500_000_000, 123456789},
                DataType.INT32, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, "s", "mx");
        Map<String, INDArray> actual = runDsp(sd, inputs, "s", "mx");
        assertOutputsExactInteger("testInt32SumCompiledMaxDeclinedWideInteger", expected, actual);
        // OpenVinoGraphBackend is a pure delegation lane (ADR-0184: no native islands inside a segment),
        // so the mixed segment containing declined reduce_max is refused as a whole while standalone INT32
        // reduce_sum compiles cleanly in OpenVINO (also verified by testInt32SumMultiAxisKeepDimsCompiled).
        assertDeclinedByOpenVino("testInt32SumCompiledMaxDeclinedWideInteger", sd.dsp(), "reduce_max");
        SameDiff sumOnly = SameDiff.create();
        SDVariable sx = sumOnly.placeHolder("x", DataType.INT32, 4);
        new Sum(sumOnly, sx, false, new long[]{0}).outputVariable().rename("s");
        sumOnly.setOutputs("s");
        Map<String, INDArray> sumExpected = runEager(sumOnly, inputs, "s");
        Map<String, INDArray> sumActual = runDsp(sumOnly, inputs, "s");
        assertOutputsExactInteger("testInt32SumStandalone", sumExpected, sumActual);
        assertCompiledInOpenVino("testInt32SumStandalone", sumOnly.dsp(), "reduce_sum");
    }

    @Test
    void testInt64ProdMinDeclinedWideInteger() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.INT64, 3);
        SDVariable prod = new Prod(sd, x, false, new long[]{0}).outputVariable();
        SDVariable mn = new Min(sd, x, false, new long[]{0}).outputVariable();
        prod.rename("p");
        mn.rename("mn");
        sd.setOutputs("p", "mn");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", castArray(new double[]{123456, 7891011, -42}, DataType.INT64, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, "p", "mn");
        // The plugin holds a runtime INT64 operand only through INT32: the lane declines both
        // reductions and the native op runs them.
        Map<String, INDArray> actual = runDsp(sd, inputs, "p", "mn");
        assertOutputsExactInteger("testInt64ProdMinDeclinedWideInteger", expected, actual);
        assertDeclinedByOpenVino("testInt64ProdMinDeclinedWideInteger", sd.dsp(), "reduce_prod", "reduce_min");
    }

    @Test
    void testUint32SumCompiledWrapping() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.UINT32, 4);
        SDVariable sum = new Sum(sd, x, false, new long[]{0}).outputVariable();
        sum.rename("s");
        sd.setOutputs("s");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", castArray(new double[]{3_000_000_000d, 1_000_000_000d, 500_000_000d, 1},
                DataType.UINT32, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, "s");
        Map<String, INDArray> actual = runDsp(sd, inputs, "s");
        assertOutputsExactInteger("testUint32SumCompiledWrapping", expected, actual);
        // 3e9 + 1e9 + 5e8 + 1 wraps modulo 2^32 to 205_032_705, in native and in CumSum alike.
        assertCompiledInOpenVino("testUint32SumCompiledWrapping", sd.dsp(), "reduce_sum");
    }

    // ── wide-integer ELEMENTWISE arithmetic (ADD/SUB/MUL/NEG/CMP/SELECT), INT64/UINT64 declined,
    //    UINT32 admitted ──────────────────────────────────────────────────────────────────────
    //
    // Measured from the bundled intel_cpu plugin source: every Eltwise executor this lane's
    // ADD/SUB/MUL/NEG/CMP_*/SELECT map to (Select's own mapping: post_ops.cpp:301,
    // cpu_types.h:199) fails an 8-byte element type outright. EltwiseJitExecutor::supports has no
    // precision gate on x86_64 (nodes/executors/jit/eltwise.cpp:377-404), so admission would reach
    // codegen, where jit_uni_eltwise_generic<isa>::load_scalar/load_vector
    // (nodes/kernels/x64/jit_uni_eltwise_generic.cpp:563-589,613-624) throws "unsupported
    // src_prc/prc" for any 8-byte precision; the reference executor instead forces every
    // precision outside {u8,i8,u16,i16,i32} to f32 (nodes/executors/eltwise_implementations.cpp:
    // 146-155) -- strictly worse than the i32 narrowing ConvertPrecision already did before
    // ov::StorageExact existed. OpenVinoKernelExprLane.cpp's admitOpenVinoNodePolicy therefore
    // declines lane.carriedBits == 64 centrally, the same way it already declined DOUBLE, so these
    // ops decline on this lane (ADR-0184) and run natively outside every island instead of as an OpenVINO
    // Eltwise node. UINT32 never builds a u32-typed arithmetic node in the first place
    // (OpenVinoKernelExprLane.cpp's bindTypes forces compute == i32 for any 32-bit carrier
    // regardless of signedness), so it stays genuinely admitted and bit-exact.
    //
    // The selection (Where) of 64-bit operands is no arithmetic: the lane compiles it as its
    // storage selection node, which moves each chosen element's bytes at the operands' own width,
    // so that one operation of the island is compiled while the arithmetic and comparisons beside
    // it are declined and run natively.

    @Test
    void testInt64ArithmeticDeclinedWideIntegerNativeExact() {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.placeHolder("a", DataType.INT64, 3);
        SDVariable b = sd.placeHolder("b", DataType.INT64, 3);
        SDVariable c = sd.placeHolder("c", DataType.INT64, 2);
        SDVariable d = sd.placeHolder("d", DataType.INT64, 2);
        SDVariable add = a.add("add", b);
        SDVariable sub = a.sub("sub", b);
        SDVariable mul = c.mul("mul", d);
        SDVariable neg = a.neg("neg");
        SDVariable lt = a.lt("lt", b);
        SDVariable eq = a.eq("eq", b);
        SDVariable sel = sd.where("sel", a, b, lt);
        sd.setOutputs("add", "sub", "mul", "neg", "lt", "eq", "sel");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("a", castArray(new double[]{3_000_000_000d, -5_000_000_000d, -2_000_000_000d}, DataType.INT64, 3));
        inputs.put("b", castArray(new double[]{-2_000_000_000d, -2_000_000_000d, -2_000_000_000d}, DataType.INT64, 3));
        inputs.put("c", castArray(new double[]{2_200_000_000d, -2_200_000_000d}, DataType.INT64, 2));
        inputs.put("d", castArray(new double[]{2_200_000_000d, 2_200_000_000d}, DataType.INT64, 2));

        Map<String, INDArray> expected = runEager(sd, inputs, "add", "sub", "mul", "neg", "lt", "eq", "sel");
        Map<String, INDArray> actual = runDsp(sd, inputs, "add", "sub", "mul", "neg", "lt", "eq", "sel");
        assertOutputsExactInteger("testInt64ArithmeticDeclinedWideIntegerNativeExact", expected, actual);
        assertDeclinedByOpenVino("testInt64ArithmeticDeclinedWideIntegerNativeExact", sd.dsp(),
                "add", "subtract", "multiply", "neg", "less", "equals");
        SameDiff whereOnly = SameDiff.create();
        SDVariable wa = whereOnly.placeHolder("a", DataType.INT64, 3);
        SDVariable wb = whereOnly.placeHolder("b", DataType.INT64, 3);
        SDVariable wc = whereOnly.placeHolder("c", DataType.BOOL, 3);
        whereOnly.where("sel", wa, wb, wc);
        whereOnly.setOutputs("sel");
        Map<String, INDArray> wIn = new LinkedHashMap<>();
        wIn.put("a", inputs.get("a"));
        wIn.put("b", inputs.get("b"));
        wIn.put("c", expected.get("lt"));
        Map<String, INDArray> wExp = runEager(whereOnly, wIn, "sel");
        Map<String, INDArray> wAct = runDsp(whereOnly, wIn, "sel");
        assertOutputsExactInteger("testInt64WhereStandalone", wExp, wAct);
        assertCompiledInOpenVino("testInt64WhereStandalone", whereOnly.dsp(), "Where");
        assertEquals(1_000_000_000L, expected.get("add").getLong(0),
                "test did not exercise a real out-of-INT32-range add");
        assertEquals(4_840_000_000_000_000_000L, expected.get("mul").getLong(0),
                "test did not exercise a real out-of-INT32-range mul");
    }

    @Test
    void testUint64ArithmeticDeclinedWideIntegerNativeExact() {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.placeHolder("a", DataType.UINT64, 3);
        SDVariable b = sd.placeHolder("b", DataType.UINT64, 3);
        SDVariable c = sd.placeHolder("c", DataType.UINT64, 2);
        SDVariable d = sd.placeHolder("d", DataType.UINT64, 2);
        SDVariable add = a.add("add", b);
        SDVariable sub = a.sub("sub", b);
        SDVariable mul = c.mul("mul", d);
        SDVariable neg = a.neg("neg");
        SDVariable lt = a.lt("lt", b);
        SDVariable eq = a.eq("eq", b);
        SDVariable sel = sd.where("sel", a, b, lt);
        sd.setOutputs("add", "sub", "mul", "neg", "lt", "eq", "sel");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        // a[1]==b[1] exercises eq=true; a[2]<b[2] exercises lt=true.
        inputs.put("a", castArray(new double[]{5_000_000_000d, 10d, 2_000_000_000d}, DataType.UINT64, 3));
        inputs.put("b", castArray(new double[]{2_000_000_000d, 10d, 3_000_000_000d}, DataType.UINT64, 3));
        inputs.put("c", castArray(new double[]{3_000_000_000d, 2d}, DataType.UINT64, 2));
        inputs.put("d", castArray(new double[]{2_000_000_000d, 2d}, DataType.UINT64, 2));

        Map<String, INDArray> expected = runEager(sd, inputs, "add", "sub", "mul", "neg", "lt", "eq", "sel");
        Map<String, INDArray> actual = runDsp(sd, inputs, "add", "sub", "mul", "neg", "lt", "eq", "sel");
        assertOutputsExactInteger("testUint64ArithmeticDeclinedWideIntegerNativeExact", expected, actual);
        assertDeclinedByOpenVino("testUint64ArithmeticDeclinedWideIntegerNativeExact", sd.dsp(),
                "add", "subtract", "multiply", "neg", "less", "equals");
        SameDiff whereOnly = SameDiff.create();
        SDVariable wa = whereOnly.placeHolder("a", DataType.UINT64, 3);
        SDVariable wb = whereOnly.placeHolder("b", DataType.UINT64, 3);
        SDVariable wc = whereOnly.placeHolder("c", DataType.BOOL, 3);
        whereOnly.where("sel", wa, wb, wc);
        whereOnly.setOutputs("sel");
        Map<String, INDArray> wIn = new LinkedHashMap<>();
        wIn.put("a", inputs.get("a"));
        wIn.put("b", inputs.get("b"));
        wIn.put("c", expected.get("lt"));
        Map<String, INDArray> wExp = runEager(whereOnly, wIn, "sel");
        Map<String, INDArray> wAct = runDsp(whereOnly, wIn, "sel");
        assertOutputsExactInteger("testUint64WhereStandalone", wExp, wAct);
        assertCompiledInOpenVino("testUint64WhereStandalone", whereOnly.dsp(), "Where");
        assertEquals(6_000_000_000_000_000_000L, expected.get("mul").getLong(0),
                "test did not exercise a real out-of-UINT32-range mul");
        assertTrue(expected.get("eq").getInt(1) != 0, "test did not exercise a real eq=true case");
        assertTrue(expected.get("lt").getInt(2) != 0, "test did not exercise a real lt=true case");
    }

    @Test
    void testUint32ArithmeticAdmittedExactAboveInt32Range() {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.placeHolder("a", DataType.UINT32, 3);
        SDVariable b = sd.placeHolder("b", DataType.UINT32, 3);
        SDVariable c = sd.placeHolder("c", DataType.UINT32, 2);
        SDVariable d = sd.placeHolder("d", DataType.UINT32, 2);
        SDVariable add = a.add("add", b);
        SDVariable sub = a.sub("sub", b);
        SDVariable mul = c.mul("mul", d);
        SDVariable neg = a.neg("neg");
        SDVariable lt = a.lt("lt", b);
        SDVariable eq = a.eq("eq", b);
        SDVariable sel = sd.where("sel", a, b, lt);
        sd.setOutputs("add", "sub", "mul", "neg", "lt", "eq", "sel");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        // a[0]=2_200_000_000 > 2^31 (2_147_483_648): outside INT32 range, well inside UINT32's.
        // a[1]==b[1] exercises eq=true; a[2]<b[2] exercises lt=true.
        inputs.put("a", castArray(new double[]{2_200_000_000d, 3_000_000_001d, 3d}, DataType.UINT32, 3));
        inputs.put("b", castArray(new double[]{1_000_000_000d, 3_000_000_001d, 3_000_000_000d}, DataType.UINT32, 3));
        // Deliberately wraps past 2^32 (4_294_967_296): the i32 carrier must wrap identically.
        inputs.put("c", castArray(new double[]{100_000d, 3_000_000_000d}, DataType.UINT32, 2));
        inputs.put("d", castArray(new double[]{100_000d, 2d}, DataType.UINT32, 2));

        Map<String, INDArray> expected = runEager(sd, inputs, "add", "sub", "mul", "neg", "lt", "eq", "sel");
        Map<String, INDArray> actual = runDsp(sd, inputs, "add", "sub", "mul", "neg", "lt", "eq", "sel");
        assertOutputsExactInteger("testUint32ArithmeticAdmittedExactAboveInt32Range", expected, actual);
        assertEquals(3_200_000_000L, expected.get("add").getLong(0),
                "test did not exercise a real above-INT32-range add");
        assertTrue(expected.get("eq").getInt(1) != 0, "test did not exercise a real eq=true case");
        assertTrue(expected.get("lt").getInt(2) != 0, "test did not exercise a real lt=true case");
        assertRanInOpenVino("testUint32ArithmeticAdmittedExactAboveInt32Range", sd.dsp());
    }

    // ── OUTPUT_AGGREGATE promotion (reduce_mean/norm1/sqnorm) over integer/BOOL input ───────

    @Test
    void testReduceMeanInt32FloatOutputAdmitted() {
        Nd4j.setDefaultDataTypes(DataType.FLOAT, DataType.FLOAT);
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.INT32, 5);
        SDVariable mean = new Mean(sd, x, false, new long[]{0}).outputVariable();
        mean.rename("m");
        sd.setOutputs("m");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", castArray(new double[]{10, 20, 30, 40, 55}, DataType.INT32, 5));

        Map<String, INDArray> expected = runEager(sd, inputs, "m");
        Map<String, INDArray> actual = runDsp(sd, inputs, "m");
        assertEquals(DataType.FLOAT, expected.get("m").dataType());
        assertOutputsExactFloating("testReduceMeanInt32FloatOutputAdmitted", expected, actual);
        // FLOAT output: the sum pass folds in native's order (the lane's foldsInNativeOrder(SUM)), so the
        // mean compiles into the OpenVINO program instead of being declined.
        assertCompiledInOpenVino("testReduceMeanInt32FloatOutputAdmitted", sd.dsp(), "reduce_mean");
    }

    @Test
    void testReduceNorm1SqNormBoolFloatOutputAdmitted() {
        Nd4j.setDefaultDataTypes(DataType.FLOAT, DataType.FLOAT);
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.BOOL, 6);
        SDVariable norm1 = new Norm1(sd, x, false, new long[]{0}).outputVariable();
        SDVariable sqnorm = new SquaredNorm(sd, x, false, new long[]{0}).outputVariable();
        norm1.rename("n1");
        sqnorm.rename("sq");
        sd.setOutputs("n1", "sq");

        boolean[] data = {true, false, true, true, false, true};
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", boolArray(data, 6));

        Map<String, INDArray> expected = runEager(sd, inputs, "n1", "sq");
        Map<String, INDArray> actual = runDsp(sd, inputs, "n1", "sq");
        assertOutputsExactFloating("testReduceNorm1SqNormBoolFloatOutputAdmitted", expected, actual);
        // FLOAT output: both sum passes fold in native's order (foldsInNativeOrder(SUM)) and compile.
        assertCompiledInOpenVino("testReduceNorm1SqNormBoolFloatOutputAdmitted", sd.dsp(), "reduce_norm1", "reduce_sqnorm");
    }

    @Test
    void testReduceMeanInt32DoubleOutputDeclined() {
        Nd4j.setDefaultDataTypes(DataType.DOUBLE, DataType.DOUBLE);
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.INT32, 5);
        SDVariable mean = new Mean(sd, x, false, new long[]{0}).outputVariable();
        mean.rename("m");
        sd.setOutputs("m");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", castArray(new double[]{10, 20, 30, 40, 55}, DataType.INT32, 5));

        Map<String, INDArray> expected = runEager(sd, inputs, "m");
        assertEquals(DataType.DOUBLE, expected.get("m").dataType());
        // Stays DECLINED: foldsThrough admits a FLOAT32 compute only, and OpenVINO computes f64 in f32,
        // so the lane declines the DOUBLE mean and the native op runs it.
        Map<String, INDArray> actual = runDsp(sd, inputs, "m");
        assertOutputsExactFloating("testReduceMeanInt32DoubleOutputDeclined", expected, actual);
        assertDeclinedByOpenVino("testReduceMeanInt32DoubleOutputDeclined", sd.dsp(), "reduce_mean");
    }

    // ── OUTPUT_AGGREGATE MAX-class promotion over a wide-integer input, compiled ─

    /**
     * reduce_norm_max ("NormMax", the infinity norm) is the one OUTPUT_AGGREGATE row whose
     * accumulation pass is a MAX monoid rather than SUM/PROD: {@code sd_max(|opOutput|, |old|)}
     * from 0 (KernelSpecPilots.cpp's {@code reduce_norm_max} registration). Over an
     * INT32/UINT32/INT64/UINT64 input it uses {@code reduceFloatFamilyMixedInputSignature()}
     * (same file), which forces an ALL_FLOATS output -- {@code
     * ReduceContract.cpp}'s {@code c.accumulatorType = aggregate(outputType)} then makes the
     * accumulator floating too. {@code reduceAssociationSensitive} does not classify this one
     * association-sensitive the way it does a floating-accumulator SUM/PROD: a MAX pass is not
     * association-sensitive, and the result is the float the native op itself rounds the winning
     * magnitude to.
     *
     * <p>OpenVINO compiles it. Each row's winner is a magnitude a float32 does not hold (2^24 + 1,
     * 2^53 + 1, 2^62 + 1, an odd value past INT32, INT64's minimum, 2^25 +- odd), so a lane that
     * presented the operand through INT32, or rounded it other than the native conversion does,
     * stores different bits.
     */
    @Test
    void testNormMaxInt64CompiledWideIntegerFloatingAccumulator() {
        Nd4j.setDefaultDataTypes(DataType.FLOAT, DataType.FLOAT);
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.INT64, 6, 3);
        SDVariable nm = new NormMax(sd, x, false, new long[]{1}).outputVariable();
        nm.rename("nm");
        sd.setOutputs("nm");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.createFromArray(new long[]{
                16_777_217L, -3L, 123456L,
                5L, -9_007_199_254_740_993L, 7L,
                4_611_686_018_427_387_905L, 2L, -1L,
                3_000_000_001L, -2_999_999_999L, 12L,
                Long.MIN_VALUE, 5L, 7L,
                33_554_433L, 33_554_431L, -33_554_435L
        }).reshape(6, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, "nm");
        assertEquals(DataType.FLOAT, expected.get("nm").dataType());
        assertEquals(16_777_216f, expected.get("nm").getFloat(0),
                "test did not exercise a winner a float32 rounds");
        Map<String, INDArray> actual = runDsp(sd, inputs, "nm");
        assertOutputsExactFloating("testNormMaxInt64CompiledWideIntegerFloatingAccumulator", expected, actual);
        assertRanInOpenVino("testNormMaxInt64CompiledWideIntegerFloatingAccumulator", sd.dsp());
    }

    // ── ARGMAX/ARGMIN build over a possibly-dynamic REDUCE data operand ────────────────────────

    /**
     * {@code reduceKept}'s index-monoid (ARGMAX/ARGMIN) flatten-merge (OpenVinoKernelExprLane.cpp)
     * builds its Transpose/Reshape flatten target and its reshape-back target from the data
     * operand's own live {@code ShapeOf} through {@code Gather}/{@code ReduceProd}/{@code Concat},
     * never a build-time literal, so an OV-dynamic axis admits and compiles exactly like a static
     * one (ADR-0141 admission/build parity). This case carries the dynamic axis on a KEPT
     * position: {@code a}/{@code b} are rank-2 placeholders with a dynamic leading dimension,
     * {@code cat} concatenates them on that dynamic axis 0, and {@code argmax} reduces the
     * trailing, static axis 1 -- so axis 0 (kept, size 1 after keepdims) is the one OpenVINO
     * marks dynamic. Values include a tie (two equal maxima in one row, which must resolve to the
     * lower index) and a NaN (the first NaN in a row is the selected index, ADR-0182).
     * The same compiled plan is then re-run with a different concrete extent for that dynamic
     * axis, proving the compiled OpenVINO lane -- not just the admission decision -- holds across
     * a shape it was not first compiled against.
     */
    @Test
    void testArgMaxDynamicKeptAxisAdmittedAndCompiled() {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.placeHolder("a", DataType.FLOAT, -1, 4);
        SDVariable b = sd.placeHolder("b", DataType.FLOAT, -1, 4);
        SDVariable cat = sd.concat("cat", 0, a, b);
        SDVariable am = sd.argmax("am", cat, 1L);

        Map<String, INDArray> inputs3 = new LinkedHashMap<>();
        inputs3.put("a", castArray(new double[]{
                5.0, 5.0, 1.0, 2.0,
                Double.NaN, 3.0, 3.0, 1.0,
                1.0, 2.0, 3.0, Double.NaN
        }, DataType.FLOAT, 3, 4));
        inputs3.put("b", castArray(new double[]{
                4.0, 1.0, 1.0, 4.0,
                2.0, Double.NaN, 5.0, 5.0
        }, DataType.FLOAT, 2, 4));

        Map<String, INDArray> expected3 = runEager(sd, inputs3, "am");
        Map<String, INDArray> actual3 = runDsp(sd, inputs3, "am");
        assertOutputsExactInteger("testArgMaxDynamicKeptAxisAdmittedAndCompiled", expected3, actual3);
        assertRanInOpenVino("testArgMaxDynamicKeptAxisAdmittedAndCompiled", sd.dsp());

        DspHandle handle = sd.dsp();
        Map<String, INDArray> inputs5 = new LinkedHashMap<>();
        inputs5.put("a", castArray(new double[]{
                7.0, 1.0, 7.0, 2.0,
                Double.NaN, Double.NaN, 6.0, 1.0,
                3.0, 3.0, 2.0, 1.0,
                1.0, 2.0, 3.0, 4.0,
                4.0, 3.0, 2.0, 1.0
        }, DataType.FLOAT, 5, 4));
        inputs5.put("b", castArray(new double[]{
                1.0, 1.0, 1.0, Double.NaN
        }, DataType.FLOAT, 1, 4));
        Map<String, INDArray> expected5 = runEager(sd, inputs5, "am");
        Map<String, INDArray> actual5 = DspPlanCompilation.executeUntilLaneExecuted(handle,
                () -> sd.output(inputs5, "am"),
                "testArgMaxDynamicKeptAxisAdmittedAndCompiled: second extent");
        assertOutputsExactInteger("testArgMaxDynamicKeptAxisAdmittedAndCompiled (second extent)",
                expected5, actual5);
        assertRanInOpenVino("testArgMaxDynamicKeptAxisAdmittedAndCompiled (second extent)", handle);
    }

    /**
     * Transitive case of the same build path: the dynamic concat does not feed ARGMIN directly,
     * it feeds an elementwise op first ({@code abs}), and ARGMIN's data operand is that
     * elementwise result. {@code ovSegmentMayBeDynamic} forward-propagates through slot wiring
     * the way OpenVINO's own shape inference propagates a dynamic dimension forward through
     * {@code ov::Node}, so the elementwise op's output is still OV-dynamic on the kept axis, and
     * {@code reduceKept} still builds its Reshape targets from a live {@code ShapeOf} rather than
     * a literal. Values again include ties (equal magnitudes of opposite sign) and a NaN (which
     * {@code abs} propagates unchanged and whose first occurrence in a row is the selected index,
     * ADR-0182).
     */
    @Test
    void testArgMinTransitiveDynamicKeptAxisAdmittedAndCompiled() {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.placeHolder("a", DataType.FLOAT, -1, 4);
        SDVariable b = sd.placeHolder("b", DataType.FLOAT, -1, 4);
        SDVariable cat = sd.concat("cat", 0, a, b);
        SDVariable absCat = sd.math().abs(cat);
        SDVariable amn = sd.argmin("amn", absCat, 1L);

        Map<String, INDArray> inputs3 = new LinkedHashMap<>();
        inputs3.put("a", castArray(new double[]{
                -5.0, 5.0, 1.0, -1.0,
                Double.NaN, -2.0, 2.0, 0.5,
                -3.0, Double.NaN, 3.0, -0.5
        }, DataType.FLOAT, 3, 4));
        inputs3.put("b", castArray(new double[]{
                -1.0, -1.0, 1.0, 1.0,
                Double.NaN, 4.0, -4.0, 2.0
        }, DataType.FLOAT, 2, 4));

        Map<String, INDArray> expected3 = runEager(sd, inputs3, "amn");
        Map<String, INDArray> actual3 = runDsp(sd, inputs3, "amn");
        assertOutputsExactInteger("testArgMinTransitiveDynamicKeptAxisAdmittedAndCompiled", expected3, actual3);
        assertRanInOpenVino("testArgMinTransitiveDynamicKeptAxisAdmittedAndCompiled", sd.dsp());

        DspHandle handle = sd.dsp();
        Map<String, INDArray> inputs5 = new LinkedHashMap<>();
        inputs5.put("a", castArray(new double[]{
                -2.0, 2.0, 1.0, -1.0,
                Double.NaN, Double.NaN, 3.0, -3.0,
                1.0, -1.0, 2.0, -2.0,
                4.0, -4.0, 1.0, -1.0,
                -3.0, 3.0, 2.0, -2.0
        }, DataType.FLOAT, 5, 4));
        inputs5.put("b", castArray(new double[]{
                1.0, -1.0, Double.NaN, 2.0
        }, DataType.FLOAT, 1, 4));
        Map<String, INDArray> expected5 = runEager(sd, inputs5, "amn");
        Map<String, INDArray> actual5 = DspPlanCompilation.executeUntilLaneExecuted(handle,
                () -> sd.output(inputs5, "amn"),
                "testArgMinTransitiveDynamicKeptAxisAdmittedAndCompiled: second extent");
        assertOutputsExactInteger("testArgMinTransitiveDynamicKeptAxisAdmittedAndCompiled (second extent)",
                expected5, actual5);
        assertRanInOpenVino("testArgMinTransitiveDynamicKeptAxisAdmittedAndCompiled (second extent)", handle);
    }

    /**
     * Same build path with the dynamic axis on the REDUCED position instead of a kept one:
     * {@code a}/{@code b} are rank-2 placeholders with a dynamic trailing dimension, {@code cat}
     * concatenates them on that dynamic axis 1, and both {@code argmax} and {@code argmin} reduce
     * exactly that axis. {@code reduceKept}'s flatten-merge computes the merged reduced-axis
     * count via {@code ReduceProd} over a {@code Gather} of the live shape at the reduced axes,
     * so a dynamic reduced axis takes the identical code path as a dynamic kept one. Values
     * include a tie, a NaN, and a fully-tied row, for both reductions on the same graph.
     */
    @Test
    void testArgMaxArgMinDynamicReducedAxisAdmittedAndCompiled() {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.placeHolder("a", DataType.FLOAT, 4, -1);
        SDVariable b = sd.placeHolder("b", DataType.FLOAT, 4, -1);
        SDVariable cat = sd.concat("cat", 1, a, b);
        SDVariable am = sd.argmax("am", cat, 1L);
        SDVariable amn = sd.argmin("amn", cat, 1L);

        Map<String, INDArray> inputs3 = new LinkedHashMap<>();
        inputs3.put("a", castArray(new double[]{
                5.0, 5.0, 1.0,
                Double.NaN, 3.0, 3.0,
                2.0, 2.0, 2.0,
                4.0, Double.NaN, 4.0
        }, DataType.FLOAT, 4, 3));
        inputs3.put("b", castArray(new double[]{
                2.0, 3.0,
                1.0, 0.0,
                2.0, 2.0,
                1.0, 1.0
        }, DataType.FLOAT, 4, 2));

        Map<String, INDArray> expected3 = runEager(sd, inputs3, "am", "amn");
        Map<String, INDArray> actual3 = runDsp(sd, inputs3, "am", "amn");
        assertOutputsExactInteger("testArgMaxArgMinDynamicReducedAxisAdmittedAndCompiled", expected3, actual3);
        assertRanInOpenVino("testArgMaxArgMinDynamicReducedAxisAdmittedAndCompiled", sd.dsp());

        DspHandle handle = sd.dsp();
        Map<String, INDArray> inputs5 = new LinkedHashMap<>();
        inputs5.put("a", castArray(new double[]{
                1.0, 7.0, 7.0, 2.0, 1.0,
                Double.NaN, 6.0, Double.NaN, 1.0, 6.0,
                3.0, 3.0, 2.0, 1.0, 3.0,
                4.0, 3.0, 2.0, 1.0, 4.0
        }, DataType.FLOAT, 4, 5));
        inputs5.put("b", castArray(new double[]{
                1.0,
                Double.NaN,
                2.0,
                4.0
        }, DataType.FLOAT, 4, 1));
        Map<String, INDArray> expected5 = runEager(sd, inputs5, "am", "amn");
        Map<String, INDArray> actual5 = DspPlanCompilation.executeUntilLaneExecuted(handle,
                () -> sd.output(inputs5, "am", "amn"),
                "testArgMaxArgMinDynamicReducedAxisAdmittedAndCompiled: second extent");
        assertOutputsExactInteger("testArgMaxArgMinDynamicReducedAxisAdmittedAndCompiled (second extent)",
                expected5, actual5);
        assertRanInOpenVino("testArgMaxArgMinDynamicReducedAxisAdmittedAndCompiled (second extent)", handle);
    }

    // ── shared NaN-mask predicate regression (ADR-0141) ──────

    /**
     * {@code reduceKept}'s ARGMAX/ARGMIN monoid (OpenVinoKernelExprLane.cpp) and
     * {@code MlxKernelExprLane.cpp}'s own ARGMAX/ARGMIN both build "mask the reduced values to a
     * +-infinity identity where NaN, pick, then first-NaN override (ADR-0182)" -- a construction that is
     * only meaningful for a dtype that can carry NaN (a real/floating dtype). MLX's branch built
     * that float identity <em>unconditionally</em>, even for an integer dtype, silently promoting
     * the whole reduction into float32 arithmetic -- exact only for integers up to 2^24. This test
     * is this lane's regression guard that both lanes now ask the identical, single-source
     * question ({@code kernelspec::reduceMonoidNanMaskApplies} in KernelTemplates.h) rather than
     * re-deriving "does this dtype have NaN" per branch, the way the bug was introduced.
     *
     * <p>OpenVINO's own ARGMAX/ARGMIN branch already asked the right question before this fix
     * ({@code flat.get_element_type().is_real()}). A RUNTIME INT64 operand never reaches it,
     * though: the pinned OpenVINO 2026.0.0 CPU plugin rewrites every i64 (and u64) tensor to i32
     * unconditionally (intel_cpu transformation_pipeline.cpp, get_convert_precisions' {i64, i32}
     * entry fed to ov::pass::ConvertPrecision -- no hint or property keeps i64; inference_precision
     * only selects among float types), so an INT64 value is exact there only when it fits INT32.
     * The lane states exactly that (holdsBoundedInput(INT64, INT32)), and central admission can
     * prove it only for keyed values (a graph constant or an external shape control); a
     * placeholder's values are not part of the compiled artifact, so the lane emits no primitive,
     * declines the op and the native op runs it. The values chosen (16777216 = 2^24, exactly
     * float32-representable, and 16777217 = 2^24+1, which rounds to 16777216 in float32) are
     * where a float32-domain comparison would make two distinct int64 values collide; native's
     * answer is asserted against the ground truth below.
     */
    @Test
    void testArgMaxArgMinInt64RuntimeOperandDeclinedWithNativeParity() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.INT64, 2, 4);
        SDVariable am = sd.argmax("am", x, 1L);
        SDVariable amn = sd.argmin("amn", x, 1L);

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        // row0: distinct values straddling float32's exact-integer boundary, no tie.
        // row1: an explicit tie AT the boundary value, plus a small, far-away minimum.
        inputs.put("x", castArray(new double[]{
                16777216.0, 16777217.0, 5.0, 3.0,
                16777217.0, 16777216.0, 20.0, 16777217.0
        }, DataType.INT64, 2, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, "am", "amn");
        Map<String, INDArray> actual = runDsp(sd, inputs, "am", "amn");

        assertOutputsExactInteger("testArgMaxArgMinInt64RuntimeOperandDeclinedWithNativeParity", expected, actual);
        assertEveryOperationDeclined("testArgMaxArgMinInt64RuntimeOperandDeclinedWithNativeParity", sd.dsp());

        // Ground truth for the eager reference the declined plan must match: row0's true max is 16777217 (index 1), strictly greater than
        // 16777216 (index 0) -- a float32-domain comparison that rounded both to 16777216 would
        // instead see a tie and could return index 0. row0's true min is 3 (index 3). row1 ties
        // at 16777217 across index 0 and index 3, so argmax must pick the FIRST occurrence
        // (index 0); row1's true min is 20 (index 2), far from the float32 boundary.
        assertEquals(1L, expected.get("am").getLong(0),
                "row0 argmax: true max is 16777217 at index 1, not a tie with 16777216 at index 0");
        assertEquals(3L, expected.get("amn").getLong(0), "row0 argmin: true min is 3 at index 3");
        assertEquals(0L, expected.get("am").getLong(1), "row1 argmax: tied at 16777217, must pick first index 0");
        assertEquals(2L, expected.get("amn").getLong(1), "row1 argmin: true min is 20 at index 2");
    }
}
