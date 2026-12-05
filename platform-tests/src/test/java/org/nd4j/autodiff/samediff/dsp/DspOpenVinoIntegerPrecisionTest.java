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
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * DSP + OpenVINO integer-precision isolation tests.
 *
 * <p>The OpenVINO CPU plugin's ConvertPrecision pass folds INT64/UINT64/UINT32/
 * INT16/UINT16 storage down to INT32 and DOUBLE down to FLOAT32 internally.
 * The following holds (ADR-0141 #49):
 * <ul>
 *   <li>Add/Sub/Mul/bitwise/shift on LONG/UINT64 truncate to INT32 internally,
 *       compute, then sign-extend back — wraps at 2^32 instead of 2^64.</li>
 *   <li>{@code ov::op::v4::Range} saturates at INT32_MAX for any output value
 *       {@literal >=} 2^31 regardless of the declared output element type —
 *       including UINT32, whose valid range genuinely extends past 2^31 (unlike
 *       INT/SHORT/UINT16/BOOL, which cannot represent a value that large at
 *       all), so this is a defect in Range's own arithmetic, not a dtype-signed
 *       reinterpretation quirk.</li>
 *   <li>{@code ov::op::v0::Convert} from any floating source to any integer
 *       destination does not implement the native float-to-integer cast
 *       contract (NaN{@literal ->}0, truncate, saturate per width,
 *       {@literal +-}inf saturate) for
 *       NaN/{@literal +-}inf/out-of-range-magnitude sources. This is NOT a
 *       widening/reinterpretation side effect: FLOAT{@literal ->}INT (no width
 *       change, no reinterpretation at all) is equally broken for these
 *       values — the defect is in Convert's float-{@literal >}int lowering
 *       itself. OpenVinoGraphBackend's cast arm compensates with an exact
 *       Select/Less/GreaterEqual/NotEqual/Convert composition (measured via
 *       {@code check_convert_composed} in the same probe) for every
 *       (FLOAT32,HALF,BF16){@literal x}(INT8,UINT8,INT16,UINT16) pair — all
 *       proven bit-exact. The plugin holds a UINT32 value as INT32 bits and
 *       saturates a folded UINT32 constant at or above 2^31, so a 32-bit
 *       destination gets its own measured-exact composition instead: INT32
 *       clamps below 2^31 and subtracts the overflow flag, UINT32 converts
 *       the two halves of its range separately and ORs an all-ones mask in
 *       on overflow, with constant folding disabled on every UINT32 Convert.
 *       UINT32 to a real type converts the high and low 16 bits separately,
 *       which rounds once.</li>
 *   <li>The plugin computes INT32 Divide, every comparison and a Select fused
 *       with one in FLOAT32, so values past 2^24 round, and it holds
 *       INT16/UINT16 values in INT32 without wrapping them. An INTEGRAL body
 *       therefore computes on an INT32 carrier with measured-exact
 *       compositions (high/low-half comparisons, explicit wraps). A 32-bit
 *       divide pinned to OpenVINO is measured bit-exact and compiled.</li>
 *   <li>{@code ov::op::v8::Gather}/{@code GatherND} return all-zero for every
 *       output position once their data operand's own element count exceeds
 *       INT32_MAX (2^31-1), regardless of which index is requested — even
 *       index 0. An elementwise Add and a Reshape over the identical element
 *       count are exact, so this is specific to the gather family's own
 *       index/offset table, not a general large-tensor bug. Keyed purely on
 *       the data operand's own shape, never on the op's name.</li>
 * </ul>
 *
 * <p>Every graph here is one op, so each case pins the plan's segments to
 * OpenVINO after its first run (placement does not depend on AUTO's
 * competitive choice, and the lane declares lone ranges profitable) and
 * asserts that the DSP output is bit-exact with the EAGER (native) output. The lane is a
 * vendor op list (ADR-0184): it composes nothing natively and supplies no
 * native region, so each case has one of two stated outcomes. Either the lane
 * maps the op onto opset ops in a measured-exact form (every slot of the
 * pinned segment is compiled into the OpenVINO graph), or the opset has no
 * exact op for the type and the lane declines the slot, which then runs
 * natively outside the island (the pin is refused for a segment that holds no
 * island, and no audited slot reports as compiled). The cases the plugin
 * measures broken on its own (the list above) are the ones that prove this: a
 * value the plugin cannot compute exactly is never silently wrong.
 *
 * <p>Run a single test:
 * <pre>
 * cd platform-tests && mvn test \
 *   -Dtest=DspOpenVinoIntegerPrecisionTest#testInt64AddCrossing2pow31 \
 *   -Dbackend.artifactId=nd4j-native \
 *   2>&1 | tee /tmp/ov-int-precision.log
 * </pre>
 */
@Slf4j
@DisplayName("DSP OpenVINO Integer Precision Isolation Tests")
@Tag("dsp")
public class DspOpenVinoIntegerPrecisionTest {

    private static final int WARMUP_ITERS = 2;
    private static final int FROZEN_ITERS = 5;
    private static final String OPENVINO = "OpenVINO";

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
    }

    @AfterEach
    void tearDown() {
        if (diagnosticsProperties != null) {
            diagnosticsProperties.close();
            diagnosticsProperties = null;
        }
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    // ── Helpers ─────────────────────────────────────────────────────────────

    /** Run the graph in EAGER mode (no DSP) to get the reference output. */
    private Map<String, INDArray> runEager(SameDiff sd, Map<String, INDArray> inputs, String... outputs) {
        sd.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            return sd.output(inputs, outputs);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(true);
        }
    }

    /** First AUTO-mode DSP run; the plan's segments exist once it returns. */
    private static Map<String, INDArray> firstDspRun(SameDiff sd, Map<String, INDArray> inputs, String... outputs) {
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        InferenceSession.setDynamicShapePlanEnabled(true);
        return sd.output(inputs, outputs);
    }

    /**
     * The output of a pinned run and, when the lane admitted no slot of a
     * segment, the refusal the pin answered with ({@code null} when every
     * segment was pinned).
     */
    private static final class PinnedRun {
        final Map<String, INDArray> output;
        final String pinRefusal;

        PinnedRun(Map<String, INDArray> output, String pinRefusal) {
            this.output = output;
            this.pinRefusal = pinRefusal;
        }
    }

    /**
     * Run the graph in AUTO mode with every segment pinned to OpenVINO after
     * the first run, WARMUP_ITERS + FROZEN_ITERS runs in all. A segment whose
     * slots the lane declines holds no island, so its pin is refused ("does not
     * admit the segment", never a profitability refusal): the refusal is
     * returned, never swallowed, and the segment runs natively for the rest of
     * the run.
     */
    private PinnedRun runDspPinned(String testName, SameDiff sd, Map<String, INDArray> inputs, String... outputs) {
        Map<String, INDArray> result = firstDspRun(sd, inputs, outputs);
        DspHandle handle = sd.dsp();
        assertTrue(handle.numSegments() > 0, testName + ": no DSP segment was compiled");
        handle.setBackendPriority(OPENVINO);
        assertTrue(handle.availableBackends().contains(OPENVINO),
                testName + ": OpenVINO lane unavailable: " + handle.availableBackends());
        String refusal = null;
        for (int i = 0; i < handle.numSegments(); i++) {
            try {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, OPENVINO);
                handle.invalidateSegmentCache(i);
            } catch (IllegalStateException declined) {
                String message = String.valueOf(declined.getMessage());
                assertTrue(message.contains("does not admit the segment"),
                        testName + ": wrong pin refusal: " + message);
                assertFalse(message.contains("not worth compiling"),
                        testName + ": a pinned segment declined on profitability: " + message);
                refusal = message;
            }
        }
        for (int i = 1; i < WARMUP_ITERS + FROZEN_ITERS; i++) {
            result = sd.output(inputs, outputs);
        }
        return new PinnedRun(result, refusal);
    }

    /**
     * The pinned run of a case the lane maps onto the opset: every segment must
     * be pinned, so a lane that declines the case fails here with the pin's own
     * refusal.
     */
    private Map<String, INDArray> runDsp(SameDiff sd, Map<String, INDArray> inputs, String... outputs) {
        PinnedRun run = runDspPinned("runDsp", sd, inputs, outputs);
        assertTrue(run.pinRefusal == null,
                "the lane declined a case it maps onto the opset: " + run.pinRefusal);
        return run.output;
    }

    /**
     * The lane declined the op (ADR-0184): the opset has no exact op for it, so
     * the slot never compiles into an OpenVINO graph. Either the pin was refused
     * for the segment that holds no island, or the op's audit entry reports it
     * native-handled with a stated reason. Either way the op never reports as
     * compiled, and the caller asserts the value, computed by the native op
     * outside the island, is bit-exact with eager.
     */
    private void assertDeclinedByOpenVino(String testName, PinnedRun run, DspHandle handle, String opName) {
        boolean audited = false;
        for (int i = 0; i < handle.numSegments(); i++) {
            String json = handle.segmentCompilationAudit(i);
            if (json == null || json.isEmpty()) continue;
            JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
            for (JsonElement entry : audit.getAsJsonArray("operations")) {
                JsonObject op = entry.getAsJsonObject();
                if (!opName.equals(op.get("opName").getAsString())) continue;
                audited = true;
                assertFalse(op.get("wasCompiled").getAsBoolean(),
                        testName + ": a slot the opset has no exact op for compiled on OpenVINO: " + json);
                if (run.pinRefusal != null) continue;
                assertTrue(op.get("isNativeHandled").getAsBoolean(),
                        testName + ": a declined slot is not native-handled: " + json);
                String reason = op.has("reason") ? op.get("reason").getAsString() : "";
                assertFalse(reason.isEmpty(), testName + ": a declined slot states no reason: " + json);
            }
        }
        assertTrue(run.pinRefusal != null || audited,
                testName + ": the declined op has neither a pin refusal nor an audit entry");
    }

    /**
     * A case whose outcome is the lane's own decision (ADR-0184): the lane maps
     * it onto the opset, and every slot of the pinned segment is compiled, or it
     * declines it, and the slot runs natively outside the island. A silently
     * wrong value is neither: the caller asserts the output is bit-exact with
     * eager whichever way the lane decided.
     */
    private void assertMappedOrDeclinedByOpenVino(String testName, PinnedRun run, DspHandle handle, String opName) {
        if (run.pinRefusal != null) {
            assertDeclinedByOpenVino(testName, run, handle, opName);
        } else {
            assertRanInOpenVino(testName, handle);
        }
    }

    /**
     * Raw-bit (exact-integer) comparison: every element's {@code getLong()} must match
     * exactly. Used for every integer-dtype output in this file — tolerance-based
     * comparison would mask precisely the wraparound/saturation defects under test.
     */
    private void assertOutputsExactInteger(String testName,
                                            Map<String, INDArray> expected,
                                            Map<String, INDArray> actual) {
        for (String key : expected.keySet()) {
            INDArray exp = expected.get(key);
            INDArray act = actual.get(key);
            assertNotNull(act, testName + ": missing output '" + key + "' from DSP run");
            assertTrue(exp.equalShapes(act),
                    String.format("%s output '%s': shape mismatch — expected %s got %s",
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
     * Raw-bit (exact-double) comparison for DOUBLE outputs: must not be silently
     * downcast to float32 precision internally.
     */
    private void assertOutputsExactDouble(String testName,
                                           Map<String, INDArray> expected,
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

    /** Confirms the op was genuinely composed/mapped into the OpenVINO graph. */
    private void assertRanInOpenVino(String testName, DspHandle handle) {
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
                testName + ": op should have composed/mapped directly into OpenVINO — this dtype "
                        + "combination is measured bit-exact, so a native fallback means admission has "
                        + "become over-conservative. Audit: " + audit);
    }

    /**
     * Builds an INDArray of {@code targetType} whose raw bit patterns are exactly the
     * given longs (e.g. a UINT32 value {@literal >=} 2^31, expressed as its unsigned
     * value in a Java long, narrows down keeping the low 32 bits intact).
     */
    private static INDArray fromLongBits(long[] values, DataType targetType) {
        if (targetType == DataType.UINT64) {
            // Each long is the word itself: 2^63..2^64-1 are negative Java longs, and DataBuffer.put(long, long)
            // stores them as unsigned bits (ULongIndexer.toBigInteger), which no LONG -> UINT64 cast is asked to do.
            INDArray words = Nd4j.create(DataType.UINT64, values.length);
            for (int i = 0; i < values.length; i++)
                words.data().put(i, values[i]);
            return words;
        }
        try (INDArray wide = Nd4j.createFromArray(values.clone())) {
            return targetType == DataType.LONG ? wide.dup() : wide.castTo(targetType);
        }
    }

    // ── Tests ───────────────────────────────────────────────────────────────

    /**
     * LONG (INT64) Add crossing 2^31: the plugin's own Add is measured broken
     * (truncates to INT32 internally, computes, sign-extends back), and it runs
     * no 8-byte Eltwise at all, so the opset has no exact Add for the type and
     * the lane declines the slot. Pinned to OpenVINO the op runs natively
     * outside the island and the result must still be bit-exact; no slot of it
     * may report as compiled.
     */
    @Test
    void testInt64AddCrossing2pow31() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.LONG, 2);
        SDVariable y = sd.placeHolder("y", DataType.LONG, 2);
        x.add("z", y);
        sd.setOutputs("z");

        long base = (1L << 31) - 10;
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", fromLongBits(new long[]{base, base + 5}, DataType.LONG));
        inputs.put("y", fromLongBits(new long[]{20, 20}, DataType.LONG));

        Map<String, INDArray> expected = runEager(sd, inputs, "z");
        PinnedRun run = runDspPinned("testInt64AddCrossing2pow31", sd, inputs, "z");
        assertOutputsExactInteger("testInt64AddCrossing2pow31", expected, run.output);
        assertDeclinedByOpenVino("testInt64AddCrossing2pow31", run, sd.dsp(), "add");
        assertTrue(expected.get("z").getLong(0) >= (1L << 31),
                "test did not actually exercise a value >= 2^31");
    }

    /**
     * UINT32 Add crossing 2^31: measured EXACT (bit-identical under signed
     * reinterpretation) — OpenVINO should compose/map this directly.
     */
    @Test
    void testUint32AddCrossing2pow31() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.UINT32, 2);
        SDVariable y = sd.placeHolder("y", DataType.UINT32, 2);
        x.add("z", y);
        sd.setOutputs("z");

        long base = (1L << 31) - 10;
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", fromLongBits(new long[]{base, base + 5}, DataType.UINT32));
        inputs.put("y", fromLongBits(new long[]{20, 20}, DataType.UINT32));

        Map<String, INDArray> expected = runEager(sd, inputs, "z");
        Map<String, INDArray> actual = runDsp(sd, inputs, "z");
        assertOutputsExactInteger("testUint32AddCrossing2pow31", expected, actual);
        assertTrue(expected.get("z").getLong(0) >= (1L << 31),
                "test did not actually exercise a value >= 2^31");

        assertRanInOpenVino("testUint32AddCrossing2pow31", sd.dsp());
    }

    /**
     * UINT32 Add crossing 2^32 (wraparound): measured EXACT (both backends wrap
     * mod 2^32 identically) — OpenVINO should compose/map this directly.
     */
    @Test
    void testUint32AddCrossing2pow32Wraparound() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.UINT32, 2);
        SDVariable y = sd.placeHolder("y", DataType.UINT32, 2);
        x.add("z", y);
        sd.setOutputs("z");

        long base = (1L << 32) - 10; // 4294967286, a valid UINT32 value
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", fromLongBits(new long[]{base, base}, DataType.UINT32));
        inputs.put("y", fromLongBits(new long[]{20, 5}, DataType.UINT32));

        Map<String, INDArray> expected = runEager(sd, inputs, "z");
        Map<String, INDArray> actual = runDsp(sd, inputs, "z");
        assertOutputsExactInteger("testUint32AddCrossing2pow32Wraparound", expected, actual);
        assertEquals(10L, expected.get("z").getLong(0), "test did not actually exercise wraparound past 2^32");

        assertRanInOpenVino("testUint32AddCrossing2pow32Wraparound", sd.dsp());
    }

    /**
     * LONG (INT64) -> INT cast wrap: native keeps the low 32 bits, but OpenVINO CPU
     * computes i64 in 32 bits and narrows a graph input's values to it before any
     * op runs, so the plugin's own Convert of an INT64 placeholder is not exact.
     * Pinned to OpenVINO the cast must still be bit-exact: the lane maps it onto
     * the opset with the i64 input held exactly (every slot compiled), or it
     * declines the 64-bit slot and the cast runs natively outside the island.
     */
    @Test
    void testInt64ToInt32CastWrap() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.LONG, 2);
        sd.castTo("z", x, DataType.INT);
        sd.setOutputs("z");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", fromLongBits(new long[]{(1L << 32) + 7, (1L << 33) - 1}, DataType.LONG));

        Map<String, INDArray> expected = runEager(sd, inputs, "z");
        PinnedRun run = runDspPinned("testInt64ToInt32CastWrap", sd, inputs, "z");
        assertOutputsExactInteger("testInt64ToInt32CastWrap", expected, run.output);
        assertMappedOrDeclinedByOpenVino("testInt64ToInt32CastWrap", run, sd.dsp(), "cast");
        assertEquals(-1L, expected.get("z").getLong(1), "test did not actually exercise a wrapping narrow");
    }

    /** Every target the OpenVINO lane admits for a CONVERT out of a 64-bit integer (admitOpenVinoNodePolicy). */
    private static final DataType[] CONVERT_ONLY_TARGETS = {DataType.FLOAT, DataType.HALF, DataType.BOOL,
            DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16, DataType.INT, DataType.UINT32};

    /** LONG values: past 2^31 and 2^53, RNE ties in f32 (2^24+3) and f16 (2049), the f16 overflow edge
     *  (65519 / 65520), wraps that differ from a clamp (2^32+200, 2^40, -129), -5 (true as BOOL) and the extremes. */
    private static final long[] CONVERT_ONLY_LONG_VALUES = {0, 1, -5, (1L << 31) + 1, 1L << 40, -(1L << 40) - 3,
            (1L << 53) + 1, (1L << 24) + 3, (1L << 32) + 200, -129, (1L << 33) - 1, 2049, -2049, 65519, 65520,
            Long.MIN_VALUE, Long.MIN_VALUE + 127, Long.MAX_VALUE};

    /** UINT64 values as their bit patterns: at and above 2^63, where a signed and an unsigned reading of the same
     *  word differ (2^63, 2^63+1, 2^64-1), an f32 RNE tie above 2^63 (2^63+3*2^39 rounds up to 2^63+2^41; 2^63+2^39
     *  rounds down to 2^63), and the LONG-side edges below 2^63. */
    private static final long[] CONVERT_ONLY_UINT64_BITS = {0, 1, 5, (1L << 31) + 1, (1L << 32) + 1, 1L << 40,
            (1L << 53) + 1, (1L << 24) + 3, (1L << 32) + 200, 2049, 65519, 65520, (1L << 62) + 1,
            Long.MIN_VALUE, Long.MIN_VALUE + 1, -1L, Long.MIN_VALUE + (1L << 39), Long.MIN_VALUE + 3 * (1L << 39)};

    /**
     * A cast out of a 64-bit integer whose only node on the 64-bit value is the plugin's Convert (not an
     * 8-byte Eltwise, which this plugin cannot execute): for every admitted (source, target) cell the lane
     * maps it, every slot compiled, and the result is bit-exact with eager. FLOAT and HALF are one rounding of
     * the exact value (ties included); BOOL is x != 0 (-5 is true, which the plugin's own clamping Convert gets
     * wrong); the 8/16/32-bit integers are static_cast's wrap.
     */
    @Test
    void testInt64ConvertOnlyCastsPast2pow31() {
        for (DataType target : CONVERT_ONLY_TARGETS) {
            assertConvertOnlyCast("LONG->" + target, DataType.LONG, target, CONVERT_ONLY_LONG_VALUES);
            assertConvertOnlyCast("UINT64->" + target, DataType.UINT64, target, CONVERT_ONLY_UINT64_BITS);
        }
    }

    private void assertConvertOnlyCast(String name, DataType source, DataType target, long[] values) {
        String testName = "testInt64ConvertOnlyCastsPast2pow31 " + name;
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", source, values.length);
        sd.castTo("z", x, target);
        sd.setOutputs("z");
        INDArray input = fromLongBits(values, source);
        for (int i = 0; i < values.length; i++)
            assertEquals(values[i], input.data().getLong(i),
                    testName + ": the " + source + " input does not hold the requested bits at element " + i);
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", input);
        Map<String, INDArray> expected = runEager(sd, inputs, "z");
        Map<String, INDArray> actual = runDsp(sd, inputs, "z");
        if (target.isFPType()) assertOutputsExactDouble(testName, expected, actual);
        else assertOutputsExactInteger(testName, expected, actual);
        assertRanInOpenVino(testName, sd.dsp());
    }

    /**
     * FLOAT -> INT Convert on NaN/+-inf/out-of-range magnitude: bare
     * {@code ov::op::v0::Convert} is measured broken for this even though INT
     * involves no width change or reinterpretation at all, but
     * OpenVinoGraphBackend's cast arm does not use bare Convert for a
     * real-source/integer-destination pair — it composes the exact
     * Select/Less/GreaterEqual/NotEqual/Convert chain implementing the native
     * float-to-integer cast contract (NaN{@literal ->}0, truncate, saturate
     * per width, {@literal +-}inf saturate), and FLOAT32->INT32 through that
     * composition is bit-exact (ADR-0141 #49). OpenVINO should
     * compose/map this directly.
     */
    @Test
    void testFloatToInt32SpecialValuesCast() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4);
        sd.castTo("z", x, DataType.INT);
        sd.setOutputs("z");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.createFromArray(new float[]{
                Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, 1e30f
        }));

        Map<String, INDArray> expected = runEager(sd, inputs, "z");
        Map<String, INDArray> actual = runDsp(sd, inputs, "z");
        assertOutputsExactInteger("testFloatToInt32SpecialValuesCast", expected, actual);
        assertEquals(0L, expected.get("z").getLong(0), "NaN must cast to 0");
        assertEquals((long) Integer.MAX_VALUE, expected.get("z").getLong(1), "+inf must saturate to INT32_MAX");
        assertEquals((long) Integer.MIN_VALUE, expected.get("z").getLong(2), "-inf must saturate to INT32_MIN");

        assertRanInOpenVino("testFloatToInt32SpecialValuesCast", sd.dsp());
    }

    /**
     * FLOAT -> UINT32 Convert on NaN/+-inf/out-of-range magnitude and on
     * in-range values at or above 2^31. The plugin holds UINT32 as INT32 bits,
     * so a clamp to UINT32_MAX through a Convert saturates near INT32_MAX and a
     * value at/above 2^31 comes out as 0x80000000; the lane's UINT32
     * composition moves [2^31, 2^32) down by 2^32 and selects -1 (UINT32_MAX's
     * bits) on overflow, all in f32 ahead of one Convert — OpenVINO should
     * compose/map this directly. The tail values sit on that composition's
     * edges: -0.0 and -0.5 (underflow vs truncation to 0), the largest f32
     * below 2^31 and below 2^32, 2^32 itself, and 2.5 (truncation).
     */
    @Test
    void testFloatToUint32SpecialValuesCast() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 13);
        sd.castTo("z", x, DataType.UINT32);
        sd.setOutputs("z");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.createFromArray(new float[]{
                Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, -3.7f,
                2147483648f, 3.0e9f, 1e30f,
                -0.0f, -0.5f, Math.nextDown(2147483648f), Math.nextDown(4294967296f), 4294967296f, 2.5f
        }));

        Map<String, INDArray> expected = runEager(sd, inputs, "z");
        Map<String, INDArray> actual = runDsp(sd, inputs, "z");
        assertOutputsExactInteger("testFloatToUint32SpecialValuesCast", expected, actual);
        assertEquals(0L, expected.get("z").getLong(0), "NaN must cast to 0");
        assertEquals(4294967295L, expected.get("z").getLong(1), "+inf must saturate to UINT32_MAX");
        assertEquals(0L, expected.get("z").getLong(2), "-inf must saturate to 0");
        assertEquals(1L << 31, expected.get("z").getLong(4), "2^31 must cast exactly");
        assertEquals(3_000_000_000L, expected.get("z").getLong(5), "3e9 must cast exactly");
        assertEquals(4294967295L, expected.get("z").getLong(6), "1e30 must saturate to UINT32_MAX");
        assertEquals(4294967040L, expected.get("z").getLong(10), "the largest f32 below 2^32 must cast exactly");
        assertEquals(4294967295L, expected.get("z").getLong(11), "2^32 must saturate to UINT32_MAX");

        assertRanInOpenVino("testFloatToUint32SpecialValuesCast", sd.dsp());
    }

    /**
     * UINT32 -> FLOAT Convert of values at or above 2^31: the plugin holds UINT32
     * as INT32 bits, so the lane converts the low 16 bits and the rest separately
     * and adds them, which rounds once like the native cast — OpenVINO should
     * compose/map this directly. The tail values are rounding ties and near-ties
     * on either side of 2^31 and below 2^32, where any second rounding shows.
     */
    @Test
    void testUint32ToFloatCastAbove2pow31() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.UINT32, 12);
        sd.castTo("z", x, DataType.FLOAT);
        sd.setOutputs("z");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", fromLongBits(new long[]{
                1L << 31, (1L << 32) - 1, 3_000_000_001L, 16_777_217L, 5L,
                (1L << 31) + 128, (1L << 31) + 384, (1L << 31) - 64, (1L << 32) - 128, (1L << 32) - 129,
                0x8000FFFFL, 0xFFFF0080L
        }, DataType.UINT32));

        Map<String, INDArray> expected = runEager(sd, inputs, "z");
        Map<String, INDArray> actual = runDsp(sd, inputs, "z");
        assertOutputsExactDouble("testUint32ToFloatCastAbove2pow31", expected, actual);
        assertEquals(2147483648.0, expected.get("z").getDouble(0), "2^31 must convert exactly");

        assertRanInOpenVino("testUint32ToFloatCastAbove2pow31", sd.dsp());
    }

    /**
     * FLOAT -> LONG (INT64) Convert on NaN/+-inf/out-of-range magnitude: the
     * plugin's own Convert is measured broken, and the exact saturating
     * composition selects on the 8-byte result, an Eltwise the plugin does not
     * run, so the opset has no exact form of the pair and the lane declines it
     * (openVinoUncomputableConversion). Pinned to OpenVINO the cast runs natively
     * outside the island and must still be bit-exact; it never reports as
     * compiled.
     */
    @Test
    void testFloatToInt64SpecialValuesCast() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3);
        sd.castTo("z", x, DataType.LONG);
        sd.setOutputs("z");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.createFromArray(new float[]{
                Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY
        }));

        Map<String, INDArray> expected = runEager(sd, inputs, "z");
        PinnedRun run = runDspPinned("testFloatToInt64SpecialValuesCast", sd, inputs, "z");
        assertOutputsExactInteger("testFloatToInt64SpecialValuesCast", expected, run.output);
        assertDeclinedByOpenVino("testFloatToInt64SpecialValuesCast", run, sd.dsp(), "cast");
        assertEquals(0L, expected.get("z").getLong(0), "NaN must cast to 0");
        assertEquals(Long.MAX_VALUE, expected.get("z").getLong(1), "+inf must saturate to INT64_MAX");
        assertEquals(Long.MIN_VALUE, expected.get("z").getLong(2), "-inf must saturate to INT64_MIN");
    }

    /**
     * FLOAT -> BYTE (INT8) Convert on NaN/+-inf/out-of-range magnitude: the
     * plugin's own Convert is measured broken. The lane maps the pair onto the
     * opset in the measured-exact saturating form, so pinned to OpenVINO the cast
     * must be bit-exact and every slot of the segment must be compiled.
     */
    @Test
    void testFloatToInt8SpecialValuesCast() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3);
        sd.castTo("z", x, DataType.BYTE);
        sd.setOutputs("z");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.createFromArray(new float[]{
                Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY
        }));

        Map<String, INDArray> expected = runEager(sd, inputs, "z");
        Map<String, INDArray> actual = runDsp(sd, inputs, "z");
        assertOutputsExactInteger("testFloatToInt8SpecialValuesCast", expected, actual);
        assertRanInOpenVino("testFloatToInt8SpecialValuesCast", sd.dsp());
        assertEquals(0L, expected.get("z").getLong(0), "NaN must cast to 0");
        assertEquals(127L, expected.get("z").getLong(1), "+inf must saturate to INT8_MAX");
        assertEquals(-128L, expected.get("z").getLong(2), "-inf must saturate to INT8_MIN");
    }

    /**
     * LONG (INT64) right-shift by counts 31..63: the plugin's own shift is measured
     * broken (INT64 truncates to INT32 internally, so a shift by 32 becomes a shift
     * by 0 mod 32), and the plugin runs no 8-byte Eltwise, so the opset has no
     * exact shift for the type and the lane declines the slot. Pinned to OpenVINO
     * the op runs natively outside the island and the result must still be
     * bit-exact; it never reports as compiled.
     */
    @Test
    void testInt64RightShiftBy31To63() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.LONG, 3);
        SDVariable shift = sd.placeHolder("shift", DataType.LONG, 3);
        sd.bitwise.rightShift("z", x, shift);
        sd.setOutputs("z");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", fromLongBits(new long[]{-1L, -1L, -1L}, DataType.LONG));
        inputs.put("shift", fromLongBits(new long[]{31, 32, 63}, DataType.LONG));

        Map<String, INDArray> expected = runEager(sd, inputs, "z");
        PinnedRun run = runDspPinned("testInt64RightShiftBy31To63", sd, inputs, "z");
        assertOutputsExactInteger("testInt64RightShiftBy31To63", expected, run.output);
        assertDeclinedByOpenVino("testInt64RightShiftBy31To63", run, sd.dsp(), "rshift_bits");
        // Arithmetic right shift of all-ones (-1) by any count is still -1.
        assertEquals(-1L, expected.get("z").getLong(0));
        assertEquals(-1L, expected.get("z").getLong(1));
        assertEquals(-1L, expected.get("z").getLong(2));
    }

    /**
     * LONG (INT64) Range crossing 2^31: the plugin's own {@code ov::op::v4::Range}
     * is measured broken (saturates at INT32_MAX for any output value
     * {@literal >=} 2^31 regardless of the declared element type), so the lane
     * never maps a range onto it. Pinned to OpenVINO the range must still be
     * bit-exact: the lane builds it from its fold-free iota constant (every slot
     * compiled), or declines the slot and the range runs natively outside the
     * island.
     */
    @Test
    void testInt64RangeCrossing2pow31() {
        SameDiff sd = SameDiff.create();
        double start = (1L << 31) - 5;
        double stop = (1L << 31) + 5;
        sd.range("z", start, stop, 1.0, DataType.LONG);
        sd.setOutputs("z");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        Map<String, INDArray> expected = runEager(sd, inputs, "z");
        PinnedRun run = runDspPinned("testInt64RangeCrossing2pow31", sd, inputs, "z");
        assertOutputsExactInteger("testInt64RangeCrossing2pow31", expected, run.output);
        assertMappedOrDeclinedByOpenVino("testInt64RangeCrossing2pow31", run, sd.dsp(), "range");
        INDArray expZ = expected.get("z");
        assertTrue(expZ.getLong(expZ.length() - 1) >= (1L << 31),
                "test did not actually exercise a value >= 2^31");
    }

    /**
     * UINT32 Range crossing 2^31: measured broken with the SAME saturate-at-
     * INT32_MAX signature as LONG Range. UINT32's own valid range genuinely extends
     * past 2^31 (unlike INT/SHORT/UINT16/BOOL), so this is not a signed-
     * reinterpretation quirk but a defect in Range's own arithmetic, so the lane
     * never maps a range onto it. Pinned to OpenVINO the range must still be
     * bit-exact: the lane builds it from its fold-free iota constant (every slot
     * compiled), or declines the slot and the range runs natively outside the
     * island.
     */
    @Test
    void testUint32RangeCrossing2pow31() {
        SameDiff sd = SameDiff.create();
        double start = (1L << 31) - 5;
        double stop = (1L << 31) + 5;
        sd.range("z", start, stop, 1.0, DataType.UINT32);
        sd.setOutputs("z");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        Map<String, INDArray> expected = runEager(sd, inputs, "z");
        PinnedRun run = runDspPinned("testUint32RangeCrossing2pow31", sd, inputs, "z");
        assertOutputsExactInteger("testUint32RangeCrossing2pow31", expected, run.output);
        assertMappedOrDeclinedByOpenVino("testUint32RangeCrossing2pow31", run, sd.dsp(), "range");
        INDArray expZ = expected.get("z");
        assertTrue(expZ.getLong(expZ.length() - 1) >= (1L << 31),
                "test did not actually exercise a value >= 2^31");
    }

    /**
     * Gather whose data operand's own element count exceeds INT32_MAX (2^31-1):
     * measured broken ({@code ov::op::v8::Gather}/{@code GatherND} return all-zero
     * for every output position past this threshold, regardless of which index is
     * requested — even index 0, so small in-range indices alone do not avoid it) —
     * so the central index-read program addresses such a table in INT64 (its
     * address graph fits INT32 only when the table does), a type the plugin
     * computes in 32 bits and runs no 8-byte Eltwise for. The lane declines the
     * slot (ADR-0184: a vendor op list supplies no native region), and the gather
     * runs natively outside the island. Uses BOOL storage, one byte and a type
     * OpenVINO holds exactly, so the data operand (just over 2 GiB) fits the
     * platform-tests off-heap budget and only its size decides the gather's
     * placement.
     */
    @Test
    void testGatherDataSizeExceeds2pow31ElementsRunsNative() {
        SameDiff sd = SameDiff.create();
        final long dataLen = (1L << 31) + 16L; // exceeds INT32_MAX elements
        SDVariable table = sd.placeHolder("table", DataType.BOOL, dataLen);
        SDVariable indices = sd.placeHolder("indices", DataType.INT32, 4);
        sd.gather("z", table, indices, 0);
        sd.setOutputs("z");

        try (INDArray data = Nd4j.create(DataType.BOOL, dataLen)) {
            long[] probeIdx = {0L, 1L, 1_000_000L, 2_000_000L};
            // A false probe between true ones catches an index read as another.
            int[] probeVal = {1, 0, 1, 1};
            for (int i = 0; i < probeIdx.length; i++) {
                data.putScalar(probeIdx[i], probeVal[i]);
            }

            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("table", data);
            inputs.put("indices", Nd4j.createFromArray(new int[]{
                    (int) probeIdx[0], (int) probeIdx[1], (int) probeIdx[2], (int) probeIdx[3]
            }));

            Map<String, INDArray> expected = runEager(sd, inputs, "z");
            PinnedRun run = runDspPinned("testGatherDataSizeExceeds2pow31ElementsRunsNative", sd, inputs, "z");
            assertOutputsExactInteger("testGatherDataSizeExceeds2pow31ElementsRunsNative", expected, run.output);
            for (int i = 0; i < probeIdx.length; i++) {
                assertEquals((long) probeVal[i], expected.get("z").getLong(i),
                        "eager gather did not return the probed value at probe " + i);
            }

            assertDeclinedByOpenVino("testGatherDataSizeExceeds2pow31ElementsRunsNative", run, sd.dsp(), "gather");
        }
    }

    /**
     * DOUBLE Add: the plugin's own Add is measured broken (it computes DOUBLE at
     * FLOAT32 precision). Pinned to OpenVINO the result must still keep full double
     * precision, bit for bit, and OpenVINO must own the segment.
     */
    @Test
    void testDoubleAddNotDownCastToFloat32() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 2);
        SDVariable y = sd.placeHolder("y", DataType.DOUBLE, 2);
        x.add("z", y);
        sd.setOutputs("z");

        // Chosen so the exact double-precision sum is not exactly representable in
        // float32 -- if OpenVINO (or anything else) rounds through float32
        // internally, the low-order bits of the true double sum are lost.
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.createFromArray(new double[]{1.0000000123456789, 123456789.123456789}));
        inputs.put("y", Nd4j.createFromArray(new double[]{2.0000000987654321, 987654321.987654321}));

        Map<String, INDArray> expected = runEager(sd, inputs, "z");
        Map<String, INDArray> actual = runDsp(sd, inputs, "z");
        assertOutputsExactDouble("testDoubleAddNotDownCastToFloat32", expected, actual);
        assertRanInOpenVino("testDoubleAddNotDownCastToFloat32", sd.dsp());
    }

    /**
     * UINT32 max/min and comparisons on values straddling 2^31: the plugin holds
     * UINT32 as INT32 bits and compares in FLOAT32, so a plain Maximum or Greater
     * orders 2^31 below 1 and merges values 2^24 apart. The lane orders the
     * high and low halves separately (measured exact) — OpenVINO should
     * compose/map these directly.
     */
    @Test
    void testUint32MaxMinCompareAbove2pow31() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.UINT32, 4);
        SDVariable y = sd.placeHolder("y", DataType.UINT32, 4);
        sd.math.max("mx", x, y);
        sd.math.min("mn", x, y);
        x.gt("gt", y);
        x.eq("eq", y);
        sd.setOutputs("mx", "mn", "gt", "eq");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", fromLongBits(new long[]{1L << 31, (1L << 32) - 1, 4_000_000_001L, 7L}, DataType.UINT32));
        inputs.put("y", fromLongBits(new long[]{1L, (1L << 32) - 2, 4_000_000_000L, 7L}, DataType.UINT32));

        Map<String, INDArray> expected = runEager(sd, inputs, "mx", "mn", "gt", "eq");
        Map<String, INDArray> actual = runDsp(sd, inputs, "mx", "mn", "gt", "eq");
        assertOutputsExactInteger("testUint32MaxMinCompareAbove2pow31", expected, actual);
        assertEquals(1L << 31, expected.get("mx").getLong(0), "2^31 must order above 1");
        assertEquals(1L, expected.get("gt").getLong(2), "values 1 apart past 2^31 must order");

        assertRanInOpenVino("testUint32MaxMinCompareAbove2pow31", sd.dsp());
    }

    /**
     * UINT32 right shift of values at or above 2^31: a logical shift, which the
     * plugin's INT32-held bits would sign-fill — OpenVINO should compose/map
     * this directly through the lane's masked shift.
     */
    @Test
    void testUint32RightShiftAbove2pow31() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.UINT32, 3);
        SDVariable shift = sd.placeHolder("shift", DataType.UINT32, 3);
        sd.bitwise.rightShift("z", x, shift);
        sd.setOutputs("z");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", fromLongBits(new long[]{(1L << 32) - 1, 1L << 31, (1L << 31) + 1}, DataType.UINT32));
        inputs.put("shift", fromLongBits(new long[]{1L, 31L, 4L}, DataType.UINT32));

        Map<String, INDArray> expected = runEager(sd, inputs, "z");
        Map<String, INDArray> actual = runDsp(sd, inputs, "z");
        assertOutputsExactInteger("testUint32RightShiftAbove2pow31", expected, actual);
        assertEquals((1L << 31) - 1, expected.get("z").getLong(0), "UINT32 right shift must be logical");
        assertEquals(1L, expected.get("z").getLong(1), "UINT32 right shift must be logical");

        assertRanInOpenVino("testUint32RightShiftAbove2pow31", sd.dsp());
    }

    /**
     * UINT32 division of values at or above 2^31: the plugin's own Divide computes
     * a 32-bit integer quotient in FLOAT32. Pinned to OpenVINO the quotient must
     * still be bit-exact and OpenVINO must own the segment.
     */
    @Test
    void testUint32DivExactWhenPinned() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.UINT32, 3);
        SDVariable y = sd.placeHolder("y", DataType.UINT32, 3);
        x.div("z", y);
        sd.setOutputs("z");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", fromLongBits(new long[]{(1L << 32) - 1, (1L << 31) + 1, 7L}, DataType.UINT32));
        inputs.put("y", fromLongBits(new long[]{2L, 3L, 2L}, DataType.UINT32));

        Map<String, INDArray> expected = runEager(sd, inputs, "z");
        Map<String, INDArray> actual = runDsp(sd, inputs, "z");
        assertOutputsExactInteger("testUint32DivExactWhenPinned", expected, actual);
        assertEquals((1L << 31) - 1, expected.get("z").getLong(0), "UINT32 quotient must be exact");

        assertRanInOpenVino("testUint32DivExactWhenPinned", sd.dsp());
    }

    /**
     * INT32 comparisons and max of values past 2^24: the plugin compares INT32
     * in FLOAT32, where 16777217 rounds to 16777216. The lane compares the high
     * and low halves separately (measured exact) — OpenVINO should compose/map
     * these directly.
     */
    @Test
    void testInt32CompareMaxPast2pow24() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.INT32, 3);
        SDVariable y = sd.placeHolder("y", DataType.INT32, 3);
        x.gt("gt", y);
        x.eq("eq", y);
        sd.math.max("mx", x, y);
        sd.setOutputs("gt", "eq", "mx");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.createFromArray(new int[]{16_777_217, 16_777_216, -16_777_217}));
        inputs.put("y", Nd4j.createFromArray(new int[]{16_777_216, 16_777_217, -16_777_216}));

        Map<String, INDArray> expected = runEager(sd, inputs, "gt", "eq", "mx");
        Map<String, INDArray> actual = runDsp(sd, inputs, "gt", "eq", "mx");
        assertOutputsExactInteger("testInt32CompareMaxPast2pow24", expected, actual);
        assertEquals(1L, expected.get("gt").getLong(0), "16777217 must order above 16777216");
        assertEquals(0L, expected.get("eq").getLong(0), "16777217 must not equal 16777216");

        assertRanInOpenVino("testInt32CompareMaxPast2pow24", sd.dsp());
    }

    /**
     * INT32 division of values past 2^24: the plugin's own Divide computes the
     * quotient in FLOAT32. Pinned to OpenVINO the quotient must still be bit-exact
     * and OpenVINO must own the segment.
     */
    @Test
    void testInt32DivExactWhenPinned() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.INT32, 3);
        SDVariable y = sd.placeHolder("y", DataType.INT32, 3);
        x.div("z", y);
        sd.setOutputs("z");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.createFromArray(new int[]{16_777_217, -16_777_217, 7}));
        inputs.put("y", Nd4j.createFromArray(new int[]{1, 3, 2}));

        Map<String, INDArray> expected = runEager(sd, inputs, "z");
        Map<String, INDArray> actual = runDsp(sd, inputs, "z");
        assertOutputsExactInteger("testInt32DivExactWhenPinned", expected, actual);
        assertEquals(16_777_217L, expected.get("z").getLong(0), "INT32 quotient must be exact");

        assertRanInOpenVino("testInt32DivExactWhenPinned", sd.dsp());
    }

    /**
     * INT16 overflow consumed by a later op in the same island: the plugin holds
     * INT16 in INT32 without wrapping, so 30000 + 30000 would reach the compare
     * as 60000 instead of -5536. The lane wraps every narrow result before it
     * leaves the slot (measured exact) — OpenVINO should compose/map both ops.
     */
    @Test
    void testInt16OverflowThenCompare() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.INT16, 3);
        SDVariable y = sd.placeHolder("y", DataType.INT16, 3);
        SDVariable z = x.add("z", y);
        z.lt("neg", y);
        sd.setOutputs("z", "neg");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.createFromArray(new short[]{30000, -30000, 100}));
        inputs.put("y", Nd4j.createFromArray(new short[]{30000, -30000, 100}));

        Map<String, INDArray> expected = runEager(sd, inputs, "z", "neg");
        Map<String, INDArray> actual = runDsp(sd, inputs, "z", "neg");
        assertOutputsExactInteger("testInt16OverflowThenCompare", expected, actual);
        assertEquals(-5536L, expected.get("z").getLong(0), "INT16 add must wrap");
        assertEquals(1L, expected.get("neg").getLong(0), "the wrapped sum must reach the compare");

        assertRanInOpenVino("testInt16OverflowThenCompare", sd.dsp());
    }

    /**
     * where() with a raw (non-BOOL) condition: the condition's truthiness is a
     * comparison of its own storage against zero, so the zero must be built in
     * the condition's type — a FLOAT condition holds -0.0 and NaN, a UINT32 one
     * 2^31, an INT32 one a value past 2^24. OpenVINO should compose/map each.
     */
    @Test
    void testWhereRawConditionTypes() {
        Map<DataType, INDArray> conditions = new LinkedHashMap<>();
        conditions.put(DataType.FLOAT, Nd4j.createFromArray(new float[]{0.0f, 0.5f, -0.0f, Float.NaN}));
        conditions.put(DataType.UINT32, fromLongBits(new long[]{0L, 1L << 31, 1L, 0L}, DataType.UINT32));
        conditions.put(DataType.INT32, Nd4j.createFromArray(new int[]{0, 16_777_217, -1, 0}));

        for (Map.Entry<DataType, INDArray> condition : conditions.entrySet()) {
            String testName = "testWhereRawConditionTypes[" + condition.getKey() + "]";
            SameDiff sd = SameDiff.create();
            SDVariable c = sd.placeHolder("c", condition.getKey(), 4);
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 4);
            sd.where("z", x, y, c);
            sd.setOutputs("z");

            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("c", condition.getValue());
            inputs.put("x", Nd4j.createFromArray(new float[]{1f, 2f, 3f, 4f}));
            inputs.put("y", Nd4j.createFromArray(new float[]{-1f, -2f, -3f, -4f}));

            Map<String, INDArray> expected = runEager(sd, inputs, "z");
            Map<String, INDArray> actual = runDsp(sd, inputs, "z");
            assertOutputsExactDouble(testName, expected, actual);

            assertRanInOpenVino(testName, sd.dsp());
        }
    }
}
