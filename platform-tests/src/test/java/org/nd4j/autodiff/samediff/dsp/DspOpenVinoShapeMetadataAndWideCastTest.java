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
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * DSP + OpenVINO admission/build parity regressions for two island patterns that
 * OpenVINO used to admit (ADR-0141) and then refuse to build, turning into a
 * terminal "OpenVINO admitted slot N but its build contract failed" plan failure:
 *
 * <ul>
 *   <li>{@code size_at -> cast(IDENTITY) -> reshape -> concat} on a DOUBLE source
 *       whose axis is dynamic (shared with a concat elsewhere in the same
 *       segment). {@code size_at}'s OFFSET token degenerates (EXPAND mode, a
 *       scalar output) into {@code FILL({}, 0.0)}; {@code tokenFill}'s dynamic
 *       rescue used to borrow whichever dispatch operand happened to be
 *       shape-stale as its live-shape reference, regardless of rank, building
 *       {@code Select(bool[0], ShapeOf(sourceRank4)[4], Constant[0])} --
 *       mismatched Select operand shapes OpenVINO's own shape inference
 *       (broadcast_merge_into) correctly refused at build time, after admission
 *       had already claimed the island.</li>
 *   <li>{@code cast(DOUBLE -> INT64)} immediately followed by
 *       {@code reshape} with an SDVariable (non-literal) target shape. The
 *       conversion routes through {@code StorageBitcastOp} (f64/i64 bit
 *       reinterpretation, equal-width only). OpenVINO's global
 *       {@code inference_precision(f32)} CPU-plugin property runs the
 *       patched ConvertPrecision pass over the compiled model and used to
 *       downcast the DOUBLE Parameter feeding the bitcast to f32 (32 bits)
 *       with nothing to stop it, so the bitcast's target (i64, 64 bits) no
 *       longer matched its (now 32-bit) source -- a build-time throw inside
 *       {@code compile_model()}.</li>
 * </ul>
 *
 * <p>Both are now closed: {@code size_at}/{@code size}/{@code rank}/{@code eye}/
 * {@code dtype_limit}/{@code linspace}/{@code arithmetic_sequence} dispatches
 * never borrow an unrelated operand's rank as a live-shape reference
 * (OpenVinoKernelExprLane.cpp's {@code emitOpenVinoDispatch}), and every
 * f64/i64/u64 island Parameter -- plus any node a {@code StorageBitcastOp} is
 * ever built against -- carries {@code ov::StorageExact}, which the project's
 * own OpenVINO patch (patch_openvino.cmake) already wires every
 * {@code fuse_type_to_*} ConvertPrecision path to respect.
 *
 * <p>The second pattern is closed one step earlier since ADR-0184 made OpenVINO a delegation lane: the CPU plugin
 * executes no Eltwise node at an 8-byte element type, and a saturating DOUBLE -> INT64 conversion needs one (its
 * out-of-range selection runs on the 64-bit result), so the lane's vendor op list does not take the cast. The pin of the
 * segment holding it is refused whole ({@link #testDoubleToInt64CastThenVariableShapeReshape}), the segment runs where it
 * is admitted, and the result is eager's bit for bit; the pattern never reaches {@code compile_model()}. The first
 * pattern and the zero-length concat/pad cases below only move 8-byte storage (no arithmetic runs), which the lane still
 * holds.
 *
 * <p>A third pattern is a concat or pad whose result is one element built from a
 * zero-length operand ({@code testConcatOfOneElementAndEmptyOperand},
 * {@code testPadOfEmptySourceToOneElement}). Its output positions have no varying axis, so
 * the island ends in a value whose extent OpenVINO carries as dynamic, and a Broadcast over
 * such a value reaches the CPU plugin's Broadcast node, which asks oneDNN for the data
 * port's element type; oneDNN has none for f64/i64/u64, so compile_model refuses the island
 * after admission has claimed it. Each case must compile, run on OpenVINO and return the
 * eager result bit for bit.
 *
 * <p>Run a single test:
 * <pre>
 * cd platform-tests &amp;&amp; mvn test \
 *   -Dtest=DspOpenVinoShapeMetadataAndWideCastTest#testSizeAtCastReshapeConcatOnDynamicAxis \
 *   -Dbackend.artifactId=nd4j-native \
 *   2>&amp;1 | tee /tmp/ov-admission-build.log
 * </pre>
 */
@Slf4j
@DisplayName("DSP OpenVINO Admission == Build Regression Tests")
@Tag("dsp")
public class DspOpenVinoShapeMetadataAndWideCastTest {

    private static final int WARMUP_ITERS = 2;
    private static final int FROZEN_ITERS = 5;
    private static final String OPENVINO = "OpenVINO";
    /** The lane's name in the coverage census. */
    private static final String ENGINE = "openvino";
    /** The refusal the lane gives a pin of a slot range it declines (an admission refusal, never a profitability one). */
    private static final String PIN_REFUSAL = "does not admit the segment's slot range";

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

    // ── Helpers (mirrors DspOpenVinoIntegerPrecisionTest's proven pattern) ────

    private Map<String, INDArray> runEager(SameDiff sd, Map<String, INDArray> inputs, String... outputs) {
        sd.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            return sd.output(inputs, outputs);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(true);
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
     * Per-segment admission outcome from {@link #runPinAttemptedToOpenVino}, captured at the moment
     * each segment's override was attempted -- not reconstructed afterwards from whichever
     * backend a segment happens to carry, which would conflate "declined and left on its
     * natural backend" with "never attempted" or "pinned but mislabeled".
     */
    private static final class PinnedRun {
        final Map<String, INDArray> outputs;
        final DspHandle handle;
        final boolean[] pinned;
        /** Per segment, the lane's refusal of its pin; null for a segment the lane took. */
        final String[] refusals;

        PinnedRun(Map<String, INDArray> outputs, DspHandle handle, boolean[] pinned, String[] refusals) {
            this.outputs = outputs;
            this.handle = handle;
            this.pinned = pinned;
            this.refusals = refusals;
        }
    }

    /**
     * Pins every DSP segment to OpenVINO after the first run and records what each pin did. OpenVINO is a delegation lane
     * (ADR-0184): a slot range holding an op its vendor list does not take is refused whole at the pin, and that segment
     * keeps running where it is admitted, so a refusal is a result and not a failure. Each refusal is recorded against its
     * segment ({@link PinnedRun#refusals}; null for a segment the lane took). The plan then runs WARMUP_ITERS +
     * FROZEN_ITERS times in all, so a segment the lane took is run to completion, which is where "admitted but its build
     * contract failed" used to surface, and the result can be held to eager.
     */
    private PinnedRun runPinAttemptedToOpenVino(String testName, SameDiff sd, Map<String, INDArray> inputs,
                                                String... outputs) {
        Map<String, INDArray> result = firstDspRun(sd, inputs, outputs);
        DspHandle handle = sd.dsp();
        assertTrue(handle.numSegments() > 0, testName + ": no DSP segment was compiled");
        handle.setBackendPriority(OPENVINO);
        assertTrue(handle.availableBackends().contains(OPENVINO),
                testName + ": OpenVINO lane unavailable: " + handle.availableBackends());
        int numSegments = handle.numSegments();
        boolean[] pinned = new boolean[numSegments];
        String[] refusals = new String[numSegments];
        for (int i = 0; i < numSegments; i++) {
            try {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, OPENVINO);
                handle.invalidateSegmentCache(i);
                pinned[i] = true;
            } catch (IllegalStateException refusal) {
                refusals[i] = String.valueOf(refusal.getMessage());
            }
        }
        for (int i = 1; i < WARMUP_ITERS + FROZEN_ITERS; i++) {
            result = sd.output(inputs, outputs);
        }
        return new PinnedRun(result, handle, pinned, refusals);
    }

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

    private void assertOutputsExactDouble(String testName, Map<String, INDArray> expected,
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
                double expVal = expFlat.getDouble(j);
                double actVal = actFlat.getDouble(j);
                if (expVal != actVal) {
                    fail(String.format("%s output '%s' element %d: expected=%.20g actual=%.20g",
                            testName, key, j, expVal, actVal));
                }
            }
        }
    }

    /**
     * Resolves the flat plan slot that produced {@code variableName}, searching the
     * requested-outputs set first and then the plan's entire slot table (so an
     * intermediate, non-output variable like {@code dataCat} or {@code shapeVec} can be
     * located too).
     */
    private int slotForVariable(DspHandle handle, String variableName, String testName) {
        int slot = handle.slotIndexForOutput(variableName);
        if (slot < 0) {
            slot = handle.slotIndexForVariable(variableName);
        }
        assertTrue(slot >= 0, testName + ": no plan slot produced variable '" + variableName + "'");
        return slot;
    }

    /**
     * Maps a flat plan slot index to the segment whose {@code [startSlot,endSlot]} range
     * (per-segment {@code getSegmentCompilationAudit}) contains it, so a chain's segment can be
     * identified by what it actually produces rather than by position/ordering assumptions.
     */
    private int segmentIndexForSlot(DspHandle handle, int slotIdx, String testName) {
        for (int i = 0; i < handle.numSegments(); i++) {
            String json = handle.segmentCompilationAudit(i);
            assertNotNull(json, testName + ": segment " + i + " has no compilation audit");
            assertFalse(json.isEmpty(), testName + ": segment " + i + " has an empty compilation audit");
            JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
            int start = audit.get("startSlot").getAsInt();
            int end = audit.get("endSlot").getAsInt();
            if (slotIdx >= start && slotIdx <= end) {
                return i;
            }
        }
        fail(testName + ": slot " + slotIdx + " is not covered by any of the " + handle.numSegments()
                + " compiled segment(s)");
        return -1;
    }

    /**
     * Proves the segment that produced {@code variableName} was (1) actually pinned to
     * OpenVINO by {@link #runPinAttemptedToOpenVino} -- not a segment that declined and happened to
     * carry the OpenVINO label for an unrelated reason -- and (2) genuinely executed there this
     * invocation, via the same per-op {@code backendExecutedThisInvocation} /
     * {@code executedByBackend} / {@code emittedExecutedThisInvocation} evidence
     * {@code KernelSpecLaneRanAssertions#assertRanInLane} reads, scoped to this one segment so a
     * neighboring OpenVINO segment cannot satisfy the check on this chain's behalf. This is what
     * closes the gap a bare {@code segmentCompiledBackend(i).contains("OpenVINO")} check left
     * open: that check alone could pass vacuously if the chain under test shared a segment with
     * (and was shadowed by) an unrelated op the plan also happened to run on OpenVINO.
     */
    private void assertVariableChainPinnedAndRanOnOpenVino(String testName, PinnedRun run, String variableName) {
        int slot = slotForVariable(run.handle, variableName, testName);
        int segIdx = segmentIndexForSlot(run.handle, slot, testName);
        assertTrue(run.pinned[segIdx], testName + ": the segment producing '" + variableName
                + "' (segment " + segIdx + ") was never pinned to OpenVINO");
        String backend = run.handle.segmentBackendName(segIdx);
        assertTrue(backend != null && backend.contains(OPENVINO), testName + ": segment " + segIdx
                + " (producing '" + variableName + "') was pinned but its compiled backend is '"
                + backend + "', not OpenVINO");
        String json = run.handle.segmentCompilationAudit(segIdx);
        JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
        assertTrue(audit.get("backendExecutedThisInvocation").getAsBoolean()
                        && OPENVINO.equals(audit.get("executedByBackend").getAsString()),
                testName + ": segment " + segIdx + " (producing '" + variableName + "') was compiled by "
                        + "OpenVINO but not executed by OpenVINO in the last invocation: " + json);
        boolean anyOpRan = false;
        for (JsonElement entry : audit.getAsJsonArray("operations")) {
            if (entry.getAsJsonObject().get("emittedExecutedThisInvocation").getAsBoolean()) {
                anyOpRan = true;
            }
        }
        assertTrue(anyOpRan, testName + ": segment " + segIdx + " (producing '" + variableName
                + "') was compiled by OpenVINO but no op in it was emitted and executed there: " + json);
    }

    /** Whether the pin attempt took the segment that produced {@code variableName}. */
    private boolean laneTookChain(String testName, PinnedRun run, String variableName) {
        int segIdx = segmentIndexForSlot(run.handle, slotForVariable(run.handle, variableName, testName), testName);
        return run.pinned[segIdx];
    }

    /**
     * The mirror of {@link #assertVariableChainPinnedAndRanOnOpenVino} for a chain the lane declined: OpenVINO is a
     * delegation lane (ADR-0184), so the segment that produced {@code variableName} had its pin refused whole with the
     * admission refusal and no OpenVINO segment owns it (it runs where it is admitted, never as a native region inside an
     * OpenVINO island). The caller holds the result to eager.
     */
    private void assertVariableChainDeclined(String testName, PinnedRun run, String variableName) {
        int segIdx = segmentIndexForSlot(run.handle, slotForVariable(run.handle, variableName, testName), testName);
        assertFalse(run.pinned[segIdx], testName + ": the segment producing '" + variableName + "' (segment " + segIdx
                + ") was pinned to OpenVINO, so the lane took it");
        assertNotNull(run.refusals[segIdx], testName + ": segment " + segIdx + " (producing '" + variableName
                + "') records no pin refusal");
        assertTrue(run.refusals[segIdx].contains(PIN_REFUSAL), testName + ": the pin of segment " + segIdx
                + " was refused for a reason other than admission: " + run.refusals[segIdx]);
        String backend = run.handle.segmentBackendName(segIdx);
        assertFalse(backend != null && backend.contains(OPENVINO), testName + ": the segment producing '" + variableName
                + "' is owned by '" + backend + "' although the lane declined it");
    }

    /**
     * The coverage census, when it holds a cell for {@code row} at {@code type}, says what the pin did: the lane's
     * central typed admission of the cell is the same predicate the pin of a segment holding it asks, so a verdict that
     * admits a cell the pin refused (or the reverse) is an admission/emission mismatch (ADR-0141).
     */
    private static void assertCensusAgrees(String testName, String row, DataType type, boolean laneTookIt) {
        KernelSpecContract.CoverageCell cell = KernelSpecContract.coverage(row, ENGINE, type);
        if (cell == null) return;
        assertEquals("CENTRAL_TYPED_ADMISSION".equals(cell.getVerdict()), laneTookIt, testName
                + ": the coverage census says OpenVINO's verdict for " + row + " at " + type + " is "
                + cell.getVerdict() + ", but the pin of its segment was " + (laneTookIt ? "accepted" : "refused"));
    }

    // ── Tests ───────────────────────────────────────────────────────────────

    /**
     * size_at(x, dim) -> cast(IDENTITY) -> reshape([1]) -> concat, for two dims
     * of a DOUBLE source, where x's axis 0 is also a data-concat axis elsewhere
     * in the same segment (dynamicDims marks it OpenVINO-dynamic). Before the
     * fix: OpenVINO admitted this island then threw "its build contract failed"
     * from a mismatched Select inside size_at's degenerate OFFSET->FILL path.
     * After the fix: the INT64 shape-metadata island ({@code shapeVec}) must
     * build, execute, and match eager exactly, genuinely inside OpenVINO
     * (never a silent native fallback) when the lane takes it. {@code dataCat} is a
     * body-less DOUBLE concat: no f64 arithmetic runs, the lane only moves the f64 bits
     * (OpenVinoExprLane::bindTypes' storage-only DOUBLE carry; the device holds
     * DOUBLE storage: its storage list is empty, which holds every type), so a taken
     * one is pinned to and executed on OpenVINO, bit-exact against eager. The INT64
     * chain shares the island and is constant-sourced: its 64-bit payload must
     * stay held through ConstantFolding and ConvertPrecision (holdStorageOperand),
     * or the Result reports i32 for the INT64 array.
     *
     * <p>OpenVINO is a delegation lane (ADR-0184): a chain is taken or refused whole at the pin, and
     * a refused chain is owned by no OpenVINO segment and returns eager's result bit for bit.
     */
    @Test
    void testSizeAtCastReshapeConcatOnDynamicAxis() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 4, 2, 2, 1);

        // Forces x's axis 0 into dynamicDims (OpenVinoGraphBackend.cpp's
        // buildIsland collects every concat axis as dynamic for its data
        // sources), the same condition size_at's real source carried in the
        // failing KvCacheGradientContractTest/testSecondOrderGradient island.
        SDVariable dataCat = sd.concat("dataCat", 0, x, x);

        SDVariable dim0 = sd.sizeAt(x, 0).castTo(DataType.INT64).reshape(1);
        SDVariable dim1 = sd.sizeAt(x, 1).castTo(DataType.INT64).reshape(1);
        SDVariable shapeVec = sd.concat("shapeVec", 0, dim0, dim1);

        sd.setOutputs("dataCat", "shapeVec");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.rand(DataType.DOUBLE, 4, 2, 2, 1));

        final String testName = "testSizeAtCastReshapeConcatOnDynamicAxis";
        Map<String, INDArray> expected = runEager(sd, inputs, "dataCat", "shapeVec");
        PinnedRun run = runPinAttemptedToOpenVino(testName, sd, inputs, "dataCat", "shapeVec");
        Map<String, INDArray> actual = run.outputs;

        assertOutputsExactDouble(testName,
                mapOf("dataCat", expected.get("dataCat")), mapOf("dataCat", actual.get("dataCat")));
        assertOutputsExactInteger(testName,
                mapOf("shapeVec", expected.get("shapeVec")), mapOf("shapeVec", actual.get("shapeVec")));
        assertEquals(4L, expected.get("shapeVec").getLong(0), "test did not exercise axis 0's real size");
        assertEquals(2L, expected.get("shapeVec").getLong(1), "test did not exercise axis 1's real size");

        // OpenVINO is a delegation lane (ADR-0184): it takes a segment or refuses it whole, so each chain is held to what
        // its pin did. A chain the lane took is the regression target: it must really have been pinned to, and executed
        // on, OpenVINO -- not merely coexist in a plan where SOME segment ran there -- and a taken segment that cannot
        // build fails the run itself. A chain the lane refused ran where it is admitted and no OpenVINO segment owns it.
        for (String variable : new String[]{"shapeVec", "dataCat"}) {
            if (laneTookChain(testName, run, variable)) {
                assertVariableChainPinnedAndRanOnOpenVino(testName, run, variable);
            } else {
                assertVariableChainDeclined(testName, run, variable);
            }
        }
    }

    /**
     * cast(DOUBLE -> INT64) immediately followed by reshape with an SDVariable
     * (non-literal) target shape, both DOUBLE and the reshape's shape operand
     * entering straight from Parameters. This is the pattern whose island used to
     * be admitted and then fail to build: the saturating float-to-int composition's
     * NaN-safe select over a DOUBLE-as-i64 payload exposed independently-narrowable
     * i64 operands to the intel_cpu plugin's own {@code ConvertPrecision} pass.
     *
     * <p>Since ADR-0184 OpenVINO is a delegation lane, and the CPU plugin executes no
     * Eltwise node at an 8-byte element type, which that saturating selection runs on
     * the 64-bit result (and a conversion from DOUBLE is not on the vendor op list at
     * all). The lane therefore declines the cast: the pin of the segment holding it is
     * refused whole with the admission refusal, the segment keeps running where it is
     * admitted (never as a native region inside an OpenVINO island, so no OpenVINO
     * segment owns it), and the result is eager's bit for bit. The pattern never
     * reaches {@code compile_model()}.
     */
    @Test
    void testDoubleToInt64CastThenVariableShapeReshape() {
        final String testName = "testDoubleToInt64CastThenVariableShapeReshape";
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 1, 1);
        SDVariable asLong = x.castTo("asLong", DataType.INT64);
        SDVariable shape = sd.constant("shape", Nd4j.createFromArray(new long[]{1}));
        SDVariable reshaped = asLong.reshape("z", shape);
        sd.setOutputs("z");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.scalar(DataType.DOUBLE, 42.0).reshape(1, 1));

        Map<String, INDArray> expected = runEager(sd, inputs, "z");
        PinnedRun run = runPinAttemptedToOpenVino(testName, sd, inputs, "z");
        Map<String, INDArray> actual = run.outputs;

        assertOutputsExactInteger(testName, expected, actual);
        assertEquals(42L, expected.get("z").getLong(0), "test did not exercise a real DOUBLE->INT64 value");

        int castSegment = segmentIndexForSlot(run.handle, slotForVariable(run.handle, "asLong", testName), testName);
        assertFalse(run.pinned[castSegment], testName + ": OpenVINO took the DOUBLE -> INT64 conversion (segment "
                + castSegment + "), which the CPU plugin cannot execute exactly: it runs no 8-byte Eltwise node");
        assertNotNull(run.refusals[castSegment], testName + ": segment " + castSegment + " records no pin refusal");
        assertTrue(run.refusals[castSegment].contains(PIN_REFUSAL), testName
                + ": the pin was refused for a reason other than admission: " + run.refusals[castSegment]);
        String owner = run.handle.segmentBackendName(castSegment);
        assertFalse(owner != null && owner.contains(OPENVINO), testName + ": the segment holding the declined cast "
                + "is owned by '" + owner + "', and a delegation lane never runs it as a native region inside its island");
    }

    // ── Concat / pad of a zero-length operand to a one-element result ───────

    /**
     * A storage type the one-element cases run at, with payloads whose bits change under a
     * narrower carrier or a double round trip: INT64 and UINT64 use more than 53 significant
     * bits, DOUBLE and FLOAT use the next value above 1.0, INT32 uses a value float32 cannot hold.
     */
    enum ElementType {
        INT64(DataType.INT64),
        UINT64(DataType.UINT64),
        DOUBLE(DataType.DOUBLE),
        FLOAT(DataType.FLOAT),
        INT32(DataType.INT32);

        final DataType dataType;

        ElementType(DataType dataType) {
            this.dataType = dataType;
        }

        /** The one-element vector a concat carries through unchanged. */
        INDArray element() {
            switch (this) {
                case INT64:
                    return Nd4j.createFromArray(new long[]{Long.MIN_VALUE + 5});
                case UINT64:
                    return Nd4j.createFromArray(new long[]{(1L << 62) + 3}).castTo(dataType);
                case DOUBLE:
                    return Nd4j.createFromArray(new double[]{Math.nextUp(1.0)});
                case FLOAT:
                    return Nd4j.createFromArray(new float[]{Math.nextUp(1.0f)});
                case INT32:
                    return Nd4j.createFromArray(new int[]{Integer.MIN_VALUE + 5});
                default:
                    throw new IllegalStateException("no payload for " + this);
            }
        }

        /** The constant a pad writes, as the op's double tArg: exact in this type. */
        double padValue() {
            switch (this) {
                case INT64:
                    return -(double) (1L << 40) - 3;
                case UINT64:
                    return (double) ((1L << 62) + 1024);
                case DOUBLE:
                    return Math.nextUp(1.0);
                case FLOAT:
                    return Math.nextUp(1.0f);
                case INT32:
                    return Integer.MIN_VALUE + 5;
                default:
                    throw new IllegalStateException("no pad value for " + this);
            }
        }

        boolean integral() {
            return this != DOUBLE && this != FLOAT;
        }
    }

    /** Where the zero-length vector sits among a concat's operands. */
    enum OperandOrder {
        ONE_THEN_EMPTY,
        EMPTY_THEN_ONE
    }

    static Stream<Arguments> oneElementConcatCases() {
        return Stream.of(ElementType.values()).flatMap(type ->
                Stream.of(OperandOrder.values()).map(order -> Arguments.of(type, order)));
    }

    private static final String ADMITTED_COMPILATION_FAILED = "ADR-0141 admitted compilation failed";

    /**
     * {@link #runPinAttemptedToOpenVino} with the plugin's refusal of an island the lane admitted
     * reported as that defect, not as whatever text the failing run surfaces. The refusal is
     * looked for in the whole cause chain: the message is the native resolver's, and the
     * exception that carries it to the test may be a wrapper around it. A pin the lane refuses
     * is not that defect: the lane declined the segment at admission, which is its contract, and
     * the result of the run is the plan's own.
     */
    private PinnedRun runPinnedAndCompiled(String testName, SameDiff sd, Map<String, INDArray> inputs,
                                           String... outputs) {
        try {
            return runPinAttemptedToOpenVino(testName, sd, inputs, outputs);
        } catch (RuntimeException failure) {
            for (Throwable cause = failure; cause != null; cause = cause.getCause()) {
                String message = String.valueOf(cause.getMessage());
                if (message.contains(ADMITTED_COMPILATION_FAILED)) {
                    fail(testName + ": the lane admitted the segment but compile_model refused it: " + message,
                            failure);
                }
            }
            throw failure;
        }
    }

    /** The result is one element of the case's type, whatever the zero-length operand contributed. */
    private static void assertOneElement(String where, ElementType type, INDArray out) {
        assertNotNull(out, where + ": no output");
        assertEquals(type.dataType, out.dataType(), where + ": output data type");
        assertArrayEquals(new long[]{1}, out.shape(), where + ": output shape " + Arrays.toString(out.shape()));
    }

    private void assertBitEqual(String where, ElementType type, INDArray expected, INDArray actual) {
        if (type.integral()) {
            assertOutputsExactInteger(where, mapOf("out", expected), mapOf("out", actual));
        } else {
            assertOutputsExactDouble(where, mapOf("out", expected), mapOf("out", actual));
        }
    }

    /**
     * concat along axis 0 of a one-element vector and a zero-length vector, in both operand
     * orders. The result is the one element, so the output positions have no varying axis and
     * the island's fill positions take their extent from the lane's live-shape reference, the
     * first dynamic operand: the one-element vector for ONE_THEN_EMPTY, the zero-length vector
     * for EMPTY_THEN_ONE. OpenVINO is a delegation lane (ADR-0184), so the pin takes the segment
     * or refuses it whole. A taken segment must compile in the plugin (an 8-byte value must
     * not end in a Broadcast node, which oneDNN cannot describe) and execute on OpenVINO; a
     * refused one is owned by no OpenVINO segment. Either way the result has the declared
     * shape [1] and matches eager bit for bit. FLOAT and INT32 run the same island at
     * types the plugin always had a descriptor for, so the lane must take them.
     *
     * <p>Every case is runnable alone through its display name, {@code <type>/<order>}:
     * <pre>
     * cd platform-tests &amp;&amp; mvn test \
     *   -Dtest=DspOpenVinoShapeMetadataAndWideCastTest#testConcatOfOneElementAndEmptyOperand* \
     *   "-Dtest.cases.match=^INT64/ONE_THEN_EMPTY$" \
     *   -Dbackend.artifactId=nd4j-native \
     *   2&gt;&amp;1 | tee /tmp/ov-concat-empty.log
     * </pre>
     */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("oneElementConcatCases")
    void testConcatOfOneElementAndEmptyOperand(ElementType type, OperandOrder order) {
        String testName = "testConcatOfOneElementAndEmptyOperand[" + type + "/" + order + "]";
        SameDiff sd = SameDiff.create();
        SDVariable one = sd.placeHolder("one", type.dataType, 1);
        SDVariable empty = sd.placeHolder("empty", type.dataType, 0);
        if (order == OperandOrder.ONE_THEN_EMPTY) {
            sd.concat("out", 0, one, empty);
        } else {
            sd.concat("out", 0, empty, one);
        }
        sd.setOutputs("out");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("one", type.element());
        inputs.put("empty", Nd4j.create(type.dataType, 0));

        // concat(x, empty) and concat(empty, x) are x: eager returns the one-element operand.
        Map<String, INDArray> expected = runEager(sd, inputs, "out");
        assertOneElement(testName + " eager", type, expected.get("out"));
        assertBitEqual(testName + " eager vs operand", type, inputs.get("one"), expected.get("out"));

        PinnedRun run = runPinnedAndCompiled(testName, sd, inputs, "out");
        assertOneElement(testName + " OpenVINO", type, run.outputs.get("out"));
        assertBitEqual(testName, type, expected.get("out"), run.outputs.get("out"));
        assertTakenOrDeclined(testName, run, "concat", type);
    }

    /**
     * What the pin of the one-element chain did, held to the lane's contract (ADR-0184): the lane takes the segment or
     * refuses it whole, and the coverage census agrees with the pin. Every type below 8 bytes is one the plugin always
     * had a descriptor for, so the lane takes it; an 8-byte type is taken or declined. A taken chain must really have
     * executed on OpenVINO (a taken segment the plugin cannot build is the defect these cases guard), a declined one is
     * owned by no OpenVINO segment.
     */
    private void assertTakenOrDeclined(String testName, PinnedRun run, String row, ElementType type) {
        boolean taken = laneTookChain(testName, run, "out");
        assertCensusAgrees(testName, row, type.dataType, taken);
        if (type.dataType.width() < 8) {
            assertTrue(taken, testName + ": the lane declined a " + type + " " + row
                    + ", a type the plugin always had a descriptor for: " + Arrays.toString(run.refusals));
        }
        if (taken) {
            assertVariableChainPinnedAndRanOnOpenVino(testName, run, "out");
        } else {
            assertVariableChainDeclined(testName, run, "out");
        }
    }

    /**
     * pad of a zero-length vector to one element (paddings {@code [[0, 1]]}, constant mode):
     * the source has no element to move, so the result is the pad value alone. Same one-element
     * result from a source with no extent as the concat above, through the layout contract's
     * PAD expansion. The pin takes the segment or refuses it whole (ADR-0184): a taken segment
     * must compile in the plugin and execute on OpenVINO, and a refused one is owned by no
     * OpenVINO segment. Either way the result is the pad value in the case's type bit for bit.
     *
     * <p>One case alone: {@code -Dtest=DspOpenVinoShapeMetadataAndWideCastTest#testPadOfEmptySourceToOneElement*
     * "-Dtest.cases.match=^UINT64$"}.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(ElementType.class)
    void testPadOfEmptySourceToOneElement(ElementType type) {
        String testName = "testPadOfEmptySourceToOneElement[" + type + "]";
        SameDiff sd = SameDiff.create();
        SDVariable empty = sd.placeHolder("empty", type.dataType, 0);
        SDVariable paddings = sd.constant("paddings", Nd4j.createFromArray(new long[][]{{0, 1}}));
        sd.nn().pad("out", empty, paddings, type.padValue());
        sd.setOutputs("out");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("empty", Nd4j.create(type.dataType, 0));

        Map<String, INDArray> expected = runEager(sd, inputs, "out");
        INDArray padValue = Nd4j.createFromArray(new double[]{type.padValue()}).castTo(type.dataType);
        assertOneElement(testName + " eager", type, expected.get("out"));
        assertBitEqual(testName + " eager vs pad value", type, padValue, expected.get("out"));

        PinnedRun run = runPinnedAndCompiled(testName, sd, inputs, "out");
        assertOneElement(testName + " OpenVINO", type, run.outputs.get("out"));
        assertBitEqual(testName, type, expected.get("out"), run.outputs.get("out"));
        assertTakenOrDeclined(testName, run, "pad", type);
    }

    private static Map<String, INDArray> mapOf(String key, INDArray value) {
        Map<String, INDArray> m = new LinkedHashMap<>();
        m.put(key, value);
        return m;
    }
}
