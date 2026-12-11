/*
 *  SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * INC-fde93c20ec7b: a host-shaped data-dependent extent is part of the segment key (ADR-0144).
 *
 * <p>{@code segment_sum}'s output extent is one past the last id. The central SCATTER_INDEX template bakes that
 * extent into the compiled program ({@code ScatterIndexTemplates.h:438-449}), and the segment key omitted it:
 * {@code computeSegmentShapeKey} mixed input array signatures and declared shape-control values only, and
 * {@code segment_sum} declares none. So a second call with the same ids length and a different last id reached
 * the program compiled for the first. The ids here are a plain external placeholder, which is what makes the
 * extent host-shaped ({@code hostShapesDataDependentExtent}, {@code DynamicOutputExtents.cpp:63-71}). Ids
 * produced by an op of the plan decline on every lane (ADR-0132) and never reach this path.
 *
 * <p>One plan, four calls, ids length 6 each: K=3, K=5, K=3, K=6. Every call is held to an analytic oracle and to
 * a {@code SLOT_BY_SLOT} reference, and to the output shape {@code [K, 4]}.
 *
 * <p>Expected in window 2: a remaining red on the OpenVINO/NVRTC/PTX K-growth cases is the open INC-fde93c20ec7b
 * (lane programs that bake the extent), not a regression.
 */
@Slf4j
@Tag(TagNames.FULL_CI)
@DisplayName("Host-shaped data-dependent extent is part of the segment key")
class DspHostShapedExtentKeyTest {

    /** Whether lane-proven execution is required between extent changes. */
    enum Cadence {
        IMMEDIATE, SETTLED;

        @Override
        public String toString() {
            return name().toLowerCase();
        }
    }

    /** How strongly a call's segment audit shows the lane ran it. Ordered weakest to strongest. */
    private enum Receipt {
        NOT_IN_LANE, LANE_SEGMENT_ONLY, EMITTED
    }

    private static final String OP = "segment_sum";
    private static final String OUTPUT = "out";
    private static final int ROWS = 6;
    private static final int COLS = 4;

    /** Same length every call; only the last id, and with it the extent, changes. */
    private static final int[][] IDS = {
            {0, 0, 1, 1, 2, 2},
            {0, 0, 1, 1, 2, 4},
            {0, 0, 1, 1, 2, 2},
            {0, 1, 2, 3, 4, 5}
    };

    private static final LaneUnderTest[] LANES = {
            LaneUnderTest.OPENVINO, LaneUnderTest.CPU_MLIR, LaneUnderTest.TRITON, LaneUnderTest.ONEDNN_GRAPH,
            LaneUnderTest.NVRTC, LaneUnderTest.PTX, LaneUnderTest.VULKAN
    };

    static Stream<Arguments> laneCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (int lastStep = 0; lastStep < IDS.length; lastStep++) {
                for (Cadence cadence : Cadence.values()) {
                    cases.add(Arguments.of(lane, lastStep, cadence));
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/{1}/{2}")
    @MethodSource("laneCases")
    void extentChangeIsKeyedInLane(LaneUnderTest lane, int lastStep, Cadence cadence) {
        lane.requireRunnable();
        runSequence(lane, lastStep, cadence, false);
    }

    /** The AUTO control: no pin, no lane, the whole sequence, values only. */
    @ParameterizedTest(name = "AUTO/{0}")
    @EnumSource(Cadence.class)
    void extentChangeUnderPlainAuto(Cadence cadence) {
        runSequence(null, IDS.length - 1, cadence, false);
    }

    /** Device lanes plus the AUTO control (null), for the device-written ids case. */
    static Stream<Arguments> deviceWrittenCases() {
        List<Arguments> cases = new ArrayList<>();
        LaneUnderTest[] lanes = {LaneUnderTest.NVRTC, LaneUnderTest.PTX, LaneUnderTest.TRITON, LaneUnderTest.VULKAN, null};
        for (LaneUnderTest lane : lanes) {
            for (Cadence cadence : Cadence.values()) {
                cases.add(Arguments.of(lane == null ? "AUTO" : lane.name(), lane, cadence));
            }
        }
        return cases.stream();
    }

    /**
     * The host-currency premise of {@code hostShapedOutputShapeInfo}, tested rather than assumed. The ids reach
     * the plan as an external input whose only current copy is on the device: a
     * prior op ({@code abs} into a fresh buffer, an identity on non-negative ids) writes them there and nothing
     * reads them on the host before the plan does. The guard is still {@code EXTERNAL_INPUT}
     * ({@code describeIndexCheckGuard} is pure row + wiring), so the shape pre-pass, admission and the
     * launch-time resize all size the output from the op's shape function over these ids, and that shape
     * function reads the last id on the host ({@code segment_sum.cpp:65}).
     *
     * <p>Asserted: before every feed, the ids are device-only ({@code dbLocality == 1}; on a backend without a
     * separate device copy the premise cannot be built, so the case is an assumption there, and on CUDA and
     * Vulkan a skip means the case did not run). Every call has the exact output shape {@code [K, 4]} and the
     * exact values of the analytic oracle and of a {@code SLOT_BY_SLOT} reference fed its own device-written ids.
     *
     * <p>Asserted on every call (rule (a)): the report holds no {@code STALE_HOST_READ}, i.e. no host read had its
     * D2H skipped under graph capture or DSP replay (at {@code DeclarableOp::execute} or inside
     * {@code hostShapedOutputShapeInfo}). Only the CUDA DataBuffer counts a skipped D2H, so this is a real witness on
     * CUDA (NVRTC, PTX, TRITON, AUTO). On Vulkan it is N/A by construction: syncToPrimary always copies, and its one
     * stale branch (DataBuffer.cpp:571) is unreachable because no Vulkan source sets tl_graphExecutionActive. The
     * shape and value assertions still gate there.
     *
     * <p>Recorded, not asserted, on every call: the fed ids' locality after the plan ran. A flip from 1 (device
     * only) to 0 (both current) means a host transfer read them. The values alone cannot tell that apart from a
     * premise that held, because a transfer makes the read correct.
     */
    @ParameterizedTest(name = "DEVICE_WRITTEN/{0}/{2}")
    @MethodSource("deviceWrittenCases")
    void extentFromDeviceWrittenIds(String label, LaneUnderTest lane, Cadence cadence) {
        if (lane != null) {
            lane.requireRunnable();
        }
        runSequence(lane, IDS.length - 1, cadence, true);
    }

    private static void runSequence(LaneUnderTest lane, int lastStep, Cadence cadence, boolean deviceWrittenIds) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane == null ? () -> { } : lane.applyEnvironment();
        int categories = DspDiagnostics.COMPILE | DspDiagnostics.SEGMENT | DspDiagnostics.SHAPE
                | DspDiagnostics.FALLBACK | DspDiagnostics.BACKEND
                | (lane == null ? DspDiagnostics.NONE : lane.proofDiagnosticCategories())
                // DEVICE_WRITTEN, 390bde rule (a): STALE_HOST_READ (GRAPH_REPLAY) witnesses a host read whose D2H
                // was skipped under capture or replay; STREAM_SYNC and TRANSFER feed the rule (b) record.
                | (deviceWrittenIds
                        ? DspDiagnostics.GRAPH_REPLAY | DspDiagnostics.STREAM_SYNC | DspDiagnostics.TRANSFER
                        : DspDiagnostics.NONE);
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            try (DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(categories);
                 Harness h = new Harness(lane, deviceWrittenIds, lastStep)) {
                if (lane != null && lane.declineFailsClosed(OP, DataType.FLOAT)) {
                    lane.assertDeclineFailsClosed(h.sd, () -> h.execute(0), OP, DataType.FLOAT, OP, h.label());
                    return;
                }
                for (int call = 0; call <= lastStep; call++) {
                    INDArray actual = h.execute(call);
                    h.check(call, actual, "first");
                    if (call == 0) {
                        // Selecting the lane after the plan's first compiling execution is
                        // LaneUnderTest.selectForPlan's contract; settling call 0 means the K=3 program is
                        // compiled and has run in the lane before the extent changes.
                        h.pinLane();
                    }
                    if (call == 0 || cadence == Cadence.SETTLED) {
                        h.settle(call);
                    }
                }
                log.info("{}", h.summary(lastStep, cadence));
                if (deviceWrittenIds) {
                    log.info("{} verdict: {}", h.label(), ruleAVerdict());
                }
            }
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static float[][] dataFor(int call) {
        float[][] data = new float[ROWS][COLS];
        for (int r = 0; r < ROWS; r++) {
            for (int c = 0; c < COLS; c++) {
                // Small integers: every float sum is exact in any order, so the comparison is exact.
                data[r][c] = (r + 1) * 10f + c + 100f * call;
            }
        }
        return data;
    }

    private static int extentOf(int call) {
        return IDS[call][ROWS - 1] + 1;
    }

    /** segment_sum then +1, in plain Java. An empty segment stores 0 (ADR-0132), so it reads 1. */
    private static float[] oracleFor(int call) {
        float[][] data = dataFor(call);
        float[] expected = new float[extentOf(call) * COLS];
        for (int r = 0; r < ROWS; r++) {
            for (int c = 0; c < COLS; c++) {
                expected[IDS[call][r] * COLS + c] += data[r][c];
            }
        }
        for (int i = 0; i < expected.length; i++) {
            expected[i] += 1f;
        }
        return expected;
    }

    /**
     * Fresh arrays every call. The ids are always an external placeholder of the plan, never produced by an op OF
     * the plan. With {@code deviceWrittenIds} they are produced by an op before the call, so their only current
     * copy is the device one.
     */
    private static Map<String, INDArray> feedsFor(int call, boolean deviceWrittenIds) {
        Map<String, INDArray> feeds = new HashMap<>();
        feeds.put("data", Nd4j.createFromArray(dataFor(call)));
        INDArray ids = Nd4j.createFromArray(IDS[call]);
        feeds.put("ids", deviceWrittenIds ? Transforms.abs(ids, true) : ids);
        return feeds;
    }

    /**
     * What the DEVICE_WRITTEN case's rule (a) assertion proves on this backend. Only the CUDA
     * DataBuffer counts a host read whose D2H was skipped under capture or replay (tl_staleHostReadSkips), so only
     * there does "no STALE_HOST_READ" witness anything. Elsewhere the [K,4] and value assertions are the witness.
     */
    private static String ruleAVerdict() {
        OpExecutioner.ExecutionerType type = Nd4j.getExecutioner().type();
        if (type == OpExecutioner.ExecutionerType.CUDA) {
            return "rule(a)=WITNESSED(cuda: skipped-D2H counter); values+shape asserted";
        }
        if (type == OpExecutioner.ExecutionerType.VULKAN) {
            return "rule(a)=N/A(vulkan: syncToPrimary always D2H; stale branch DataBuffer.cpp:571 unreachable, "
                    + "tl_graphExecutionActive never set); values+shape asserted";
        }
        if (type == OpExecutioner.ExecutionerType.NATIVE_CPU) {
            return "rule(a)=N/A(cpu: syncToPrimary is empty, cpu/DataBuffer.cpp:352; the primary is the only copy); "
                    + "values+shape asserted";
        }
        return "rule(a)=UNWITNESSED(" + type + ": stale-host-read behaviour not established); values+shape asserted";
    }

    /** 0: host and device current; -1: host only; 1: device only (NativeOpsHelpers_DataBuffers.cpp dbLocality). */
    private static int locality(INDArray array) {
        return NativeOpsHolder.getInstance().getDeviceNativeOps().dbLocality(array.data().opaqueBuffer());
    }

    private static SameDiff buildGraph() {
        SameDiff g = SameDiff.create();
        SDVariable data = g.placeHolder("data", DataType.FLOAT, ROWS, COLS);
        SDVariable ids = g.placeHolder("ids", DataType.INT32, ROWS);
        SDVariable pooled = g.segmentSum("pooled", data, ids);
        pooled.add(OUTPUT, 1.0);
        return g;
    }

    /** One plan under test, one reference plan, and the per-call evidence trail. */
    private static final class Harness implements AutoCloseable {
        private final LaneUnderTest lane;
        private final boolean deviceWrittenIds;
        private final SameDiff sd;
        private final SameDiff reference;
        /** The lane's pin, taken before the plan's first, compiling call; null for the AUTO control. */
        private final LaneUnderTest.LanePin pin;
        private final Map<Integer, float[]> referenceByCall = new HashMap<>();
        private final StringBuilder trail = new StringBuilder();
        private boolean expectEmit;
        private Receipt lastReceipt = Receipt.NOT_IN_LANE;
        private int executions;

        Harness(LaneUnderTest lane, boolean deviceWrittenIds, int lastStep) {
            this.lane = lane;
            this.deviceWrittenIds = deviceWrittenIds;
            this.sd = buildGraph();
            this.reference = buildGraph();
            reference.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
            // Compute SLOT_BY_SLOT reference values before installing the exclusive lane pin:
            // pinForVerdict sets a process-wide nd4j.dsp.opBackendPriority rule excluding native,
            // which would otherwise make SLOT_BY_SLOT fail closed when check() lazily runs reference.
            for (int c = 0; c <= lastStep; c++) {
                referenceByCall.put(c, reference.output(feedsFor(c, deviceWrittenIds), OUTPUT)
                        .get(OUTPUT).dup().data().asFloat());
            }
            if (lane != null) {
                sd.setGraphExecutionMode(lane.mode);
            }
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            // By the central verdict (LaneUnderTest#pinForVerdict): EXCLUSIVE for an admitted cell, PREFERRED (the
            // lane, then native) for a DECLINE cell. No other backend's admission runs on, or decides, the case.
            this.pin = lane == null ? null : lane.pinForVerdict(sd, OP, DataType.FLOAT, label());
        }

        private String label() {
            return (deviceWrittenIds ? "DEVICE_WRITTEN/" : "") + (lane == null ? "AUTO" : lane.name());
        }

        /**
         * Feeds for one call. With device-written ids, they must be device-only before the feed: on the first
         * feed this is an assumption (the backend has no separate device copy), and on every later feed it is an
         * assertion (the backend built the premise once, so it must every time).
         */
        private Map<String, INDArray> feeds(int call) {
            Map<String, INDArray> feeds = feedsFor(call, deviceWrittenIds);
            if (deviceWrittenIds) {
                int before = locality(feeds.get("ids"));
                String message = label() + " call " + call + ": the ids must be device-only before the feed, "
                        + "locality=" + before + " (1 = device only)";
                if (executions == 0) {
                    assumeTrue(before == 1, message + "; this backend keeps no separate device copy");
                } else {
                    assertEquals(1, before, message);
                }
            }
            return feeds;
        }

        INDArray execute(int call) {
            Map<String, INDArray> feeds = feeds(call);
            // The ring is cleared once per case (runSequence), never per call, so operator-requested
            // diagnostics (-Dnd4j.dsp.diagnostics.file) keep every event (INC-c5fa1c56be30).
            int d2hBefore = deviceWrittenIds ? occurrences(DspDiagnostics.getJsonReport(), "D2H:") : 0;
            INDArray out = sd.output(feeds, OUTPUT).get(OUTPUT).dup();
            executions++;
            lastReceipt = lane == null ? Receipt.NOT_IN_LANE : receipt();
            String hostRead = "";
            if (deviceWrittenIds) {
                // Rule (b), recorded: whether this call read the ids on the host, outside capture.
                String report = DspDiagnostics.getJsonReport();
                hostRead = " idsLocalityAfter=" + locality(feeds.get("ids"))
                        + " d2hEvents=" + (occurrences(report, "D2H:") - d2hBefore);
                // Rule (a), asserted, cumulative over the case: no host read under capture or replay. There
                // syncToPrimary skips the D2H, so the read gets the stale host copy (DataBuffer.cu syncToPrimary).
                assertFalse(report.contains("STALE_HOST_READ"), label() + " call " + call + " (K=" + extentOf(call)
                        + "): a host read skipped its D2H under graph capture or DSP replay. Report: " + report
                        + " Trail:" + trail);
            }
            trail.append(String.format("%n  exec#%d call=%d K=%d receipt=%s %s%s",
                    executions, call, extentOf(call), lastReceipt, executedBy(), hostRead));
            return out;
        }

        private static int occurrences(String text, String token) {
            return text.split(Pattern.quote(token), -1).length - 1;
        }

        void check(int call, INDArray actual, String phase) {
            float[] expected = oracleFor(call);
            float[] referenceValues = referenceByCall.computeIfAbsent(call, c ->
                    reference.output(feedsFor(c, deviceWrittenIds), OUTPUT).get(OUTPUT).dup().data().asFloat());
            String context = label() + " call " + call + " (K=" + extentOf(call) + ", " + phase + ")";
            assertArrayEquals(expected, referenceValues,
                    context + ": the SLOT_BY_SLOT reference disagrees with the analytic oracle; "
                            + "this is a reference defect, not a lane defect");
            assertArrayEquals(new long[] {extentOf(call), COLS}, actual.shape(),
                    context + ": output shape must be [K, " + COLS + "]. Trail:" + trail);
            assertArrayEquals(expected, actual.dup().data().asFloat(),
                    context + ": values differ from the oracle. Trail:" + trail);
        }

        /**
         * The decline proof after the first, compiling call (the lane was pinned before it), and whether the lane must
         * emit: it must when the census admits the op (CENTRAL_TYPED_ADMISSION, {@link LaneUnderTest#takes}). A decline
         * of an admitted cell fails ({@link LaneUnderTest#declineRoutingCause}).
         */
        void pinLane() {
            if (lane == null) {
                return;
            }
            List<String> declines = lane.selectForPlan(sd.dsp(), label());
            String verdict = lane.coverageVerdict(OP, DataType.FLOAT);
            lane.declineRoutingCause(OP, DataType.FLOAT, declines, label());
            expectEmit = lane.takes(OP, DataType.FLOAT);
            trail.append(String.format("%n  lane=%s coverage[%s FLOAT]=%s pinDeclines=%s expectEmit=%s",
                    lane.name(), OP, verdict, declines, expectEmit));
        }

        /**
         * Repeats the same call until the lane's receipt shows it ran there. A lane that must emit and never does
         * fails; a lane that declines or supplies the op, and the AUTO control, only record what happened.
         */
        void settle(int call) {
            int bound = DspPlanCompilation.DEFAULT_MAX_LANE_SETTLE_CALLS;
            for (int n = 1; n <= bound && !satisfied(); n++) {
                INDArray actual = execute(call);
                check(call, actual, "settle#" + n);
            }
            if (expectEmit) {
                assertTrue(satisfied(), label() + " call " + call + ": the coverage verdict is EMIT for " + OP
                        + " but the lane never ran it within " + bound + " repeats. Trail:" + trail);
            }
        }

        private boolean satisfied() {
            if (lane == null) {
                return lastReceipt != Receipt.NOT_IN_LANE || anySegmentExecuted();
            }
            if (!expectEmit) {
                // Nothing to wait for: the lane does not emit this op here.
                return true;
            }
            Receipt required = lane == LaneUnderTest.VULKAN ? Receipt.LANE_SEGMENT_ONLY : Receipt.EMITTED;
            return lastReceipt.compareTo(required) >= 0;
        }

        private Receipt receipt() {
            DspHandle handle = sd.dsp();
            if (!handle.isCompiled()) {
                return Receipt.NOT_IN_LANE;
            }
            Receipt best = Receipt.NOT_IN_LANE;
            for (int segment = 0; segment < handle.numSegments(); segment++) {
                JsonObject audit = new JsonParser().parse(handle.segmentCompilationAudit(segment)).getAsJsonObject();
                assertTrue(audit.has("invocationGeneration"), "missing delivery receipt: " + audit);
                if (!audit.get("backendExecutedThisInvocation").getAsBoolean()) {
                    continue;
                }
                assertEquals(audit.get("invocationGeneration").getAsLong(),
                        audit.get("backendExecutionGeneration").getAsLong(), audit.toString());
                if (!lane.ownsCompiledSegment(audit.get("executedByBackend").getAsString())) {
                    continue;
                }
                best = Receipt.LANE_SEGMENT_ONLY;
                for (JsonElement element : audit.getAsJsonArray("operations")) {
                    JsonObject op = element.getAsJsonObject();
                    if (OP.equals(op.get("opName").getAsString())
                            && op.get("wasCompiled").getAsBoolean()
                            && !op.get("isNativeHandled").getAsBoolean()
                            && op.get("emittedExecutedThisInvocation").getAsBoolean()) {
                        return Receipt.EMITTED;
                    }
                }
            }
            return best;
        }

        private boolean anySegmentExecuted() {
            DspHandle handle = sd.dsp();
            if (!handle.isCompiled()) {
                return false;
            }
            for (int segment = 0; segment < handle.numSegments(); segment++) {
                JsonObject audit = new JsonParser().parse(handle.segmentCompilationAudit(segment)).getAsJsonObject();
                if (audit.has("backendExecutedThisInvocation")
                        && audit.get("backendExecutedThisInvocation").getAsBoolean()) {
                    return true;
                }
            }
            return false;
        }

        private String executedBy() {
            DspHandle handle = sd.dsp();
            if (!handle.isCompiled()) {
                return "executedBy=[uncompiled]";
            }
            List<String> backends = new ArrayList<>();
            for (int segment = 0; segment < handle.numSegments(); segment++) {
                JsonObject audit = new JsonParser().parse(handle.segmentCompilationAudit(segment)).getAsJsonObject();
                backends.add(audit.has("executedByBackend") ? audit.get("executedByBackend").getAsString() : "?");
            }
            return "executedBy=" + backends;
        }

        String summary(int lastStep, Cadence cadence) {
            return label() + "/" + lastStep + "/" + cadence + " evidence:" + trail;
        }

        @Override
        public void close() {
            try {
                if (pin != null) pin.close();
            } finally {
                sd.close();
                reference.close();
            }
        }
    }
}
