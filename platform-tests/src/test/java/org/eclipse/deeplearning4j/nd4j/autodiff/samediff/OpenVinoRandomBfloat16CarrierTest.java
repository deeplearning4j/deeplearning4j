/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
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

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.RandomOp;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.api.ops.random.impl.PoissonDistribution;
import org.nd4j.linalg.api.ops.random.impl.TruncatedNormalDistribution;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * BFLOAT16 random rows on the OpenVINO lane: {@code random/TruncatedNormalDistribution}
 * ({@code distribution_truncated}) and {@code random/PoissonDistribution}
 * ({@code distribution_poisson}, in both its multiplication regime and its rejection regime).
 *
 * <p>OpenVINO is a delegation lane (ADR-0184): a row is the lane's only when every primitive its
 * program walks is on the lane's vendor op list, and the lane composes nothing to cover one that
 * is not. Truncated normal's program walks sqrt, log, sin, cos and the comparison, select and
 * conversion ops, all of them mapped. Poisson's program carries both of its regimes whichever one a
 * graph draws from, and its Knuth limit is {@code exp(-lambda)}, an Exp the lane admits at f32 compute like every
 * other OpenVINO transcendental. Each case is driven by the row's census cell, the Poisson rows
 * included: a cell that admits the row is built on OpenVINO and compared bit for bit with the native
 * sampler; a cell that declines it states the lane's own reason, OpenVINO must refuse the pin, and
 * the plan must draw the native sampler's bits.
 *
 * <p>On a host whose CPU has no native BFLOAT16 compute, every row the lane takes ends in the
 * shared f32 to BFLOAT16 narrowing ({@code composeFloatToBfloat16Bits}, ConversionCompositions.h):
 * shifts, masks and an add over the draw's 32-bit pattern. The CPU plugin has no unsigned 32-bit
 * element type, so the lane holds that pattern on its i32 carrier; it holds every BOOL (a Select
 * condition, the flags a loop carries) as u8 {0,1}. A node of either kind that reaches
 * {@code compile_model} in its own element type makes the plugin refuse the island. The cases
 * hold on every host: where the CPU computes BFLOAT16 natively the same rows take the plugin's own
 * conversion.
 *
 * <p>{@link #bfloat16RowBuildsOnOpenVinoAndDrawsTheNativeBits} pins every segment of a one-op
 * plan whose row the census admits to OpenVINO, requires the lane to compile the sampler itself
 * (never to supply it natively inside the island) and compares the raw BFLOAT16 storage bits of
 * every draw with the native sampler's for the same generator state. For a row the lane declines
 * (its census cell) it holds the plan to the
 * native sampler's bits and to no segment compiled by OpenVINO.
 *
 * <p>{@link #probeVerdictIsTheBuildOutcome} holds the census cell, which is the admission probe's
 * verdict, to the build. The probe compiles the model it emitted through the backend's own compile
 * step ({@code OpenVinoGraphBackend::compileIslandModel}, the step the island build calls), so a
 * row it admits builds, and a row whose compile the plugin refuses is an {@code EMISSION_DEFECT}
 * cell that OpenVINO refuses to take, never an admitted island that fails after admission. A row
 * a table refuses is a decline at admission, before the probe, and the pin is refused with the
 * lane's reason.
 *
 * <p>{@link #bfloat16RowBuildsBesideAFloat32Op} builds the same rows in a segment that also holds
 * a FLOAT32 op. An island is compiled under one precision decided over all of its dispatches
 * ({@code OpenVinoGraphBackend::islandPrecision}): BFLOAT16 where the host computes it natively and
 * every dispatch of the island does, FLOAT32 otherwise. The one-row plan above is the BFLOAT16-only
 * island and this plan is the mixed one, and a row its census cell admits must build and draw the
 * native bits in both. The probe compiled the row under every precision such an island can take
 * ({@code OpenVinoGraphBackend::islandPrecisionsOf}); {@link OpenVinoIslandPrecisionSourceTest}
 * pins that the island build chooses only from those sets. A row the census declines runs
 * natively beside the FLOAT32 op, whose result stays exact.
 *
 * <p>{@link #pinnedCanonicalNanSurvivesTheCarrierRoundTrip} narrows FLOAT32 NaNs of every sign and
 * payload into HALF and BFLOAT16 inside one island and reads the narrowed storage bits. Every NaN
 * must come out of the island as a NaN. Its payload and sign are free: a float-to-float cast is
 * VALUE_COMPUTE (ADR-0154 Rule 1 and the 2026-11-28 cast ruling), so the canonical word
 * {@code composePinCanonicalNan} stores is native behaviour, not the contract. Every other value
 * must narrow exactly as native narrows it.
 *
 * <p>Run:
 * <pre>
 * cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-native \
 *   -Dtest=OpenVinoRandomBfloat16CarrierTest,OpenVinoIslandPrecisionSourceTest 2&gt;&amp;1 | tee /tmp/openvino-bf16-random.log
 * </pre>
 */
class OpenVinoRandomBfloat16CarrierTest {
    private static final LaneUnderTest LANE = LaneUnderTest.OPENVINO;
    private static final DataType DTYPE = DataType.BFLOAT16;
    private static final long SEED_A = 42L;
    private static final long SEED_B = 12345L;
    /** An odd extent, so no vector width or sampler pair width divides it. */
    private static final int PROBE_SIZE = 257;
    private static final Map<String, INDArray> NO_INPUTS = Collections.emptyMap();

    private boolean previousHelpers;
    private boolean previousDsp;
    private String previousDspProperty;
    /** Every lane pin this test took, each before its plan's first compiling call; closed in {@link #tearDown}. */
    private final List<LaneUnderTest.LanePin> pins = new ArrayList<>();

    @BeforeEach
    void setUp() {
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        previousDspProperty = System.getProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED);
        assumeTrue(Nd4j.getBackend().getClass().getName().toLowerCase().contains("native"),
                "the OpenVINO lane runs on the native CPU backend");
        LANE.requireRunnable();
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
        // The sampler the draws are compared with is the artifact's own, not a platform helper's.
        Nd4j.getEnvironment().allowHelpers(false);
    }

    @AfterEach
    void tearDown() {
        AssertionError unclosed = null;
        for (LaneUnderTest.LanePin pin : pins) {
            try {
                pin.close();
            } catch (AssertionError | RuntimeException failure) {
                if (unclosed == null) unclosed = new AssertionError("a lane pin did not close cleanly", failure);
                else unclosed.addSuppressed(failure);
            }
        }
        pins.clear();
        restoreSettings();
        if (unclosed != null) throw unclosed;
    }

    private void restoreSettings() {
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        if (previousDspProperty == null) System.clearProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED);
        else System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, previousDspProperty);
    }

    private interface GraphBuilder {
        SDVariable apply(SameDiff sd, int size);
    }

    private interface OracleBuilder {
        RandomOp apply(INDArray into);
    }

    /**
     * One real random row at BFLOAT16: its KernelSpec row, the op name its compilation audit
     * carries, the graph that draws it and the native sampler the
     * draw is compared with.
     */
    private enum Row {
        TRUNCATED_NORMAL("random/TruncatedNormalDistribution", "distribution_truncated",
                (sd, size) -> sd.random().normalTruncated(-0.73, 1.125, DTYPE, size),
                into -> new TruncatedNormalDistribution(into, -0.73, 1.125)),
        POISSON_MULTIPLICATION("random/PoissonDistribution", "distribution_poisson",
                (sd, size) -> sd.random().poisson(3.713, DTYPE, size),
                into -> new PoissonDistribution(into, 3.713)),
        POISSON_REJECTION("random/PoissonDistribution", "distribution_poisson",
                (sd, size) -> sd.random().poisson(37.25, DTYPE, size),
                into -> new PoissonDistribution(into, 37.25));

        final String kernelSpecRow;
        final String auditName;
        final GraphBuilder graph;
        final OracleBuilder oracle;

        Row(String kernelSpecRow, String auditName, GraphBuilder graph, OracleBuilder oracle) {
            this.kernelSpecRow = kernelSpecRow;
            this.auditName = auditName;
            this.graph = graph;
            this.oracle = oracle;
        }
    }

    static Stream<Arguments> rows() {
        return Stream.of(Row.values()).map(row -> Arguments.of(row));
    }

    static Stream<Arguments> rowsAndSizes() {
        return Stream.of(Row.values())
                .flatMap(row -> Stream.of(7, 4097).map(size -> Arguments.of(row, size)));
    }

    /** The graph of one row at one extent, set up the way every DSP random test does. */
    private static SDVariable build(SameDiff sd, Row row, int size) {
        SDVariable out = row.graph.apply(sd, size);
        sd.setOutputs(out.name());
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        return out;
    }

    /** The refusal the lane gives a pin of a slot range it declines. */
    private static final String PIN_REFUSAL = "does not admit the segment's slot range";

    private static boolean admits(KernelSpecContract.CoverageCell cell) {
        return "CENTRAL_TYPED_ADMISSION".equals(cell.getVerdict());
    }

    /**
     * OpenVINO's census cell for {@code row} at BFLOAT16: the admission probe's verdict.
     */
    private static KernelSpecContract.CoverageCell censusCell(Row row) {
        KernelSpecContract.CoverageCell cell =
                KernelSpecContract.coverage(row.kernelSpecRow, LANE.coverageEngineName, DTYPE);
        assertNotNull(cell, "the coverage census has no " + LANE.coverageEngineName + " cell for "
                + row.kernelSpecRow + " at " + DTYPE);
        return cell;
    }

    /**
     * A census cell that declines {@code row} states the lane's own reason: a verdict of DECLINE
     * with a non-empty detail. An emission defect is a decline the probe reached (it compiled the
     * model the lane emitted and the plugin refused it); a row a table refuses declines at
     * admission, before the probe, with the table's reason.
     */
    private static void assertDeclineIsStated(KernelSpecContract.CoverageCell cell, String context) {
        String text = context + ": " + cell.getVerdict() + " " + cell.getCause() + " " + cell.getDetail();
        assertEquals("DECLINE", cell.getVerdict(), text);
        String detail = cell.getDetail() == null ? "" : cell.getDetail();
        assertFalse(detail.isEmpty(), text + ": a decline states no reason");
    }

    /**
     * Pins the graph to OpenVINO before the plan's first, compiling execution
     * ({@link LaneUnderTest#pinBeforeFirstCompile}), executes it once, then proves no segment was declined.
     */
    private DspHandle pinToOpenVino(SameDiff sd, SDVariable out, String context) {
        LaneUnderTest.LanePin pin = LANE.pinBeforeFirstCompile(sd, context);
        pins.add(pin);
        try {
            sd.outputSingle(NO_INPUTS, out.name());
        } catch (RuntimeException failure) {
            throw pin.attributed(failure, null, context);
        }
        DspHandle handle = sd.dsp();
        List<String> declines = LANE.selectForPlan(handle, context);
        assertTrue(declines.isEmpty(), context + ": OpenVINO declined a segment its census cell admits: " + declines);
        return handle;
    }

    /**
     * One draw from the generator state {@code seed} sets, taken by the plan's OpenVINO segments
     * after they have executed post-freeze. The state is restored before every execution of the
     * settle loop, so the returned draw consumed exactly what a fresh {@code setSeed(seed)} gives
     * the native sampler.
     */
    private static INDArray drawFrom(SameDiff sd, DspHandle handle, SDVariable out, long seed, String context) {
        Nd4j.getRandom().setSeed(seed);
        long root = Nd4j.getRandom().rootState();
        long node = Nd4j.getRandom().nodeState();
        return DspPlanCompilation.executeUntilLaneExecuted(handle,
                () -> Nd4j.getRandom().setStates(root, node),
                () -> sd.outputSingle(NO_INPUTS, out.name()),
                DspPlanCompilation.DEFAULT_MAX_LANE_SETTLE_CALLS, context);
    }

    /** The native sampler's storage bits for {@code row}, drawn from {@code seed}. */
    private static long[] nativeBits(Row row, int size, long seed) {
        try (INDArray expected = Nd4j.createUninitialized(DTYPE, size)) {
            Nd4j.getRandom().setSeed(seed);
            Nd4j.getExecutioner().exec(row.oracle.apply(expected));
            return rawBits(expected);
        }
    }

    /** Actual storage bits of a BFLOAT16 array, NaN payloads included. */
    private static long[] rawBits(INDArray array) {
        assertEquals(DTYPE, array.dataType(), "raw-bit signature dtype");
        int length = Math.toIntExact(array.length());
        long[] bits = new long[length];
        if (length == 0) return bits;
        try (INDArray dense = array.dup('c')) {
            ByteBuffer bytes = dense.data().asNio();
            for (int i = 0; i < length; i++) {
                bits[i] = bytes.getShort(Math.multiplyExact(i, DTYPE.width())) & 0xffffL;
            }
        }
        return bits;
    }

    private static void assertBitsEqual(long[] nativeDraw, long[] planDraw, String context) {
        assertEquals(nativeDraw.length, planDraw.length, context + ": element count");
        for (int i = 0; i < nativeDraw.length; i++) {
            if (nativeDraw[i] != planDraw[i]) {
                fail(context + ": element " + i + " has raw bits 0x" + Long.toHexString(planDraw[i])
                        + " in the plan's output and 0x" + Long.toHexString(nativeDraw[i])
                        + " from the native sampler");
            }
        }
    }

    /**
     * Every segment of the plan was compiled by OpenVINO, and the audit shows the sampler compiled
     * by the lane itself: a native supply inside the island is not the lane building the row.
     */
    private static void assertCompiledByOpenVino(DspHandle handle, String opName, String context) {
        assertTrue(handle.numSegments() > 0, context + ": the plan has no segment");
        int audited = 0;
        for (int segment = 0; segment < handle.numSegments(); segment++) {
            String backend = handle.segmentCompiledBackend(segment);
            assertTrue(LANE.ownsCompiledSegment(backend),
                    context + ": segment " + segment + " was compiled by " + backend);
            String json = handle.segmentCompilationAudit(segment);
            assertTrue(json != null && !json.isEmpty(), context + ": segment " + segment + " has no audit");
            JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
            assertEquals(backend, audit.get("compiledByBackend").getAsString(), context + ": " + json);
            for (JsonElement element : audit.getAsJsonArray("operations")) {
                JsonObject op = element.getAsJsonObject();
                if (!opName.equals(op.get("opName").getAsString())) continue;
                assertTrue(op.get("wasCompiled").getAsBoolean() && !op.get("isNativeHandled").getAsBoolean(),
                        context + ": OpenVINO did not compile the sampler itself: " + op);
                audited++;
            }
        }
        assertEquals(1, audited, context + ": " + opName + " is audited exactly once");
        assertEquals(0, handle.lastExecSegmentsFailed(), context + ": a segment failed to execute");
    }

    /**
     * A stage of building and executing an island whose census cell admits it. A stage that throws
     * is an admitted island that failed to build: admission and build disagree.
     */
    private static <T> T admitted(String context, Supplier<T> stage) {
        try {
            return stage.get();
        } catch (RuntimeException failure) {
            throw new AssertionError(context + ": the census cell admits the row, but building it on OpenVINO failed: "
                    + failure.getMessage(), failure);
        }
    }

    /**
     * No segment of the plan was compiled by OpenVINO: the slot range the lane declines ran on the
     * segment's own native path.
     */
    private static void assertNoSegmentCompiledByOpenVino(DspHandle handle, String context) {
        assertTrue(handle.numSegments() > 0, context + ": the plan has no segment");
        for (int segment = 0; segment < handle.numSegments(); segment++) {
            String backend = handle.segmentCompiledBackend(segment);
            assertFalse(LANE.ownsCompiledSegment(backend), context + ": segment " + segment + " was compiled by "
                    + backend + ", though the lane refuses its slot range");
        }
    }

    /**
     * Compiles the plan under OpenVINO's PREFERRED pin ({@link LaneUnderTest#preferBeforeFirstCompile}: only
     * OpenVINO is offered, and its decline runs native), then pins every segment to OpenVINO: the lane refuses
     * each pin with its own reason, and no segment ends up compiled by it. A row the census declines is never
     * admitted and then failed. The refusals are returned.
     */
    private List<String> assertEveryPinRefused(Row row, SameDiff sd, SDVariable out, String context) {
        pins.add(LANE.preferBeforeFirstCompile(sd, row.kernelSpecRow, DTYPE, context));
        sd.outputSingle(NO_INPUTS, out.name());
        DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, context);
        List<String> declines = LANE.selectForPlan(handle, context);
        assertFalse(declines.isEmpty(), context + ": OpenVINO accepted a pin its census cell declines");
        for (String decline : declines) {
            assertTrue(decline.contains(PIN_REFUSAL), decline);
        }
        assertNoSegmentCompiledByOpenVino(handle, context);
        return declines;
    }

    /**
     * The plan of a row the lane declines runs the native sampler: for three generator states (the
     * first repeated) one execution draws the native sampler's raw BFLOAT16 bits for that state.
     */
    private static void assertPlanDrawsTheNativeBits(Row row, int size, SameDiff sd, SDVariable out, String context) {
        for (long seed : new long[] {SEED_A, SEED_B, SEED_A}) {
            String draw = context + " seed=" + seed;
            long[] nativeDraw = nativeBits(row, size, seed);
            Nd4j.getRandom().setSeed(seed);
            INDArray actual = sd.outputSingle(NO_INPUTS, out.name());
            assertEquals(DTYPE, actual.dataType(), draw + ": output dtype");
            assertBitsEqual(nativeDraw, rawBits(actual), draw);
        }
    }

    /**
     * Pinned to OpenVINO, a BFLOAT16 random row the census admits builds, the lane compiles the
     * sampler, and each draw matches the native sampler bit for bit: for three generator states (the
     * first repeated, so the plan's replay re-reads the state) at an odd extent and at a large one.
     * A row the census declines states the lane's reason in the refusal of every pin, and its plan
     * draws the native sampler's bits.
     */
    @ParameterizedTest(name = "{0} n={1}")
    @MethodSource("rowsAndSizes")
    void bfloat16RowBuildsOnOpenVinoAndDrawsTheNativeBits(Row row, int size) {
        String context = row + " " + DTYPE + " n=" + size;
        KernelSpecContract.CoverageCell cell = censusCell(row);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable out = build(sd, row, size);
            if (!admits(cell)) {
                assertDeclineIsStated(cell, context);
                assertEveryPinRefused(row, sd, out, context);
                assertPlanDrawsTheNativeBits(row, size, sd, out, context);
                return;
            }
            DspHandle handle = pinToOpenVino(sd, out, context);
            for (long seed : new long[] {SEED_A, SEED_B, SEED_A}) {
                String draw = context + " seed=" + seed;
                long[] nativeDraw = nativeBits(row, size, seed);
                INDArray actual = drawFrom(sd, handle, out, seed, draw);
                assertEquals(DTYPE, actual.dataType(), draw + ": output dtype");
                assertBitsEqual(nativeDraw, rawBits(actual), draw);
                assertCompiledByOpenVino(handle, row.auditName, draw);
            }
        }
    }

    /**
     * The census cell and the build agree for each real BFLOAT16 random row. A cell that admits the
     * row is a row that builds on OpenVINO and draws the native bits: the probe has already compiled
     * the emitted model with the backend's own compile step, so the build cannot fail where the
     * probe passed. A cell that declines states the lane's reason (an {@code EMISSION_DEFECT} where
     * the probe ran the real emission and compile and the plugin refused it, or the vendor list's
     * rejection where a table refuses the row at admission, before the
     * probe) and OpenVINO refuses every pin of the plan, so the row is never admitted and then
     * failed.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("rows")
    void probeVerdictIsTheBuildOutcome(Row row) {
        String context = row + " " + DTYPE;
        KernelSpecContract.CoverageCell cell = censusCell(row);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable out = build(sd, row, PROBE_SIZE);
            if (admits(cell)) {
                long[] nativeDraw = nativeBits(row, PROBE_SIZE, SEED_A);
                DspHandle handle = admitted(context, () -> pinToOpenVino(sd, out, context));
                long[] openVinoDraw = admitted(context, () -> rawBits(drawFrom(sd, handle, out, SEED_A, context)));
                assertBitsEqual(nativeDraw, openVinoDraw, context);
                assertCompiledByOpenVino(handle, row.auditName, context);
            } else {
                assertDeclineIsStated(cell, context);
                assertEveryPinRefused(row, sd, out, context);
            }
        }
    }

    /** The name of the FLOAT32 placeholder the cases below feed. */
    private static final String FEED = "feed";

    /** NaNs of both signs, quiet and signalling, with and without payload bits, as FLOAT32 patterns. */
    private static final int[] NAN_PATTERNS = {
            0x7fc00000, 0xffc00000, 0x7fc00001, 0xffc12345, 0x7f800001, 0xff800001, 0x7fa00000, 0x7fffffff, 0xffffffff
    };

    /**
     * FLOAT32 patterns on the rounding edges of both targets, which the NaN pin must leave alone:
     * the zeros, 1.0 and -2.5, HALF's largest finite value and its overflow tie (65504, 65520),
     * HALF's smallest denormal and the tie below it, FLOAT32's largest finite value, the BFLOAT16
     * ties that round down and up, and both infinities.
     */
    private static final int[] EDGE_PATTERNS = {
            0x00000000, 0x80000000, 0x3f800000, 0xc0200000, 0x477fe000, 0x477ff000, 0x33800000, 0x33000000,
            0x7f7fffff, 0x3f808000, 0x3f818000, 0x7f800000, 0xff800000
    };

    /**
     * A FLOAT32 array whose elements carry exactly {@code patterns}, built from raw bytes so that no
     * NaN payload is rewritten on the way in.
     */
    private static INDArray floatsFromBits(int[] patterns) {
        ByteBuffer bytes = ByteBuffer.allocateDirect(Math.multiplyExact(patterns.length, Integer.BYTES))
                .order(ByteOrder.nativeOrder());
        for (int pattern : patterns) bytes.putInt(pattern);
        bytes.rewind();
        DataBuffer buffer = Nd4j.createBuffer(bytes, DataType.FLOAT, (long) patterns.length);
        return Nd4j.create(buffer, (long) patterns.length);
    }

    /** Actual storage bits of an array of any element width, NaN payloads included. */
    private static long[] bitsOf(INDArray array) {
        return RandomFamilyRawBitParityTest.rawBitSignature(array, array.dataType());
    }

    /** Finite FLOAT32 patterns of both signs for the op that sits beside the BFLOAT16 row. */
    private static int[] feedPatterns(int size) {
        int[] patterns = new int[size];
        for (int i = 0; i < size; i++) {
            float magnitude = 0.25f + i * 0.37f;
            patterns[i] = Float.floatToRawIntBits(i % 3 == 0 ? -magnitude : magnitude);
        }
        return patterns;
    }

    /**
     * Every segment of the plan was compiled by OpenVINO and every operation the audit lists was
     * compiled by the lane itself, none supplied natively inside the island.
     */
    private static void assertEveryOperationCompiledByOpenVino(DspHandle handle, String context) {
        assertTrue(handle.numSegments() > 0, context + ": the plan has no segment");
        int audited = 0;
        for (int segment = 0; segment < handle.numSegments(); segment++) {
            String backend = handle.segmentCompiledBackend(segment);
            assertTrue(LANE.ownsCompiledSegment(backend),
                    context + ": segment " + segment + " was compiled by " + backend);
            String json = handle.segmentCompilationAudit(segment);
            assertTrue(json != null && !json.isEmpty(), context + ": segment " + segment + " has no audit");
            JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
            for (JsonElement element : audit.getAsJsonArray("operations")) {
                JsonObject op = element.getAsJsonObject();
                assertTrue(op.get("wasCompiled").getAsBoolean() && !op.get("isNativeHandled").getAsBoolean(),
                        context + ": OpenVINO did not compile the operation itself: " + op);
                audited++;
            }
        }
        assertTrue(audited > 0, context + ": the audit lists no operation");
        assertEquals(0, handle.lastExecSegmentsFailed(), context + ": a segment failed to execute");
    }

    /**
     * A BFLOAT16 row built in a segment that also holds a FLOAT32 op. {@link
     * #bfloat16RowBuildsOnOpenVinoAndDrawsTheNativeBits} builds the row alone, the BFLOAT16-only
     * island: on a host that computes BFLOAT16 natively that island is compiled under BFLOAT16. Here
     * the row sits beside {@code abs} over a FLOAT32 placeholder, the dispatches of the island no
     * longer all compute BFLOAT16, and the island is compiled under FLOAT32. The probe compiled the
     * row under both precisions (OpenVinoGraphBackend::islandPrecisionsOf), so a row its census cell
     * admits builds in either island and draws the native bits in both, and the FLOAT32 op's
     * result is exact. Which dispatches share an island is the plan's grouping of consecutive
     * admitted slots; every operation of every segment must be compiled by the lane itself. A row
     * the census declines is refused by the lane and runs natively: the plan's draw is the native
     * sampler's bits, and the
     * FLOAT32 op's result beside it stays exact.
     */
    @ParameterizedTest(name = "{0} n={1} beside FLOAT32")
    @MethodSource("rowsAndSizes")
    void bfloat16RowBuildsBesideAFloat32Op(Row row, int size) {
        String context = row + " " + DTYPE + " beside FLOAT32 abs n=" + size;
        KernelSpecContract.CoverageCell cell = censusCell(row);
        boolean laneTakesRow = admits(cell);
        if (!laneTakesRow) assertDeclineIsStated(cell, context);
        int[] patterns = feedPatterns(size);
        long[] expectedMagnitude = new long[size];
        for (int i = 0; i < size; i++) expectedMagnitude[i] = patterns[i] & 0x7fffffffL;
        Map<String, INDArray> inputs = Collections.singletonMap(FEED, floatsFromBits(patterns));
        try (SameDiff sd = SameDiff.create()) {
            SDVariable draw = row.graph.apply(sd, size);
            SDVariable feed = sd.placeHolder(FEED, DataType.FLOAT, size);
            SDVariable magnitude = sd.math().abs("magnitude", feed);
            sd.setOutputs(draw.name(), magnitude.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            // Pinned before the first, compiling call: EXCLUSIVE where the census admits the row, PREFERRED
            // (OpenVINO, then native) where it declines it -- both ops of the graph, the row and the abs.
            LaneUnderTest.LanePin pin = laneTakesRow ? LANE.pinBeforeFirstCompile(sd, context)
                    : LANE.preferBeforeFirstCompile(sd, row.kernelSpecRow, DTYPE, context);
            pins.add(pin);
            try {
                sd.output(inputs, draw.name(), magnitude.name());
            } catch (RuntimeException failure) {
                throw pin.attributed(failure, null, context);
            }
            DspHandle handle = sd.dsp();
            List<String> declines = LANE.selectForPlan(handle, context);
            if (laneTakesRow) {
                assertTrue(declines.isEmpty(),
                        context + ": OpenVINO declined a segment its census cell admits: " + declines);
            } else {
                // The sampler's slot range is the one the lane refuses; the abs beside it is a segment of its own
                // (pinned to the lane) or part of the refused range, and either way its result below is exact.
                assertFalse(declines.isEmpty(), context + ": OpenVINO accepted a pin the lane declines");
                for (String decline : declines) {
                    assertTrue(decline.contains(PIN_REFUSAL), decline);
                }
            }
            for (long seed : new long[] {SEED_A, SEED_B}) {
                String draws = context + " seed=" + seed;
                long[] nativeDraw = nativeBits(row, size, seed);
                Nd4j.getRandom().setSeed(seed);
                long root = Nd4j.getRandom().rootState();
                long node = Nd4j.getRandom().nodeState();
                Map<String, INDArray> actual;
                if (laneTakesRow) {
                    actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                            () -> Nd4j.getRandom().setStates(root, node),
                            () -> sd.output(inputs, draw.name(), magnitude.name()),
                            DspPlanCompilation.DEFAULT_MAX_LANE_SETTLE_CALLS, draws);
                } else {
                    // The refused segment never executes in the lane, so the plan is not settled against it: one
                    // execution from the seeded state is the native sampler's draw beside the lane's (or native) abs.
                    actual = sd.output(inputs, draw.name(), magnitude.name());
                    assertEquals(0, handle.lastExecSegmentsFailed(), draws + ": a segment failed to execute");
                }
                assertBitsEqual(nativeDraw, rawBits(actual.get(draw.name())), draws);
                assertBitsEqual(expectedMagnitude, bitsOf(actual.get(magnitude.name())), draws + " abs");
                if (laneTakesRow) assertCompiledByOpenVino(handle, row.auditName, draws);
            }
        }
    }

    /** Native's narrowing of {@code source} into {@code type}, as storage bits. */
    private static long[] nativeNarrowedBits(INDArray source, DataType type) {
        try (INDArray narrowed = source.castTo(type)) {
            return bitsOf(narrowed);
        }
    }

    /**
     * The narrowing {@code actual} of {@code patterns} into {@code type}, at its storage bits, against native's
     * narrowing under the parity oracle on words ({@link KernelCatalogComparison#storageWordsAgree}). A NaN pattern
     * narrows to a NaN on both sides, of any payload and sign. Every other pattern narrows to native's exact word.
     */
    private static void assertNarrowedBits(DataType type, long[] nativeBits, INDArray actual, int[] patterns,
                                           String context) {
        assertEquals(type, actual.dataType(), context + ": " + type + " output dtype");
        long[] bits = bitsOf(actual);
        assertEquals(patterns.length, bits.length, context + ": " + type + " element count");
        for (int i = 0; i < patterns.length; i++) {
            boolean nan = i < NAN_PATTERNS.length;
            if (nan && !Double.isNaN(KernelCatalogComparison.storageWordValue(type, nativeBits[i]))) {
                fail(context + ": native narrows the FLOAT32 NaN 0x" + Integer.toHexString(patterns[i]) + " to 0x"
                        + Long.toHexString(nativeBits[i]) + " in " + type + ", which is no NaN");
            }
            if (!KernelCatalogComparison.storageWordsAgree(type, nativeBits[i], bits[i])) {
                fail(context + ": the FLOAT32 pattern 0x" + Integer.toHexString(patterns[i]) + " narrows to 0x"
                        + Long.toHexString(bits[i]) + " in " + type + " on OpenVINO, not to 0x"
                        + Long.toHexString(nativeBits[i]) + (nan ? " (a NaN)" : " (native's narrowing)"));
            }
        }
    }

    /**
     * A NaN narrowed into HALF or BFLOAT16 is a NaN, whatever its sign and payload, and every other
     * value narrows as native narrows it. The lane holds the narrowed 16-bit pattern on its i32 carrier
     * and leaves the carrier at the storage boundary through u16 into a bitcast, so the bits cross the
     * carrier on their way into the island's value. One FLOAT32 placeholder is narrowed into both
     * targets in one island and each narrowing is read at its storage bits. A NaN must still be a NaN:
     * its payload and sign are not the contract (ADR-0154 Rule 1 and the 2026-11-28 cast ruling), so the
     * canonical pattern {@code composePinCanonicalNan} stores is not asserted. Every other pattern must
     * equal native's round-to-nearest-even narrowing.
     */
    @Test
    void pinnedCanonicalNanSurvivesTheCarrierRoundTrip() {
        String context = "FLOAT32 -> HALF and BFLOAT16";
        int[] patterns = new int[NAN_PATTERNS.length + EDGE_PATTERNS.length];
        System.arraycopy(NAN_PATTERNS, 0, patterns, 0, NAN_PATTERNS.length);
        System.arraycopy(EDGE_PATTERNS, 0, patterns, NAN_PATTERNS.length, EDGE_PATTERNS.length);
        try (INDArray source = floatsFromBits(patterns); SameDiff sd = SameDiff.create()) {
            long[] nativeHalf = nativeNarrowedBits(source, DataType.HALF);
            long[] nativeBfloat16 = nativeNarrowedBits(source, DataType.BFLOAT16);
            SDVariable x = sd.placeHolder(FEED, DataType.FLOAT, patterns.length);
            SDVariable half = sd.castTo("half", x, DataType.HALF);
            SDVariable bfloat16 = sd.castTo("bfloat16", x, DataType.BFLOAT16);
            sd.setOutputs(half.name(), bfloat16.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> inputs = Collections.singletonMap(FEED, source);
            Map<String, INDArray> actual = LANE.executeInLane(sd,
                    () -> sd.output(inputs, half.name(), bfloat16.name()), context);
            assertNarrowedBits(DataType.HALF, nativeHalf, actual.get(half.name()), patterns, context);
            assertNarrowedBits(DataType.BFLOAT16, nativeBfloat16, actual.get(bfloat16.name()), patterns, context);
            assertEveryOperationCompiledByOpenVino(sd.dsp(), context);
        }
    }
}
