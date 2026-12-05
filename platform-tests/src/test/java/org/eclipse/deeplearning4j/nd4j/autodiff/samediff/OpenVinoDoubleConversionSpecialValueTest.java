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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.factory.Nd4j;

/**
 * DOUBLE conversions on the OpenVINO lane against native's eager cast, bit for bit. The CPU plugin runs no 8-byte
 * Eltwise, so the lane decides every DOUBLE comparison on the value's 16-bit limbs: composeFloatWiden's HALF NaN pin
 * (HALF -&gt; DOUBLE), narrowRealDeviceNan's overflow-to-infinity patch and composePinCanonicalNan (DOUBLE -&gt; FLOAT /
 * HALF / BFLOAT16), the saturating clamp (DOUBLE -&gt; INT / BYTE) and truthiness (DOUBLE -&gt; BOOL). The values are the
 * ones those decisions turn on: NaN of either sign and with a payload, both infinities and zeros, subnormals, the
 * largest finite values, and each narrowing's overflow bound (a tie, which is infinity) with the value just below it.
 * Every integer storage into DOUBLE is the plugin's own held Convert (UINT32 through its UINT64 words) and runs over
 * INTEGER_VALUES: each width's extremes, INT64 / UINT64 past 2^53 where the conversion rounds to nearest even (2^53 + 1
 * and 2^53 + 3 are ties), UINT32 and UINT64 past their signed halves, and 2^24 + 1, which an f32 step would round.
 * BOOL into DOUBLE (FROM_BOOL) is the same held Convert over INTEGER_VALUES cast to BOOL (0 is false, every other
 * value true).
 *
 * <p>The comparison is {@link KernelCatalogComparison#assertBitExact}: every finite word, infinity and integer result
 * exactly, and a NaN against any NaN. A float-to-float cast is VALUE_COMPUTE (ADR-0154 Rule 1 and the 2026-11-28 cast
 * ruling), so the NaN words those pins store are native behaviour, not the contract.
 *
 * <p>No cast is skipped (ADR-0201 D5): every one runs under AUTO with OpenVINO enabled and matches native's eager cast
 * bit for bit. The census verdict decides which run that is. A cell the OpenVINO vendor table admits
 * (CENTRAL_TYPED_ADMISSION) takes the lane's exclusive pin and must be compiled by OpenVINO, with no native supplier
 * inside. A cell it declines (a cast the CPU plugin cannot run at f64) takes the preferred pin: OpenVINO alone is
 * offered the slot, and its decline runs the slot native (ADR-0201 D7.1). The run must not fail, and no segment may be
 * compiled by OpenVINO. A missing census cell, any other verdict, a throw, or a parity miss fails. A parity miss on an
 * admitted cell is an OpenVINO defect. The census cells this unit exists for (fill / strided_slice F16&gt;F64,
 * random_gamma F64&gt;F32/F16/BF16) are also held by
 * {@code KernelSpecLaneRowParityTest#openVinoDoubleConversionCensusCellsMatchNative}.
 *
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-native \
 *       -Dtest='OpenVinoDoubleConversionSpecialValueTest#conversionMatchesNativeBitForBit*' 2&gt;&amp;1 \
 *       | tee /tmp/ov-double-conversion.log
 * </pre>
 */
@Tag("dsp")
@Isolated("Changes the process-wide DSP and vendor-helper switches")
class OpenVinoDoubleConversionSpecialValueTest {

    private static final LaneUnderTest LANE = LaneUnderTest.OPENVINO;
    private static final String CAST_ROW = "cast";
    private static final String ADMITTED = "CENTRAL_TYPED_ADMISSION";
    private static final String DECLINE = "DECLINE";

    private static final double[] VALUES = {
            Double.NaN, Double.longBitsToDouble(0xFFF8000000000000L), Double.longBitsToDouble(0x7FF0000000000001L),
            Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, 0.0, -0.0,
            Double.MIN_VALUE, -Double.MIN_VALUE, Double.MIN_NORMAL, 1e-310,
            Double.MAX_VALUE, -Double.MAX_VALUE, 1e300, -1e300,
            // FLOAT32: its largest finite value, its overflow bound (2 - 2^-24) * 2^127 and the value just below it
            Float.MAX_VALUE, 0x1.ffffffp127, -0x1.ffffffp127, Math.nextDown(0x1.ffffffp127),
            // BFLOAT16: its overflow bound (2 - 2^-8) * 2^127 and the value just below it
            0x1.ffp127, -0x1.ffp127, Math.nextDown(0x1.ffp127),
            // HALF: its largest finite value, its overflow bound 65520 and the value just below it
            65504.0, 65520.0, -65520.0, Math.nextDown(65520.0),
            // FLOAT32 and HALF subnormals, values the narrowings round, and the integer clamps' edges
            0x1.0p-149, 0x1.0p-24, 1.0 / 3.0, -2.5, 7.0, -129.5, 127.5, 3.0e9, -3.0e9};

    // An integer source's values, cast from LONG (a two's-complement wrap into the narrower widths, the same bytes
    // into UINT64: -1 is UINT64_MAX and Long.MIN_VALUE is 2^63).
    private static final long[] INTEGER_VALUES = {
            0L, 1L, -1L, 127L, -128L, 255L, 32767L, -32768L, 65535L,
            Integer.MAX_VALUE, Integer.MIN_VALUE, 0x80000000L, 0x80000001L, 0xFFFFFFFFL, (1L << 24) + 1,
            (1L << 53) - 1, 1L << 53, (1L << 53) + 1, (1L << 53) + 2, (1L << 53) + 3, -(1L << 53) - 1, -(1L << 53) - 3,
            Long.MAX_VALUE, Long.MAX_VALUE - 512, Long.MAX_VALUE - 1024, Long.MIN_VALUE, Long.MIN_VALUE + 1,
            0x8000000000000401L, 0xC000000000000001L};

    static Stream<Arguments> cases() {
        final List<Arguments> cases = new ArrayList<>();
        for (DataType to : new DataType[] {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.INT,
                DataType.BYTE, DataType.BOOL})
            cases.add(Arguments.of(DataType.DOUBLE, to));
        for (DataType from : new DataType[] {DataType.HALF, DataType.FLOAT, DataType.BFLOAT16, DataType.BYTE,
                DataType.UBYTE, DataType.SHORT, DataType.UINT16, DataType.INT, DataType.UINT32, DataType.LONG,
                DataType.UINT64, DataType.BOOL})
            cases.add(Arguments.of(from, DataType.DOUBLE));
        return cases.stream();
    }

    /** The cast's input: INTEGER_VALUES for an integer or BOOL source, VALUES otherwise, each cast into `from`. */
    private static INDArray input(DataType from) {
        return from.isIntType() || from == DataType.BOOL ? Nd4j.createFromArray(INTEGER_VALUES).castTo(from)
                                : Nd4j.createFromArray(VALUES).castTo(from);
    }

    private boolean prepared;
    private boolean previousHelpers;
    private boolean previousDsp;

    @BeforeEach
    void setUp() {
        // The lane's own gate: in OpenVINO's batch a lane that cannot run FAILS; elsewhere it is not this batch's lane.
        LANE.requireRunnable();
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Nd4j.getEnvironment().allowHelpers(false);
        prepared = true;
    }

    @AfterEach
    void tearDown() {
        if (!prepared) return;
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        prepared = false;
    }

    @ParameterizedTest(name = "{0} -> {1}")
    @MethodSource("cases")
    void conversionMatchesNativeBitForBit(DataType from, DataType to) {
        final String cell = LANE.name() + "/" + CAST_ROW + "/" + LaneUnderTest.coverageKeyToken(from, to);
        // A cast with no census cell would read as DECLINE (LaneUnderTest#coverageVerdict): a wrong key, never routing.
        assertNotNull(KernelSpecContract.coverage(CAST_ROW, LANE.coverageEngineName, from, to),
                cell + ": the coverage census has no cell for this cast");
        final String verdict = LANE.coverageVerdict(CAST_ROW, from, to);
        final String census = verdict + ": " + LANE.coverageCause(CAST_ROW, from, to);

        final Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", input(from));
        final long length = inputs.get("x").length();
        final INDArray expected;
        try (SameDiff eager = graph(from, to, length)) {
            expected = WholeSpaceLaneRun.runEager(eager, inputs, WholeSpaceLaneRun.noGenerator(), "out").get("out");
        }
        final INDArray actual;
        try (SameDiff sd = graph(from, to, length)) {
            prepareAuto(sd);
            if (ADMITTED.equals(verdict)) {
                actual = runOnOpenVino(cell, sd, inputs);
            } else if (DECLINE.equals(verdict)) {
                actual = runDeclinedNative(cell, census, sd, from, to, inputs);
            } else {
                // The OpenVINO vendor table registers no native-region mechanism, so it books no SUPPLY.
                fail(cell + ": unexpected OpenVINO census verdict (" + census + ")");
                return;
            }
        }
        KernelCatalogComparison.assertBitExact(cell + " (" + census + ")", expected, actual);
    }

    private static SameDiff graph(DataType from, DataType to, long length) {
        final SameDiff sd = SameDiff.create();
        final SDVariable x = sd.placeHolder("x", from, length);
        x.castTo("out", to);
        sd.setOutputs("out");
        return sd;
    }

    /** AUTO with DSP on: the plan's own mode, in which OpenVINO is one candidate and a declined slot runs native. */
    private static void prepareAuto(SameDiff sd) {
        InferenceSession.setDynamicShapePlanEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
    }

    /**
     * An admitted cast: the lane's EXCLUSIVE pin before the first, compiling call (LaneUnderTest#executeInLane, which
     * fails on any declined segment), executed until the lane ran it, then compiled by OpenVINO with no native
     * supplier inside. A refusal, a throw or a compile elsewhere fails.
     */
    private static INDArray runOnOpenVino(String cell, SameDiff sd, Map<String, INDArray> inputs) {
        final INDArray actual;
        try {
            actual = LANE.executeInLane(sd, () -> sd.output(inputs, "out").get("out").dup(), cell);
        } catch (RuntimeException thrown) {
            throw new AssertionError(cell + ": admitted by the census, yet the lane's run threw: " + thrown, thrown);
        }
        final DspHandle handle = sd.dsp();
        assertTrue(handle.numSegments() > 0, cell + ": a segment is required");
        final String compiled = handle.segmentCompiledBackend(0);
        assertTrue(LANE.ownsCompiledSegment(compiled), cell + ": segment 0 was not compiled by OpenVINO, was " + compiled);
        final String audit = handle.segmentCompilationAudit(0);
        assertTrue(audit != null && audit.contains("\"wasCompiled\":true") && !audit.contains("\"isNativeHandled\":true"),
                cell + ": the lane did not compile segment 0 without a native supplier: " + audit);
        return actual;
    }

    /**
     * A declined cast (ADR-0201 D7.1): the PREFERRED pin before the first, compiling call offers each slot to OpenVINO
     * alone, and its decline runs the slot native. The run must not fail, OpenVINO must have been a candidate, and no
     * segment may be compiled by OpenVINO.
     */
    private static INDArray runDeclinedNative(String cell, String census, SameDiff sd, DataType from, DataType to,
                                              Map<String, INDArray> inputs) {
        final INDArray actual;
        try (LaneUnderTest.LanePin pin = LANE.preferBeforeFirstCompile(sd, CAST_ROW, from, to, cell)) {
            try {
                sd.output(inputs, "out");
                actual = sd.output(inputs, "out").get("out").dup();
            } catch (RuntimeException failure) {
                throw pin.attributed(failure, null, cell + " (" + census + ": the declined slot must run native)");
            }
        }
        final DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, cell);
        assertTrue(handle.availableBackends().contains(LANE.segmentBackendName()),
                cell + ": OpenVINO was not a candidate of the plan: " + handle.availableBackends());
        for (int segment = 0; segment < handle.numSegments(); segment++) {
            final String backend = handle.segmentCompiledBackend(segment);
            assertFalse(LANE.ownsCompiledSegment(backend), cell + ": segment " + segment + " was compiled by " + backend
                    + " although the census declines the cast (" + census + ")");
        }
        return actual;
    }
}
