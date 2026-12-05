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

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The shared {@code SequenceMaskContract} does not decline INT64/UINT64 lengths for every lane
 * (CPU MLIR compares in full 64 bits); the central {@code admitSequenceMask} binds the lane at the
 * comparison type the lengths need (INT64/UINT64 for a runtime wide lengths tensor) and walks the
 * comparison through the lane's own table. OpenVINO is a delegation lane (ADR-0184): the CPU plugin
 * executes no 8-byte Eltwise node exactly, so the walk declines the node at that precision
 * ({@code openVinoUncomputablePrecision}, "has no exact op for a node computed in ...") and the
 * lane refuses the slot range. A runtime wide lengths tensor must therefore run
 * {@code sequence_mask} natively, outside the OpenVINO island and never as a native region inside
 * it, with the lane's reason in the pin's refusal, while INT32 lengths must still compile into
 * OpenVINO. Both stay bit-exact against the eager native op.
 *
 * <p><b>Run:</b> {@code cd platform-tests && mvn test -Dbackend.artifactId=nd4j-native
 * -Dtest=OpenVinoSequenceMaskLengthsTest 2>&1 | tee /tmp/ov-seqmask.log}
 */
@DisplayName("OpenVINO sequence_mask lengths dtype admission")
class OpenVinoSequenceMaskLengthsTest {

    private static final String OPENVINO = "OpenVINO";
    /** The refusal the lane gives a pin of a slot range it declines. */
    private static final String PIN_REFUSAL = "does not admit the segment's slot range";
    /**
     * The lane's reason for a node computed in a precision the CPU plugin has no exact op for
     * ({@code openVinoUncomputablePrecision}): the comparison of a runtime wide lengths tensor is computed in
     * INT64 or UINT64, and the plugin executes no 8-byte Eltwise node.
     */
    private static final String NO_EXACT_OP = "has no exact op for a node computed in";
    private static final int MAX_LEN = 6;
    private static final int RUNS = 6;
    private static final Pattern SEQUENCE_MASK_AUDIT = Pattern.compile(
            "\"opName\":\"sequence_mask\",\"wasCompiled\":(true|false)(?:[^}]*?\"reason\":\"([^\"]*)\")?");

    private boolean previousDsp;

    private static boolean isNativeBackend() {
        String name = Nd4j.getBackend().getClass().getName().toLowerCase();
        return name.contains("native") || name.contains("cpu");
    }

    @BeforeEach
    void setUp() {
        assumeTrue(isNativeBackend(), "OpenVINO tests require the CPU/native backend");
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
    }

    @AfterEach
    void tearDown() {
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
    }

    static Stream<DataType> lengthsDtypes() {
        return Stream.of(DataType.INT32, DataType.INT64, DataType.UINT64);
    }

    @ParameterizedTest(name = "sequenceMaskRuntimeLengths_{0}")
    @MethodSource("lengthsDtypes")
    void sequenceMaskRuntimeLengths(DataType lengthsDtype) {
        boolean wide = lengthsDtype != DataType.INT32;
        long[] values = !wide
                ? new long[] {3, -1, 4, 0, 7}
                : lengthsDtype == DataType.INT64
                        ? new long[] {3, -1, 4, 0, 5_000_000_000L}
                        : new long[] {3, 1, 4, 0, 5_000_000_000L};
        String context = "sequence_mask lengths=" + lengthsDtype;
        try (INDArray lengths = fromLongs(lengthsDtype, values)) {
            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("lengths", lengths);

            INDArray expected = reference(lengthsDtype, lengths.shape(), placeholders);
            LaneUnderTest.LanePin pin = null;
            try (SameDiff sd = SameDiff.create()) {
                build(sd, lengthsDtype, lengths.shape());
                InferenceSession.setDynamicShapePlanEnabled(true);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
                // Pinned before the first, compiling call: EXCLUSIVE for INT32 lengths, which the lane admits;
                // PREFERRED (OpenVINO, then native) for wide lengths, whose census cell declines them.
                pin = wide ? LaneUnderTest.OPENVINO.preferBeforeFirstCompile(sd, "sequence_mask", lengthsDtype, context)
                        : LaneUnderTest.OPENVINO.pinBeforeFirstCompile(sd, context);
                try {
                    sd.output(placeholders, "out");
                } catch (RuntimeException failure) {
                    throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey("sequence_mask"), context);
                }

                DspHandle handle = sd.dsp();
                assertTrue(handle.numSegments() > 0, context + ": no DSP segment was compiled");
                assertTrue(handle.availableBackends().contains(OPENVINO),
                        context + ": OpenVINO lane unavailable: " + handle.availableBackends());
                // The lane's own refusal of every slot range it does not admit; such a segment runs native (its
                // PREFERRED pin's second choice).
                List<String> declines = LaneUnderTest.OPENVINO.selectForPlan(handle, context);
                INDArray actual = null;
                for (int i = 0; i < RUNS; i++) {
                    actual = sd.output(placeholders, "out").get("out");
                    assertBitExact(expected, actual, context + " run " + i);
                }

                if (wide) {
                    assertFalse(declines.isEmpty(), context + ": OpenVINO pinned a runtime wide lengths comparison, "
                            + "which the CPU plugin cannot execute exactly in 64 bits");
                    for (String decline : declines) assertTrue(decline.contains(PIN_REFUSAL), decline);
                    assertTrue(declines.stream().anyMatch(decline -> decline.contains(NO_EXACT_OP)),
                            context + ": no refusal states that the plugin has no exact op at 64 bits: " + declines);
                    assertSequenceMaskIsNotInTheLane(handle, context);
                } else {
                    assertTrue(declines.isEmpty(), context + ": OpenVINO declined a segment of INT32 lengths: "
                            + declines);
                    Matcher audit = findSequenceMaskAudit(handle, context);
                    boolean compiled = Boolean.parseBoolean(audit.group(1));
                    String reason = audit.group(2) == null ? "" : audit.group(2);
                    assertTrue(compiled, context + ": INT32 lengths must compile into OpenVINO, reason=" + reason);
                }
            } finally {
                if (pin != null) pin.close();
                expected.close();
            }
        }
    }

    private static void build(SameDiff sd, DataType lengthsDtype, long[] shape) {
        SDVariable l = sd.placeHolder("lengths", lengthsDtype, shape);
        SDVariable mask = sd.sequenceMask("mask", l, MAX_LEN, DataType.FLOAT);
        mask.add("out", 1.0);
        sd.setOutputs("out");
    }

    private static INDArray reference(DataType lengthsDtype, long[] shape, Map<String, INDArray> placeholders) {
        Environment env = Nd4j.getEnvironment();
        boolean helpersWereAllowed = env.helpersAllowed();
        boolean dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        env.allowHelpers(false);
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            build(reference, lengthsDtype, shape);
            return reference.output(placeholders, "out").get("out").dup();
        } finally {
            env.allowHelpers(helpersWereAllowed);
            InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
        }
    }

    private static Matcher findSequenceMaskAudit(DspHandle handle, String context) {
        StringBuilder audits = new StringBuilder();
        for (int i = 0; i < handle.numSegments(); i++) {
            String audit = handle.segmentCompilationAudit(i);
            if (audit == null) continue;
            audits.append(audit).append('\n');
            Matcher matcher = SEQUENCE_MASK_AUDIT.matcher(audit);
            if (matcher.find()) {
                assertTrue(handle.segmentCompiledBackend(i).contains(OPENVINO),
                        context + ": segment " + i + " holding sequence_mask is owned by "
                                + handle.segmentCompiledBackend(i) + ", not OpenVINO");
                return matcher;
            }
        }
        throw new AssertionError(context + ": no sequence_mask audit entry. Audits: " + audits);
    }

    /**
     * The declined {@code sequence_mask} was neither compiled by the lane nor held inside its island: no segment
     * OpenVINO owns audits it. (A delegation lane runs no native region, so it is never "native inside the island".)
     */
    private static void assertSequenceMaskIsNotInTheLane(DspHandle handle, String context) {
        for (int i = 0; i < handle.numSegments(); i++) {
            String backend = handle.segmentCompiledBackend(i);
            if (backend == null || !backend.contains(OPENVINO)) continue;
            String audit = handle.segmentCompilationAudit(i);
            assertTrue(audit == null || !SEQUENCE_MASK_AUDIT.matcher(audit).find(),
                    context + ": segment " + i + " is owned by " + backend + " yet audits the sequence_mask the "
                            + "lane declined: " + audit);
        }
    }

    private static INDArray fromLongs(DataType dt, long[] values) {
        try (INDArray flat = Nd4j.createFromArray(values.clone())) {
            return dt == DataType.LONG ? flat.dup() : flat.castTo(dt);
        }
    }

    private static void assertBitExact(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        for (long i = 0; i < expected.length(); i++) {
            int e = Float.floatToRawIntBits(expected.getFloat(i));
            int a = Float.floatToRawIntBits(actual.getFloat(i));
            assertEquals(e, a, context + ": bits mismatch at flat index " + i + " expected="
                    + expected.getFloat(i) + " actual=" + actual.getFloat(i));
        }
    }
}
