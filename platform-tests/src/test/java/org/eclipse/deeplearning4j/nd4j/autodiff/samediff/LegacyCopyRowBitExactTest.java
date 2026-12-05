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

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.api.ops.impl.transforms.same.NativeTransformSameOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * The legacy TRANSFORM_SAME copies, Identity (15, {@code simdOps::Identity}: {@code return d1}) and Copy (21,
 * {@code DECLARE_UNARY_IDENTITY_OP}), over HALF and BFLOAT16 on every lane: every stored word comes back unchanged.
 *
 * <p>A copy is BITWISE_EXACT. ADR-0154's Rule 1 lets VALUE_COMPUTE answer any NaN for a NaN; it does not reach a copy,
 * which moves the operand's word: a signalling NaN stays signalling, a payload and a sign stay as stored, a subnormal
 * and a signed zero stay exact. The rows are IDENTITY rows (KernelSpecOpTable.cpp's legacyCopyRow), so a call is the
 * forwarded-input copy (RowDispatchSelect's describeCast), never the FLOAT32 value walk of a UNARY row.
 *
 * <p>Each case feeds raw 16-bit words through the BitCast op, never a float conversion. The native eager run (DSP off,
 * helpers off) must return every input word; the lane-pinned plan must return native's words exactly. The op's
 * placement is held to the lane's live COVERAGE verdict for {@code transform_same/Identity} or
 * {@code transform_same/Copy}: a lane that declines the cell runs native, and its decline must name its cause.
 *
 * <p>Run on nd4j-native: {@code -Dbackend.artifactId=nd4j-native -Dtest=LegacyCopyRowBitExactTest#legacyCopyMovesEveryWordOnEveryLane*}
 * (the trailing wildcard makes Surefire match a parameterized method). {@code -Dtest.cases.match='^TRITON/'} narrows
 * it to one lane.
 */
class LegacyCopyRowBitExactTest {

    private static final int ITERATIONS = 3;
    private static final int ROWS = 4;
    private static final int COLS = 48;
    /** Native TRANSFORM_SAME_OPS numbers (loops/legacy_ops.h). */
    private static final int IDENTITY = 15;
    private static final int COPY = 21;

    private static final int[] HALF_WORDS = {
            0x0000, 0x8000,  // +-0
            0x7c00, 0xfc00,  // +-inf
            0x7e00, 0xfe00,  // quiet NaN, both signs
            0x7fff, 0xffff,  // the canonical NaN (ADR-0154) and its negative
            0x7c01, 0xfc01,  // signalling NaN, both signs
            0x7d55, 0xfd55,  // a signalling payload
            0x7eaa, 0xfeaa,  // a quiet payload
            0x0001, 0x8001,  // smallest subnormal
            0x03ff, 0x83ff,  // largest subnormal
            0x0400, 0x8400,  // smallest normal
            0x7bff, 0xfbff,  // largest finite
            0x3c00, 0xbc00,  // 1
            0x3555, 0xb555,  // a finite fraction
    };

    private static final int[] BFLOAT16_WORDS = {
            0x0000, 0x8000,  // +-0
            0x7f80, 0xff80,  // +-inf
            0x7fc0, 0xffc0,  // the canonical NaN (ADR-0154) and its negative
            0x7fff, 0xffff,  // all payload bits set
            0x7f81, 0xff81,  // signalling NaN, both signs
            0x7fa5, 0xffa5,  // a signalling payload
            0x7fd3, 0xffd3,  // a quiet payload
            0x0001, 0x8001,  // smallest subnormal
            0x007f, 0x807f,  // largest subnormal
            0x0080, 0x8080,  // smallest normal
            0x7f7f, 0xff7f,  // largest finite
            0x3f80, 0xbf80,  // 1
            0x3eaa, 0xbeaa,  // a finite fraction
    };

    static Stream<Object[]> copyCases() {
        List<Object[]> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (int opNum : new int[] {IDENTITY, COPY})
                for (DataType dtype : Arrays.asList(DataType.HALF, DataType.BFLOAT16))
                    cases.add(new Object[] {lane.name() + "/" + rowOf(opNum) + "/" + dtype + "/words", lane, opNum,
                            dtype});
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("copyCases")
    void legacyCopyMovesEveryWordOnEveryLane(String label, LaneUnderTest lane, int opNum, DataType dtype) {
        lane.requireRunnable();
        final String row = rowOf(opNum);
        int[] catalog = dtype == DataType.HALF ? HALF_WORDS : BFLOAT16_WORDS;
        List<int[]> words = new ArrayList<>();
        List<Map<String, INDArray>> feeds = new ArrayList<>();
        for (int it = 0; it < ITERATIONS; it++) {
            int[] input = cycle(catalog, it);
            words.add(input);
            feeds.add(Collections.singletonMap("x", fromWords(dtype, input)));
        }

        // A row the census does not resolve reads as DECLINE, so the cell this case is held to must exist first.
        assertTrue(lane.hasCoverageCell(row, dtype), label + ": the coverage census has no " + row + " cell at " + dtype);
        String verdict = lane.coverageVerdict(row, dtype);
        if ("DECLINE".equals(verdict)) {
            String cause = lane.coverageCause(row, dtype);
            assertTrue(cause != null && !cause.isEmpty(), label + ": a DECLINE must name its cause");
            assertFalse(cause.contains("CENTRAL_COMPUTE_TYPE"),
                    label + ": a copy computes nothing, so its decline must be the lane's own: " + cause);
        }

        // Native eager copy: every word as stored.
        List<int[]> expected = new ArrayList<>();
        String outName;
        String resolvedOpName;
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        final boolean previousDspRef = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            Nd4j.getEnvironment().allowHelpers(false);
            outName = build(reference, opNum, dtype);
            resolvedOpName = reference.getVariableOutputOp(outName).opName();
            for (int it = 0; it < feeds.size(); it++) {
                int[] got = toWords(reference.output(feeds.get(it), outName).get(outName));
                assertWordsIdentical(label + " native oracle iteration " + it, words.get(it), words.get(it), got);
                expected.add(got);
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDspRef);
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        LaneUnderTest.LanePin pin = null;
        Runnable restoreLaneEnvironment = null;
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            restoreLaneEnvironment = lane.applyEnvironment();
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(
                    DspDiagnostics.COMPILE | DspDiagnostics.FUSION | DspDiagnostics.JIT | DspDiagnostics.FALLBACK);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            final String laneOut = build(sd, opNum, dtype);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            // Pinned before the first, compiling call: EXCLUSIVE for an admitted cell, PREFERRED (the lane, then
            // native) for a declined one, which the lane is offered and must decline.
            pin = "DECLINE".equals(verdict) ? lane.preferBeforeFirstCompile(sd, row, dtype, label)
                    : lane.pinBeforeFirstCompile(sd, label);

            List<String> declines = new ArrayList<>();
            for (int it = 0; it < feeds.size(); it++) {
                INDArray actual;
                try {
                    actual = sd.output(feeds.get(it), laneOut).get(laneOut);
                } catch (RuntimeException failure) {
                    throw pin.attributed(failure, null, label + " iteration " + it);
                }
                assertEquals(dtype, actual.dataType(), label + " iteration " + it + ": output dtype");
                assertWordsIdentical(label + " lane iteration " + it, words.get(it), expected.get(it), toWords(actual));
                if (it == 0 && !"DECLINE".equals(verdict)) {
                    declines = lane.selectForPlan(sd.dsp(), label);
                    // selectForPlan invalidates the segment cache, so the next call only warms up and compiles the
                    // pinned lane: absorb it here so iteration 1 is a real post-override execution.
                    DspPlanCompilation.executeUntilLaneExecuted(sd.dsp(),
                            () -> sd.output(feeds.get(0), laneOut).get(laneOut), label + " settle after lane pin");
                }
            }
            String diagnostics = DspDiagnostics.getJsonReport();
            lane.assertCoverageVerdict(sd.dsp(), resolvedOpName, verdict, null, declines, diagnostics,
                    lane.coverageContext(label + " op " + resolvedOpName, row, dtype, verdict));
        } finally {
            if (pin != null) pin.close();
            if (restoreLaneEnvironment != null) restoreLaneEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @Test
    void openVinoHalfProducerAndConsumerOfLegacyCopy() {
        LaneUnderTest lane = LaneUnderTest.OPENVINO;
        lane.requireRunnable();
        String context = "OpenVINO HALF producer -> legacy Copy -> HALF consumer";
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean helpers = Nd4j.getEnvironment().helpersAllowed();
        Runnable restoreLane = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create(); INDArray a = fromWords(DataType.HALF, repeatedWord(0x3c00));
             INDArray b = fromWords(DataType.HALF, repeatedWord(0x4000));
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(DspDiagnostics.COMPILE | DspDiagnostics.FUSION)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getEnvironment().allowHelpers(false);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            SDVariable x = sd.placeHolder("x", DataType.HALF, ROWS, COLS);
            SDVariable y = sd.placeHolder("y", DataType.HALF, ROWS, COLS);
            SDVariable produced = x.add(y);
            SDVariable copied = new NativeTransformSameOp(sd, produced, null, COPY).outputVariable();
            SDVariable consumed = copied.add(y);
            String[] names = {produced.name(), copied.name(), consumed.name()};
            sd.setOutputs(names);
            Map<String, INDArray> result = lane.executeInLane(sd, () -> sd.output(Map.of("x", a, "y", b), names), context);
            assertEquals(1, sd.dsp().numSegments(), context + ": exercise both storage-view edges in one segment");
            int[] three = repeatedWord(0x4200);
            int[] five = repeatedWord(0x4500);
            assertWordsIdentical(context + " producer", three, three, toWords(result.get(names[0])));
            assertWordsIdentical(context + " copy", three, three, toWords(result.get(names[1])));
            assertWordsIdentical(context + " consumer", five, five, toWords(result.get(names[2])));
            lane.assertEmittedInLane(sd.dsp(), sd.getVariableOutputOp(copied.name()).opName(),
                    DspDiagnostics.getJsonReport(), context);
        } finally {
            restoreLane.run();
            Nd4j.getEnvironment().allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    private static int[] repeatedWord(int word) {
        int[] words = new int[ROWS * COLS];
        Arrays.fill(words, word);
        return words;
    }

    /** The KernelSpec row (and census label) of native TRANSFORM_SAME {@code opNum}. */
    private static String rowOf(int opNum) {
        return opNum == IDENTITY ? "transform_same/Identity" : "transform_same/Copy";
    }

    /** x -> native TRANSFORM_SAME {@code opNum} (no extraParams); returns the output's name. */
    private static String build(SameDiff sd, int opNum, DataType dtype) {
        SDVariable x = sd.placeHolder("x", dtype, ROWS, COLS);
        SDVariable out = new NativeTransformSameOp(sd, x, null, opNum).outputVariable();
        sd.setOutputs(out.name());
        return out.name();
    }

    // ── Raw words ──────────────────────────────────────────────────────────────────────

    /** Every catalog word at every position, shifted per iteration so each element sees several words. */
    private static int[] cycle(int[] catalog, int iteration) {
        int[] out = new int[ROWS * COLS];
        for (int i = 0; i < out.length; i++) out[i] = catalog[(i + iteration * 7) % catalog.length];
        return out;
    }

    /** A {@code dtype} array whose elements are exactly {@code words}: the BitCast op moves the bits, no conversion. */
    private static INDArray fromWords(DataType dtype, int[] words) {
        short[] raw = new short[words.length];
        for (int i = 0; i < words.length; i++) raw[i] = (short) words[i];
        INDArray out = Nd4j.create(dtype, ROWS, COLS);
        Nd4j.exec(new BitCast(Nd4j.createFromArray(raw).reshape(ROWS, COLS), dtype, out));
        return out;
    }

    /** The stored 16-bit words of a HALF / BFLOAT16 array, read through the BitCast op. */
    private static int[] toWords(INDArray value) {
        INDArray raw = Nd4j.create(DataType.SHORT, value.shape());
        Nd4j.exec(new BitCast(value.dup(), DataType.SHORT, raw));
        int[] words = raw.castTo(DataType.INT).dup().data().asInt();
        for (int i = 0; i < words.length; i++) words[i] &= 0xffff;
        return words;
    }

    /** {@code actual} is {@code expected} word for word: a copy is BITWISE_EXACT, NaN words included. */
    private static void assertWordsIdentical(String context, int[] input, int[] expected, int[] actual) {
        assertEquals(expected.length, actual.length, context + ": element count");
        StringBuilder mismatches = new StringBuilder();
        int count = 0;
        for (int i = 0; i < expected.length; i++) {
            if (expected[i] == actual[i]) continue;
            if (count++ < 12)
                mismatches.append(String.format("%n  [%d] input=0x%04x expected=0x%04x actual=0x%04x", i, input[i],
                        expected[i], actual[i]));
        }
        if (count > 0) fail(context + ": " + count + " of " + expected.length + " words differ" + mismatches);
    }
}
