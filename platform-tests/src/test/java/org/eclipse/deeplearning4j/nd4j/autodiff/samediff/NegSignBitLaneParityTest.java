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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Stream;

import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison.storageWordsAgree;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * NEG over HALF and BFLOAT16 on every lane, held to native's words wherever ADR-0154 pins them (2026-11-28, Rule 1).
 *
 * <p>Native's float16 / bfloat16 {@code operator-} is {@code data ^ 0x8000}. A lane widens to FLOAT32, negates and
 * narrows, as for every VALUE_COMPUTE op. On every element that is not a NaN the two answers are the same sign-bit
 * flip: ±0, ±inf, subnormals, normals and finite values keep native's exact word, so a lost or doubled sign fails. On
 * a NaN neither payload nor sign is part of the contract. The parity oracle
 * ({@link KernelCatalogComparison#specialValueParity}) requires a NaN, any NaN, and never a value.
 *
 * <p>Each case feeds raw 16-bit words: ±0, ±inf, NaN of both signs (quiet, signalling, the canonical NaN and other
 * payloads), ± the smallest and largest subnormal, ± the smallest and largest normal and finite values. Inputs and
 * outputs cross through the BitCast op, never a float conversion, so the words compared are the stored ones. The native
 * eager run (DSP off, helpers off) is held to {@code input ^ 0x8000} under that rule, and the lane-pinned plan to
 * native's words under it. The op's placement is held to the lane's live COVERAGE verdict: a lane that declines the
 * cell runs native, and its decline must be its own, never the narrow-compute defect {@code CENTRAL_COMPUTE_TYPE}.
 *
 * <p>Select it with {@code -Dtest=NegSignBitLaneParityTest#negFlipsOnlyTheSignBitOnEveryLane*}; the trailing wildcard
 * is what makes Surefire match a parameterized method. {@code -Dtest.cases.match='^TRITON/'} narrows it to one lane.
 */
class NegSignBitLaneParityTest {

    private static final int ITERATIONS = 3;
    private static final int ROWS = 4;
    private static final int COLS = 48;
    /** The DSP audit's op name and the KernelSpec row's alias ({@code transform_same/Neg}). */
    private static final String OP = "neg";
    private static final int SIGN_BIT = 0x8000;
    /**
     * The lanes whose k13g coverage census (nd4j-native, before the storage-view rewrite) admitted {@code neg} at HALF
     * and BFLOAT16 as CENTRAL_TYPED_ADMISSION. None of them may lose the cell.
     */
    private static final Set<String> ADMITTED_BEFORE_THE_VIEW =
            Set.of("cpu_mlir", "mlx", "onednn_graph", "openvino", "triton", "hexagon");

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

    static Stream<Object[]> negCases() {
        List<Object[]> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType dtype : Arrays.asList(DataType.HALF, DataType.BFLOAT16))
                cases.add(new Object[] {lane.name() + "/neg/" + dtype + "/sign-bit", lane, dtype});
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("negCases")
    void negFlipsOnlyTheSignBitOnEveryLane(String label, LaneUnderTest lane, DataType dtype) {
        lane.requireRunnable();
        int[] catalog = dtype == DataType.HALF ? HALF_WORDS : BFLOAT16_WORDS;
        List<int[]> words = new ArrayList<>();
        List<Map<String, INDArray>> feeds = new ArrayList<>();
        for (int it = 0; it < ITERATIONS; it++) {
            int[] input = cycle(catalog, it);
            words.add(input);
            feeds.add(Collections.singletonMap("x", fromWords(dtype, input)));
        }

        // A row the census does not resolve reads as DECLINE, so the cell this case is held to must exist first.
        assertTrue(lane.hasCoverageCell(OP, dtype), label + ": the coverage census has no " + OP + " cell at " + dtype);
        String verdict = lane.coverageVerdict(OP, dtype);
        if (ADMITTED_BEFORE_THE_VIEW.contains(lane.coverageEngineName)) {
            assertEquals("CENTRAL_TYPED_ADMISSION", verdict, label + ": the census admitted " + OP + " at " + dtype
                    + " on this lane before the storage-view rewrite, and the rewrite must not lose the cell: "
                    + lane.coverageCause(OP, dtype));
        } else if ("DECLINE".equals(verdict)) {
            String cause = lane.coverageCause(OP, dtype);
            assertTrue(cause != null && !cause.isEmpty(), label + ": a DECLINE must name its cause");
            assertFalse(cause.contains("CENTRAL_COMPUTE_TYPE"),
                    label + ": NEG computes in FLOAT32 (VALUE_COMPUTE), never in a narrow float, so its decline "
                            + "must be the lane's own: " + cause);
        }

        // Native eager neg: the sign-bit flip on every word that is not a NaN, and a NaN for every NaN word.
        List<int[]> expected = new ArrayList<>();
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        final boolean previousDspRef = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            Nd4j.getEnvironment().allowHelpers(false);
            build(reference, dtype);
            for (int it = 0; it < feeds.size(); it++) {
                int[] got = toWords(reference.output(feeds.get(it), "out").get("out"));
                int[] flipped = new int[got.length];
                for (int i = 0; i < flipped.length; i++) flipped[i] = words.get(it)[i] ^ SIGN_BIT;
                assertWordsEqual(label + " native oracle iteration " + it, dtype, words.get(it), flipped, got);
                expected.add(got);
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDspRef);
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        LaneUnderTest.LanePin pin = null;
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(
                    DspDiagnostics.COMPILE | DspDiagnostics.FUSION | DspDiagnostics.JIT | DspDiagnostics.FALLBACK);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            build(sd, dtype);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            // Pinned before the first, compiling call: EXCLUSIVE for an admitted cell, PREFERRED (the lane, then
            // native) for a declined one, which the lane is offered and must decline.
            pin = "DECLINE".equals(verdict) ? lane.preferBeforeFirstCompile(sd, OP, dtype, label)
                    : lane.pinBeforeFirstCompile(sd, label);

            List<String> declines = new ArrayList<>();
            for (int it = 0; it < feeds.size(); it++) {
                INDArray actual;
                try {
                    actual = sd.output(feeds.get(it), "out").get("out");
                } catch (RuntimeException failure) {
                    throw pin.attributed(failure, null, label + " iteration " + it);
                }
                assertEquals(dtype, actual.dataType(), label + " iteration " + it + ": output dtype");
                assertWordsEqual(label + " lane iteration " + it, dtype, words.get(it), expected.get(it),
                        toWords(actual));
                if (it == 0 && !"DECLINE".equals(verdict)) {
                    declines = lane.selectForPlan(sd.dsp(), label);
                    // selectForPlan invalidates the segment cache, so the next call only warms up and compiles the
                    // pinned lane: absorb it here so iteration 1 is a real post-override execution.
                    DspPlanCompilation.executeUntilLaneExecuted(sd.dsp(),
                            () -> sd.output(feeds.get(0), "out").get("out"), label + " settle after lane pin");
                }
            }
            String diagnostics = DspDiagnostics.getJsonReport();
            lane.assertCoverageVerdict(sd.dsp(), OP, verdict, null, declines, diagnostics,
                    lane.coverageContext(label + " op " + OP, OP, dtype, verdict));
            if (!"DECLINE".equals(verdict)) {
                assertTrue(ranNeg(lane, dtype), label + ": " + lane.coverageEngineName + " ran " + OP
                        + " but recorded no execution of Neg's program in its " + dtype + " cell");
            }
        } finally {
            if (pin != null) pin.close();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * Whether {@code lane} ran {@code neg} at {@code dtype}: a COVERAGE_OBSERVED line of its engine
     * (KernelLaneCoverage.cpp's coverageObservedLine: engine, identity, cell, program, generated, compiled, executed,
     * cached, ...) whose cell is this case's own dtype and whose program is Neg's, with its EXECUTED field set. Since
     * ADR-0154's 2026-11-28 Rule 1 a HALF / BFLOAT16 neg is VALUE_COMPUTE (widened to FLOAT32, negated, narrowed), so
     * the program is Neg's own, never a storage-view restatement. The line must be EXECUTED on every lane: every graph
     * backend publishes its artifact's execution (recordCentralLaneEvidence), MLX, Hexagon and Triton on a CPU backend
     * included.
     */
    private static boolean ranNeg(LaneUnderTest lane, DataType dtype) {
        String cell = LaneUnderTest.coverageDtypeCode(dtype);
        for (String line : Nd4j.getNativeOps().kernelSpecObservedCoverageReport().split("\n")) {
            String[] fields = line.trim().split("\\s+");
            if (fields.length <= 8 || !"COVERAGE_OBSERVED".equals(fields[0])
                    || !lane.coverageEngineName.equals(fields[1]) || !cell.equals(fields[3])
                    || !fields[4].contains("Neg")) {
                continue;
            }
            if ("1".equals(fields[7])) return true;
        }
        return false;
    }

    private static void build(SameDiff sd, DataType dtype) {
        SDVariable x = sd.placeHolder("x", dtype, ROWS, COLS);
        sd.math().neg("out", x);
        sd.setOutputs("out");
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

    /**
     * {@code actual} is {@code expected} under ADR-0154's Rule 1. A NaN word agrees with any NaN word and with nothing
     * else ({@link KernelCatalogComparison#storageWordsAgree}). Every other word, ±0 and ±inf included, must be the
     * expected word itself.
     */
    private static void assertWordsEqual(String context, DataType dtype, int[] input, int[] expected, int[] actual) {
        assertEquals(expected.length, actual.length, context + ": element count");
        StringBuilder mismatches = new StringBuilder();
        int count = 0;
        for (int i = 0; i < expected.length; i++) {
            if (storageWordsAgree(dtype, expected[i], actual[i])) continue;
            if (count++ < 12)
                mismatches.append(String.format("%n  [%d] input=0x%04x expected=0x%04x actual=0x%04x", i, input[i],
                        expected[i], actual[i]));
        }
        if (count > 0) fail(context + ": " + count + " of " + expected.length + " words differ" + mismatches);
    }
}
