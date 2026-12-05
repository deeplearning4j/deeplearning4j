/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.shape.ApplyGradientDescent;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * FLOAT32 &lt;-&gt; BFLOAT16 / HALF conversion on the oneDNN Graph lane, bit for bit against the native cast
 * (bfloat16.h / float16.h through the DSP-off slot path): the lane's exact conversion forms
 * (OneDnnGraphKernelExprLane's oneDnnExactWiden / oneDnnExactNarrow) keep the TypeCast for the classes the
 * once-per-process facts measured exact and patch the rest from the value's bytes.
 * <p>
 * The widen rows feed raw storage words, never produced through a conversion: both signed zeros, the smallest and
 * largest negative denormals, -Inf, NaN with its sign set and NaNs with payloads, the smallest normal negated, and
 * ordinary values. The narrow rows feed f32 words: both signed zeros, results below the smallest normal (exact,
 * round-half-even ties, a value rounding up to the smallest normal, an f32 subnormal), overflow to Inf, -Inf, NaNs
 * with payloads and signs, and round-half-even ties among normals.
 * <p>
 * A float-to-float conversion is VALUE_COMPUTE (ADR-0154 Rule 1 and the 2026-11-28 cast ruling): a NaN must convert
 * to a NaN, but its payload and sign are free, so the words native stores for a NaN (a widened BFLOAT16 payload, HALF's
 * 0x7fffffff, the canonical narrowed NaN) are not asserted ({@link KernelCatalogComparison#storageWordsAgree}). Every
 * other word must be native's exactly.
 * <p>
 * Each case is either listed by the lane (pinning is admitted, the segment is owned by oneDNN Graph, and every
 * output word equals native) or declined with the library limit oneDnnExactConvertLimit names (pinning is refused,
 * and AUTO runs the graph elsewhere with every output word equal to native). A listed case also proves the replay
 * contract: the SAME compiled plan executes again with new data, then with the first data, each call re-executing
 * the lane's segment and matching native.
 */
@Tag("dsp")
class OneDnnGraphExactConvertParityTest {

    private static final String TARGET = "OneDNN Graph";
    /** Calls an AUTO plan is given to compile, replay and reach its steady state. */
    private static final int CALLS = DspPlanCompilation.DEFAULT_MAX_LANE_SETTLE_CALLS;
    /** The wording of the lane's library limit for a build with no exact form (oneDnnConvertPlan). */
    private static final String EXACT_CONVERT_LIMIT = "has no exact FLOAT32<->";

    static Stream<Arguments> cases() {
        List<Arguments> cases = new ArrayList<>();
        for (DataType narrow : Arrays.asList(DataType.BFLOAT16, DataType.HALF)) {
            cases.add(Arguments.of(narrow, DataType.FLOAT));
            cases.add(Arguments.of(DataType.FLOAT, narrow));
        }
        return cases.stream();
    }

    /** Raw BFLOAT16 / HALF storage words for the widen rows. */
    private static int[] widenWords(DataType type) {
        if (type == DataType.BFLOAT16)
            return new int[]{0x0000, 0x8000, 0x8001, 0x807F, 0xFF80, 0x7F80, 0xFFC0, 0x7FC0, 0x7F81, 0xFFA5,
                    0x8080, 0x0080, 0x3F80, 0xC0A0, 0x0001, 0x7F7F};
        return new int[]{0x0000, 0x8000, 0x8001, 0x83FF, 0xFC00, 0x7C00, 0xFE00, 0x7E00, 0x7C01, 0xFD55,
                0x8400, 0x0400, 0x3C00, 0xC500, 0x0001, 0x7BFF};
    }

    /** Raw f32 words for the narrow rows toward {@code type}. */
    private static int[] narrowWords(DataType type) {
        if (type == DataType.BFLOAT16)
            return new int[]{
                    0x00000000, 0x80000000,      // +0, -0
                    0x80010000, 0x00008000,      // -(bf16 denormal 0x0001) exactly; a tie halfway to it (-> 0x0000)
                    0x00018000, 0x807F8000,      // a tie rounding to the even denormal 0x0002; -tie rounding up to the smallest normal
                    0x80000001,                  // the negative smallest f32 subnormal (-> 0x8000)
                    0x7F7FFFFF, 0xFF800000,      // rounds to +Inf; -Inf
                    0xFFC00001, 0x7F800001,      // NaNs with sign and payload (-> 0x7FC0)
                    0x3F808000, 0x3F818000,      // ties among normals: to even 0x3F80, to even 0x3F82
                    0x3F800001, 0xC0490FDB,      // just above 1 (-> 0x3F80); -pi
                    0x00800000};                 // the smallest normal
        return new int[]{
                0x00000000, 0x80000000,          // +0, -0
                0x33000000, 0xB3400000,          // 2^-25, a tie to even 0 (-> 0x0000); -1.5 * 2^-25 (-> 0x8001)
                0x33C00000, 0xB87FC000,          // 1.5 * 2^-24, a tie to even 0x0002; -(just below 2^-14) rounding to -2^-14
                0x80000001,                      // the negative smallest f32 subnormal (-> 0x8000)
                0x477FF000, 0xFF800000,          // 65520, rounds to +Inf; -Inf
                0xFFC00001, 0x7F800001,          // NaNs with sign and payload (-> 0x7FFF)
                0x3F801000, 0x3F803000,          // ties among normals: to even 0x3C00, to even 0x3C02
                0x477FE000, 0xC0490FDB,          // 65504, the largest finite half; -pi
                0x38800000};                     // the smallest normal
    }

    private static int[] rotated(int[] words, int by) {
        int[] out = new int[words.length];
        for (int i = 0; i < words.length; ++i) out[i] = words[(i + by) % words.length];
        return out;
    }

    /** An array of {@code type} holding exactly the raw storage words named, never produced through a conversion. */
    private static INDArray fromBits(int[] words, DataType type) {
        DataType carrier = type == DataType.FLOAT ? DataType.INT32 : DataType.UINT16;
        try (INDArray integers = Nd4j.createFromArray(words); INDArray asCarrier = integers.castTo(carrier)) {
            INDArray out = Nd4j.create(type, words.length);
            Nd4j.exec(new BitCast(asCarrier, type, out));
            return out;
        }
    }

    private static int[] words(INDArray array) {
        try (INDArray dense = array.dup('c')) {
            ByteBuffer buffer = dense.data().asNio();
            int width = dense.dataType().width();
            int[] out = new int[Math.toIntExact(dense.length())];
            for (int e = 0; e < out.length; ++e) {
                int word = 0;
                for (int b = width - 1; b >= 0; --b) word = word << 8 | (buffer.get(e * width + b) & 0xff);
                out[e] = word;
            }
            return out;
        }
    }

    private static SameDiff castGraph(DataType from, DataType to, long length) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", from, length);
        x.castTo("out", to);
        sd.setOutputs("out");
        return sd;
    }

    /** The native cast of {@code input}: the same graph run slot by slot with DSP off. */
    private static INDArray nativeCast(DataType from, DataType to, INDArray input) {
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = castGraph(from, to, input.length())) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            return sd.output(Collections.singletonMap("x", input), "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    private static void assertSameWords(String context, INDArray expected, INDArray actual, List<String> audits) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": output dtype");
        int[] want = words(expected);
        int[] have = words(actual);
        assertEquals(want.length, have.length, context + ": output length");
        String format = expected.dataType().width() == 4 ? " [%d] native=0x%08x lane=0x%08x" : " [%d] native=0x%04x lane=0x%04x";
        StringBuilder diff = new StringBuilder();
        int mismatches = 0;
        final DataType type = expected.dataType();
        for (int e = 0; e < want.length; ++e) {
            if (KernelCatalogComparison.storageWordsAgree(type, want[e], have[e])) continue;
            if (++mismatches <= 64) diff.append(String.format(format, e, want[e], have[e]));
        }
        assertTrue(mismatches == 0, context + ": the conversion is not native's, bit for bit with any NaN matching "
                + "any NaN (" + mismatches + " words differ, the first 64 shown):" + diff + "; audits=" + audits);
    }

    @ParameterizedTest(name = "{0}->{1}")
    @MethodSource("cases")
    void conversionKeepsEveryNativeBitAcrossReplay(DataType from, DataType to) {
        LaneUnderTest lane = LaneUnderTest.ONEDNN_GRAPH;
        lane.requireRunnable();
        String context = from + "->" + to;
        DataType narrow = from == DataType.FLOAT ? to : from;
        int[] base = from == DataType.FLOAT ? narrowWords(narrow) : widenWords(narrow);
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean helpers = Nd4j.getEnvironment().helpersAllowed();
        Runnable restoreLane = lane.applyEnvironment();
        List<INDArray> owned = new ArrayList<>();
        List<String> audits = new ArrayList<>();
        List<String> refusals = new ArrayList<>();
        String outcome = "not reached";
        try {
            Nd4j.getEnvironment().allowHelpers(false);
            INDArray first = fromBits(base, from);
            INDArray second = fromBits(rotated(base, 5), from);
            owned.add(first);
            owned.add(second);
            INDArray firstNative = nativeCast(from, to, first);
            INDArray secondNative = nativeCast(from, to, second);
            owned.add(firstNative);
            owned.add(secondNative);
            InferenceSession.setDynamicShapePlanEnabled(true);
            try (SameDiff sd = castGraph(from, to, base.length)) {
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                Map<String, INDArray> firstFeed = Collections.singletonMap("x", first);
                Map<String, INDArray> secondFeed = Collections.singletonMap("x", second);
                sd.output(firstFeed, "out");
                DspHandle handle = sd.dsp();
                assumeTrue(handle.availableBackends().contains(TARGET), "no " + TARGET + " runtime in this artifact");
                handle.setBackendPriority(TARGET);
                assertTrue(handle.numSegments() > 0, context + ": a segment is required");
                for (int segment = 0; segment < handle.numSegments(); ++segment) {
                    try {
                        BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), segment, TARGET);
                        handle.invalidateSegmentCache(segment);
                    } catch (IllegalStateException declined) {
                        refusals.add(declined.getMessage());
                    }
                }
                if (refusals.isEmpty()) {
                    outcome = "listed";
                    INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                            () -> sd.output(firstFeed, "out").get("out").dup(), context);
                    owned.add(actual);
                    for (int segment = 0; segment < handle.numSegments(); ++segment) {
                        audits.add(handle.segmentCompilationAudit(segment));
                        String backend = handle.segmentCompiledBackend(segment);
                        assertTrue(lane.ownsCompiledSegment(backend), context + ": segment " + segment
                                + " was admitted to the lane but not owned by OneDNN: " + backend + "; audits="
                                + audits);
                    }
                    String audit = String.join("\n", audits);
                    assertFalse(audit.contains("\"isNativeHandled\":true") || audit.contains("NativeSlotRegion"),
                            context + ": a delegation lane runs no op natively; audits=" + audits);
                    assertSameWords(context + " first data", firstNative, actual, audits);
                    // Replay: the same compiled plan, new data, then the first data again. Each call must
                    // re-execute the lane's segment (host passes and views included) and match native.
                    INDArray[] feeds = {second, first};
                    INDArray[] natives = {secondNative, firstNative};
                    String[] names = {"replay with new data", "replay with the first data"};
                    for (int call = 0; call < feeds.length; ++call) {
                        int[] before = new int[handle.numSegments()];
                        for (int segment = 0; segment < before.length; ++segment)
                            before[segment] = handle.segmentExecCount(segment);
                        Map<String, INDArray> feed = feeds[call] == second ? secondFeed : firstFeed;
                        INDArray replayed = sd.output(feed, "out").get("out").dup();
                        owned.add(replayed);
                        for (int segment = 0; segment < before.length; ++segment) {
                            assertTrue(lane.ownsCompiledSegment(handle.segmentCompiledBackend(segment)),
                                    context + " " + names[call] + ": segment " + segment + " left the lane");
                            assertTrue(handle.segmentExecCount(segment) > before[segment], context + " "
                                    + names[call] + ": segment " + segment + " was not re-executed");
                        }
                        assertSameWords(context + " " + names[call], natives[call], replayed, audits);
                    }
                }
            }
            if (!refusals.isEmpty()) {
                outcome = "declined";
                audits.addAll(refusals);
                for (String refusal : refusals) {
                    assertTrue(refusal != null && refusal.contains("does not admit"),
                            context + ": a pin the lane cannot take must be refused as not admitted: " + refusal);
                    assertTrue(refusal.contains(EXACT_CONVERT_LIMIT), context + ": the lane declined a "
                            + "FLOAT32<->" + narrow + " conversion for a reason other than the measured library "
                            + "limit: " + refusal);
                }
                try (SameDiff auto = castGraph(from, to, base.length)) {
                    auto.setGraphExecutionMode(GraphExecutionMode.AUTO);
                    auto.setDspAutoCompileEnabled(true);
                    auto.setDspNativeAutoCompileEnabled(true);
                    for (int call = 0; call < CALLS; ++call) {
                        boolean useFirst = call % 2 == 0;
                        INDArray got = auto.output(Collections.singletonMap("x", useFirst ? first : second), "out")
                                .get("out").dup();
                        owned.add(got);
                        assertSameWords(context + " AUTO call " + call, useFirst ? firstNative : secondNative, got,
                                audits);
                    }
                    DspHandle handle = auto.dsp();
                    for (int segment = 0; segment < handle.numSegments(); ++segment)
                        assertFalse(lane.ownsCompiledSegment(handle.segmentCompiledBackend(segment)), context
                                + ": the lane declined this conversion, so it must not own segment " + segment);
                }
            }
        } finally {
            restoreLane.run();
            Nd4j.getEnvironment().allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
            owned.forEach(INDArray::close);
            System.out.println("OneDnnGraphExactConvertParityTest " + context + " outcome=" + outcome
                    + " audits=" + audits);
        }
    }

    static Stream<Arguments> boxViewCases() {
        return Stream.of(Arguments.of(DataType.HALF), Arguments.of(DataType.BFLOAT16));
    }

    /** apply_sgd over {@code type}: out = param - lr[0] * grad, lr read at its element 0 whatever its length. */
    private static SameDiff sgdGraph(DataType type, long length, long lrLength) {
        SameDiff sd = SameDiff.create();
        SDVariable param = sd.placeHolder("param", type, length);
        SDVariable grad = sd.placeHolder("grad", type, length);
        SDVariable lr = sd.placeHolder("lr", type, lrLength);
        SDVariable out = new ApplyGradientDescent(sd, param, grad, lr).outputVariable();
        sd.renameVariable(out.name(), "out");
        sd.setOutputs("out");
        return sd;
    }

    private static Map<String, INDArray> sgdFeed(INDArray param, INDArray grad, INDArray lr) {
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("param", param);
        feed.put("grad", grad);
        feed.put("lr", lr);
        return feed;
    }

    /** The native apply_sgd of {@code feed}: the same graph run slot by slot with DSP off. */
    private static INDArray nativeSgd(DataType type, Map<String, INDArray> feed, long length, long lrLength) {
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = sgdGraph(type, length, lrLength)) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            return sd.output(feed, "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    /**
     * A view of a view on the lane (OneDnnGraphBackend's oneDnnAliasRoot). apply_sgd reads lr at its element 0, so a
     * three-element lr is a strict prefix read as a box view of lr's own storage (tokenPrefix), and the lane widens that
     * 16-bit value exactly from its bytes (oneDnnAssembledWiden's oneDnnByteView): a byte view over the box view. The
     * segment binds that byte view to lr's buffer through both hops. The pin must be admitted, and every output word
     * must equal native's on the first call and on two replays of the same compiled plan with new data.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("boxViewCases")
    void byteViewOverBoxViewBindsTheRootStorage(DataType type) {
        LaneUnderTest lane = LaneUnderTest.ONEDNN_GRAPH;
        lane.requireRunnable();
        String context = type + " apply_sgd lr[3]";
        boolean half = type == DataType.HALF;
        int[] paramWords = half ? new int[]{0x3C00, 0xC000, 0x3800, 0x0001, 0x8000, 0x4200}
                : new int[]{0x3F80, 0xC000, 0x3F00, 0x0001, 0x8000, 0x4040};
        int[] gradWords = half ? new int[]{0x3C00, 0x3C00, 0xBC00, 0x4000, 0x3400, 0x0000}
                : new int[]{0x3F80, 0x3F80, 0xBF80, 0x4000, 0x3E80, 0x0000};
        // lr[0] is 0.5, then 0.25; native never reads lr[1] or lr[2], so they are distinct to make a positional read
        // visible.
        int[] lrFirstWords = half ? new int[]{0x3800, 0x4500, 0xC700} : new int[]{0x3F00, 0x40A0, 0xC0E0};
        int[] lrSecondWords = half ? new int[]{0x3400, 0x4900, 0xCB00} : new int[]{0x3E80, 0x4120, 0xC160};
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean helpers = Nd4j.getEnvironment().helpersAllowed();
        Runnable restoreLane = lane.applyEnvironment();
        List<INDArray> owned = new ArrayList<>();
        List<String> audits = new ArrayList<>();
        try {
            Nd4j.getEnvironment().allowHelpers(false);
            INDArray param = fromBits(paramWords, type);
            INDArray grad = fromBits(gradWords, type);
            INDArray lrFirst = fromBits(lrFirstWords, type);
            INDArray lrSecond = fromBits(lrSecondWords, type);
            owned.addAll(Arrays.asList(param, grad, lrFirst, lrSecond));
            Map<String, INDArray> firstFeed = sgdFeed(param, grad, lrFirst);
            Map<String, INDArray> secondFeed = sgdFeed(param, grad, lrSecond);
            INDArray firstNative = nativeSgd(type, firstFeed, paramWords.length, lrFirstWords.length);
            INDArray secondNative = nativeSgd(type, secondFeed, paramWords.length, lrFirstWords.length);
            owned.add(firstNative);
            owned.add(secondNative);
            InferenceSession.setDynamicShapePlanEnabled(true);
            try (SameDiff sd = sgdGraph(type, paramWords.length, lrFirstWords.length)) {
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.output(firstFeed, "out");
                DspHandle handle = sd.dsp();
                assumeTrue(handle.availableBackends().contains(TARGET), "no " + TARGET + " runtime in this artifact");
                handle.setBackendPriority(TARGET);
                assertTrue(handle.numSegments() > 0, context + ": a segment is required");
                for (int segment = 0; segment < handle.numSegments(); ++segment) {
                    try {
                        BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), segment, TARGET);
                        handle.invalidateSegmentCache(segment);
                    } catch (IllegalStateException declined) {
                        fail(context + ": the lane must take a first-element read of a whole operand (a box view, "
                                + "widened from its bytes): " + declined.getMessage());
                    }
                }
                INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                        () -> sd.output(firstFeed, "out").get("out").dup(), context);
                owned.add(actual);
                for (int segment = 0; segment < handle.numSegments(); ++segment) {
                    audits.add(handle.segmentCompilationAudit(segment));
                    assertTrue(lane.ownsCompiledSegment(handle.segmentCompiledBackend(segment)), context
                            + ": segment " + segment + " was admitted to the lane but not owned by OneDNN; audits="
                            + audits);
                }
                assertSameWords(context + " first data", firstNative, actual, audits);
                List<Map<String, INDArray>> feeds = Arrays.asList(secondFeed, firstFeed);
                INDArray[] natives = {secondNative, firstNative};
                String[] names = {"replay with a new lr", "replay with the first lr"};
                for (int call = 0; call < feeds.size(); ++call) {
                    int[] before = new int[handle.numSegments()];
                    for (int segment = 0; segment < before.length; ++segment)
                        before[segment] = handle.segmentExecCount(segment);
                    INDArray replayed = sd.output(feeds.get(call), "out").get("out").dup();
                    owned.add(replayed);
                    for (int segment = 0; segment < before.length; ++segment) {
                        assertTrue(lane.ownsCompiledSegment(handle.segmentCompiledBackend(segment)),
                                context + " " + names[call] + ": segment " + segment + " left the lane");
                        assertTrue(handle.segmentExecCount(segment) > before[segment], context + " "
                                + names[call] + ": segment " + segment + " was not re-executed");
                    }
                    assertSameWords(context + " " + names[call], natives[call], replayed, audits);
                }
            }
        } finally {
            restoreLane.run();
            Nd4j.getEnvironment().allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
            owned.forEach(INDArray::close);
            System.out.println("OneDnnGraphExactConvertParityTest " + context + " audits=" + audits);
        }
    }

    /** Every 16-bit storage word, 0x0000 through 0xFFFF: both zeros, every subnormal, normal, infinity and NaN. */
    private static int[] everySixteenBitWord() {
        int[] out = new int[1 << 16];
        for (int w = 0; w < out.length; ++w) out[w] = w;
        return out;
    }

    /** The FLOAT32 value of the HALF magnitude code {@code code} (sign clear, below 0x7C00), as float16.h decodes it. */
    private static float halfMagnitude(int code) {
        int exponent = code >> 10;
        int mantissa = code & 0x3FF;
        if (exponent == 0) return mantissa * 0x1p-24f;
        return Float.intBitsToFloat((exponent + 112) << 23 | mantissa << 13);
    }

    /**
     * FLOAT32 words for the exhaustive FLOAT32 -&gt; HALF sweep. For every finite HALF magnitude code c, both signs:
     * c's exact value; the midpoint to the next code up (a round-half-even tie, stored as the even code; above the
     * largest finite 65504 the midpoint is 65520, which rounds to infinity); and the FLOAT32 words one ulp below and
     * above that midpoint. Then the boundaries no code reaches: the FLOAT32 subnormals' ends, 2^-25's neighbours, the
     * largest FLOAT32 magnitude, both infinities, and NaNs of both signs with payloads (each must narrow to a NaN).
     */
    private static int[] halfNarrowSweep() {
        List<Integer> words = new ArrayList<>();
        for (int sign = 0; sign < 2; ++sign) {
            int signBit = sign << 31;
            for (int code = 0; code < 0x7C00; ++code) {
                float value = halfMagnitude(code);
                float next = code + 1 == 0x7C00 ? 65536.0f : halfMagnitude(code + 1);
                float midpoint = (value + next) / 2;
                words.add(Float.floatToRawIntBits(value) | signBit);
                words.add(Float.floatToRawIntBits(midpoint) | signBit);
                words.add(Float.floatToRawIntBits(Math.nextDown(midpoint)) | signBit);
                words.add(Float.floatToRawIntBits(Math.nextUp(midpoint)) | signBit);
            }
        }
        int[] boundaries = {0x00000001, 0x007FFFFF, 0x80000001, 0x807FFFFF, 0x32FFFFFF, 0x33000000, 0x33000001,
                0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000, 0x7F800001, 0xFFFFFFFF};
        for (int word : boundaries) words.add(word);
        int[] out = new int[words.size()];
        for (int i = 0; i < out.length; ++i) out[i] = words.get(i);
        return out;
    }

    static Stream<Arguments> exhaustiveCases() {
        return Stream.of(Arguments.of(DataType.HALF, DataType.FLOAT), Arguments.of(DataType.FLOAT, DataType.HALF),
                Arguments.of(DataType.BFLOAT16, DataType.FLOAT));
    }

    /**
     * The byte forms over the 16-bit float format (oneDnnAssembledWiden / oneDnnAssembledNarrow), exhaustively, bit for
     * bit against native: HALF widens every one of its 65536 words into FLOAT32 (float16.h cpu_ihalf2float: subnormals
     * as FLOAT32 normals, the sign of a zero, every NaN a NaN); FLOAT32 narrows into HALF over
     * {@link #halfNarrowSweep} (every code, every tie and its neighbours, the overflow and subnormal boundaries;
     * cpu_float2ihalf_rn's round-half-even, every NaN a NaN); and BFLOAT16 widens its 65536 words (the
     * byte-aligned case of the same form). The lane must take each conversion: a refusal here is a lane gap, never
     * routing. A replay of the same compiled plan with the words rotated must match native as well.
     */
    @ParameterizedTest(name = "{0}->{1}")
    @MethodSource("exhaustiveCases")
    void everyWordConvertsLikeNative(DataType from, DataType to) {
        LaneUnderTest lane = LaneUnderTest.ONEDNN_GRAPH;
        lane.requireRunnable();
        String context = from + "->" + to + " exhaustive";
        int[] base = from == DataType.FLOAT ? halfNarrowSweep() : everySixteenBitWord();
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean helpers = Nd4j.getEnvironment().helpersAllowed();
        Runnable restoreLane = lane.applyEnvironment();
        List<INDArray> owned = new ArrayList<>();
        List<String> audits = new ArrayList<>();
        try {
            Nd4j.getEnvironment().allowHelpers(false);
            INDArray first = fromBits(base, from);
            INDArray second = fromBits(rotated(base, 7919), from);
            owned.add(first);
            owned.add(second);
            INDArray firstNative = nativeCast(from, to, first);
            INDArray secondNative = nativeCast(from, to, second);
            owned.add(firstNative);
            owned.add(secondNative);
            InferenceSession.setDynamicShapePlanEnabled(true);
            try (SameDiff sd = castGraph(from, to, base.length)) {
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                Map<String, INDArray> firstFeed = Collections.singletonMap("x", first);
                sd.output(firstFeed, "out");
                DspHandle handle = sd.dsp();
                assumeTrue(handle.availableBackends().contains(TARGET), "no " + TARGET + " runtime in this artifact");
                handle.setBackendPriority(TARGET);
                assertTrue(handle.numSegments() > 0, context + ": a segment is required");
                for (int segment = 0; segment < handle.numSegments(); ++segment) {
                    try {
                        BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), segment, TARGET);
                        handle.invalidateSegmentCache(segment);
                    } catch (IllegalStateException declined) {
                        fail(context + ": the lane must take this conversion through its byte form, but declined "
                                + "segment " + segment + ": " + declined.getMessage());
                    }
                }
                INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                        () -> sd.output(firstFeed, "out").get("out").dup(), context);
                owned.add(actual);
                for (int segment = 0; segment < handle.numSegments(); ++segment) {
                    audits.add(handle.segmentCompilationAudit(segment));
                    assertTrue(lane.ownsCompiledSegment(handle.segmentCompiledBackend(segment)),
                            context + ": segment " + segment + " was not owned by OneDNN; audits=" + audits);
                }
                assertSameWords(context, firstNative, actual, audits);
                INDArray replayed = sd.output(Collections.singletonMap("x", second), "out").get("out").dup();
                owned.add(replayed);
                assertSameWords(context + " replay with rotated words", secondNative, replayed, audits);
            }
        } finally {
            restoreLane.run();
            Nd4j.getEnvironment().allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
            owned.forEach(INDArray::close);
        }
    }
}
