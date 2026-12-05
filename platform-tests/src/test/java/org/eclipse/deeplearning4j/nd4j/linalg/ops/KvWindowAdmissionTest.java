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
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.DeviceBackendGate.requireCudaGraphReplay;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.DeviceBackendGate.requireRecordingBackend;
import static org.eclipse.deeplearning4j.nd4j.linalg.ops.GatherDeviceIndexRecordTest.withCudaGraphReplayEnvironment;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Whole-window admission of every KV in-place writer: a call that writes the window rows
 * {@code [position, position + W)} into a cache of {@code S} rows is admitted only when the whole window fits,
 * {@code 0 <= position <= S - W}. Otherwise nothing is written and the refusal names the writer:
 * <ul>
 *   <li>CPU reads the host-resident position and throws at the call;</li>
 *   <li>CUDA reads the device-resident position in the kernel, writes no row and records the refusal in the device's
 *       kernel status record (execution/KernelStatusRecord.h); the record is published without a host wait and the
 *       next op on the device fails with the same text, after which the record is clear.</li>
 * </ul>
 * Both render one diagnostic: {@code <writer>: cache window start <position> is outside [0, <S - W>] (the KV capacity
 * minus the window rows); nothing was written}.
 *
 * <p>Each row is one writer at one window length: a window that straddles the end of the cache by one row and a
 * negative position are refused with the caches untouched, then a window that ends exactly at the end of the cache is
 * written in the same process, the next op succeeds, and the caches hold exactly that window. The writers are reached
 * through the ops that own them: {@code onnx_multi_head_attention} in in-place mode (kvInPlaceWrite, BHSD cache) and
 * {@code dot_product_attention_v2} with a cache position (kvInPlaceWriteBSHD over float caches,
 * kvInPlaceWriteQuantisedBSHD over INT8-stored INT8 / FP8 E4M3 / INT4 caches).</p>
 *
 * <p>A captured decode row runs {@code dot_product_attention_v2} writing its cache in place through DSP CUDA-graph
 * replay: the writes recorded into the graph only read the record (CUDA creates it with the device's managed
 * LaunchContext, before any capture), so the captured decode is green, and a straddling position on a later replay
 * is still refused and reported.</p>
 *
 * <p>The Vulkan device record lands with the compiled-lane statuses; until then this witness runs on CPU and CUDA.</p>
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class KvWindowAdmissionTest extends BaseNd4jTestWithBackends {

    private static final int B = 1;
    /** Query heads; every KV head serves two. */
    private static final int QH = 4;
    private static final int KVH = 2;
    private static final int D = 4;
    /** Rows of every cache. */
    private static final int S = 8;
    /** One decode token, a two-row window and the verify window of K = 4. */
    private static final int[] WINDOWS = {1, 2, 5};
    /** What an untouched float cache row holds. */
    private static final float SENTINEL = -3.0f;

    /** A KV in-place writer and the op call that reaches it. */
    enum Writer {
        IN_PLACE_BHSD("kvInPlaceWrite", -1),
        IN_PLACE_BSHD("kvInPlaceWriteBSHD", -1),
        QUANTISED_INT8("kvInPlaceWriteQuantisedBSHD (INT8)", KVCacheQuantize.FORMAT_INT8),
        QUANTISED_FP8_E4M3("kvInPlaceWriteQuantisedBSHD (FP8)", KVCacheQuantize.FORMAT_FP8_E4M3),
        QUANTISED_INT4("kvInPlaceWriteQuantisedBSHD (INT4)", KVCacheQuantize.FORMAT_INT4);

        final String producer;
        final int quantFormat;

        Writer(String producer, int quantFormat) {
            this.producer = producer;
            this.quantFormat = quantFormat;
        }

        boolean quantised() {
            return quantFormat >= 0;
        }
    }

    public static Stream<Arguments> backendWriterAndWindow() {
        return configs().flatMap(backend -> Arrays.stream(Writer.values())
                .flatMap(writer -> Arrays.stream(WINDOWS).boxed()
                        .map(window -> Arguments.of(backend.get()[0], writer, window))));
    }

    @ParameterizedTest
    @MethodSource("backendWriterAndWindow")
    public void aWindowThatDoesNotFitIsRefusedNamingTheWriterAndTheProcessRecovers(Nd4jBackend backend, Writer writer,
                                                                                  int window) {
        requireRecordingBackend("the Vulkan device record lands with the compiled-lane statuses");
        final boolean cpu = Nd4j.getEnvironment().isCPU();

        final Caches caches = new Caches(writer);
        final INDArray keyWindow = window(window, 1);
        final INDArray valueWindow = window(window, 2);
        final int maxStart = S - window;

        for (int position : new int[]{maxStart + 1, -1}) {
            final String context = writer + " W=" + window + " position=" + position;
            final String expected = expectedRefusal(writer.producer, position, maxStart);
            final String surfaced = refusalMessage(context, cpu,
                    () -> call(writer, caches, keyWindow, valueWindow, window, position));
            assertTrue(surfaced.contains(expected),
                    context + ": the refusal must name the writer and the window; expected \"" + expected
                            + "\" in \"" + surfaced + "\"");
            caches.assertUntouched(context);
        }

        // Exact fit, same process: written, and the next op succeeds (the record is clear).
        final String context = writer + " W=" + window + " exact fit at " + maxStart;
        call(writer, caches, keyWindow, valueWindow, window, maxStart);
        Nd4j.getExecutioner().commit();
        nextOp();
        caches.assertHoldTheWindowAt(context, keyWindow, valueWindow, maxStart);
    }

    /** Rows of the captured-decode cache; one row per decode step. */
    private static final int REPLAY_ROWS = 4;

    /**
     * A captured decode: {@code dot_product_attention_v2} writing a {@code REPLAY_ROWS}-row BSHD cache in place reaches
     * DSP CUDA-graph replay (its kvInPlaceWriteBSHD launches recorded into the graph read the device's kernel status
     * record, which exists since the managed context was created, so nothing is allocated inside the capture) and is
     * green. A later replay whose position puts its one-row window past the cache writes nothing, and the refusal,
     * published at the plan exit, fails the next op naming kvInPlaceWriteBSHD. The plan stays on replay, and an
     * exact-fit replay afterwards writes its row.
     */
    @ParameterizedTest
    @MethodSource("configs")
    public void aCapturedDecodeIsGreenAndAStraddleOnALaterReplayIsReported(Nd4jBackend backend) {
        requireCudaGraphReplay("CUDA-graph replay");
        final var environment = Nd4j.getEnvironment();
        final boolean dynamicPlans = InferenceSession.isDynamicShapePlanEnabled();
        final boolean sectionFusion = environment.tritonSectionFusion();
        final boolean graphCapture = environment.tritonGraphCapture();
        final boolean compileAll = environment.tritonCompileAll();
        final boolean consolidatedArgs = environment.tritonConsolidatedArgTable();
        final boolean dirtyTracking = environment.tritonArgDirtyTracking();
        final boolean mergeSegments = environment.dspFreezeMergeSegments();
        final int captureMinExec = environment.tritonCaptureMinExec();
        final String forceRecompile = System.getProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE);
        System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE, "true");
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            environment.setTritonSectionFusion(true);
            environment.setTritonGraphCapture(false);
            environment.setTritonCompileAll(true);
            environment.setTritonConsolidatedArgTable(true);
            environment.setTritonArgDirtyTracking(true);
            environment.setDspFreezeMergeSegments(true);
            environment.setTritonCaptureMinExec(1);

            try (SameDiff sd = SameDiff.create()) {
                final INDArray query = Nd4j.createFromArray(0.4f, -0.2f).reshape(1, 1, 1, 2);
                final INDArray key = Nd4j.createFromArray(0.75f, 1.25f).reshape(1, 1, 1, 2);
                final INDArray value = Nd4j.createFromArray(3.0f, 4.0f).reshape(1, 1, 1, 2);
                final INDArray keys = Nd4j.zeros(DataType.FLOAT, 1, REPLAY_ROWS, 1, 2);
                final INDArray values = Nd4j.zeros(DataType.FLOAT, 1, REPLAY_ROWS, 1, 2);
                final INDArray position = Nd4j.scalar(DataType.LONG, 1);
                final INDArray bias = Nd4j.zeros(DataType.FLOAT, 1, 1, 1, REPLAY_ROWS);

                buildInPlaceDecode(sd);

                final Map<String, INDArray> feeds = new HashMap<>(Map.of("q", query, "k", key, "v", value,
                        "keys", keys, "values", values, "position", position, "bias", bias));
                for (int warmup = 0; warmup < 12; warmup++) {
                    keys.assign(0);
                    values.assign(0);
                    sd.output(feeds, "out").values().forEach(INDArray::close);
                    Nd4j.getExecutioner().commit();
                }
                DspPlanAssertions.assertTotalGraphReplaysAtLeast(sd, 1,
                        "the decode must reach CUDA-graph replay with its cache writes captured");
                DspPlanAssertions.assertFullyReplaying(sd, "captured in-place decode");
                DspPlanAssertions.assertNoCaptureFailures(sd, "captured in-place decode");

                // A later replay whose one-row window starts at the end of the cache.
                keys.assign(0);
                values.assign(0);
                final INDArray keysBefore = keys.dup();
                final INDArray valuesBefore = values.dup();
                position.assign(REPLAY_ROWS);
                final String context = "captured decode, replay at position " + REPLAY_ROWS;
                final String surfaced = refusalMessage(context, false,
                        () -> sd.output(feeds, "out").values().forEach(INDArray::close));
                final String expected = expectedRefusal("kvInPlaceWriteBSHD", REPLAY_ROWS, REPLAY_ROWS - 1);
                assertTrue(surfaced.contains(expected),
                        context + ": expected \"" + expected + "\" in \"" + surfaced + "\"");
                assertEquals(keysBefore, keys, context + ": the refused replay must leave the key cache untouched");
                assertEquals(valuesBefore, values, context + ": the refused replay must leave the value cache untouched");

                // Exact fit on the same plan: the last row is written and the next op succeeds.
                position.assign(REPLAY_ROWS - 1);
                sd.output(feeds, "out").values().forEach(INDArray::close);
                Nd4j.getExecutioner().commit();
                nextOp();
                final INDArray expectedKeys = keysBefore.dup();
                expectedKeys.get(NDArrayIndex.all(), NDArrayIndex.interval(REPLAY_ROWS - 1, REPLAY_ROWS),
                        NDArrayIndex.all(), NDArrayIndex.all()).assign(key);
                final INDArray expectedValues = valuesBefore.dup();
                expectedValues.get(NDArrayIndex.all(), NDArrayIndex.interval(REPLAY_ROWS - 1, REPLAY_ROWS),
                        NDArrayIndex.all(), NDArrayIndex.all()).assign(value);
                assertEquals(expectedKeys, keys, "exact-fit replay: key cache");
                assertEquals(expectedValues, values, "exact-fit replay: value cache");
                DspPlanAssertions.assertFullyReplaying(sd, "in-place decode after a refused replay");
                DspPlanAssertions.assertNoCaptureFailures(sd, "in-place decode after a refused replay");
            }
        } finally {
            environment.setTritonCaptureMinExec(captureMinExec);
            environment.setDspFreezeMergeSegments(mergeSegments);
            environment.setTritonArgDirtyTracking(dirtyTracking);
            environment.setTritonConsolidatedArgTable(consolidatedArgs);
            environment.setTritonCompileAll(compileAll);
            environment.setTritonGraphCapture(graphCapture);
            environment.setTritonSectionFusion(sectionFusion);
            InferenceSession.setDynamicShapePlanEnabled(dynamicPlans);
            if (forceRecompile == null) {
                System.clearProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE);
            } else {
                System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE, forceRecompile);
            }
            Nd4j.getExecutioner().commit();
        }
    }

    /**
     * The plan's per-call guard (ADR-0145 case (ii)) holds a host-actual placeholder cache position to the writer's
     * whole-window rule before anything launches. The captured in-place decode is fed host-written positions only, so
     * the position is host-actual on every call. A later replay whose host-written position puts its one-row window past
     * the cache is refused AT the call with the writer's text: no graph replay runs for it, the caches are untouched and
     * no device record is left behind (the kernel never ran, so the next op is green). An exact-fit host-written replay
     * afterwards writes its row on the same plan. A device-written position is the device record's case
     * (aCapturedDecodeIsGreenAndAStraddleOnALaterReplayIsReported).
     */
    @ParameterizedTest
    @MethodSource("configs")
    public void aCapturedDecodeRefusesAHostActualStraddleBeforeTheLaunch(Nd4jBackend backend) {
        requireCudaGraphReplay("CUDA-graph replay");
        withCudaGraphReplayEnvironment(() -> {
            try (SameDiff sd = SameDiff.create()) {
                final INDArray key = Nd4j.createFromArray(0.75f, 1.25f).reshape(1, 1, 1, 2);
                final INDArray value = Nd4j.createFromArray(3.0f, 4.0f).reshape(1, 1, 1, 2);
                final INDArray keys = Nd4j.zeros(DataType.FLOAT, 1, REPLAY_ROWS, 1, 2);
                final INDArray values = Nd4j.zeros(DataType.FLOAT, 1, REPLAY_ROWS, 1, 2);
                buildInPlaceDecode(sd);

                // Host-written position scalars only: host-actual on every call.
                final Map<String, INDArray> feeds = new HashMap<>(Map.of(
                        "q", Nd4j.createFromArray(0.4f, -0.2f).reshape(1, 1, 1, 2), "k", key, "v", value,
                        "keys", keys, "values", values, "position", Nd4j.scalar(DataType.LONG, 1L),
                        "bias", Nd4j.zeros(DataType.FLOAT, 1, 1, 1, REPLAY_ROWS)));
                for (int warmup = 0; warmup < 12; warmup++) {
                    keys.assign(0);
                    values.assign(0);
                    sd.output(feeds, "out").values().forEach(INDArray::close);
                    Nd4j.getExecutioner().commit();
                }
                DspPlanAssertions.assertTotalGraphReplaysAtLeast(sd, 1,
                        "the decode must reach CUDA-graph replay with its cache writes captured");
                DspPlanAssertions.assertNoCaptureFailures(sd, "captured in-place decode, host-actual position");

                // A later replay fed a host-written position at the end of the cache.
                keys.assign(0);
                values.assign(0);
                Nd4j.getExecutioner().commit();
                final INDArray keysBefore = keys.dup();
                final INDArray valuesBefore = values.dup();
                feeds.put("position", Nd4j.scalar(DataType.LONG, (long) REPLAY_ROWS));
                final String context = "captured decode, host-actual position " + REPLAY_ROWS;
                final int replaysBefore = DspPlanAssertions.getTotalGraphReplays(sd);
                String surfaced = null;
                try {
                    sd.output(feeds, "out").values().forEach(INDArray::close);
                } catch (RuntimeException atTheCall) {
                    final StringBuilder all = new StringBuilder();
                    for (Throwable t = atTheCall; t != null && t.getCause() != t; t = t.getCause()) {
                        if (t.getMessage() != null) all.append(t.getMessage()).append(" | ");
                    }
                    surfaced = all.toString();
                }
                if (surfaced == null) {
                    nextOp();
                    fail(context + ": the plan's guard must refuse a host-actual straddle at the call, before the launch");
                }
                final String expected = expectedRefusal("kvInPlaceWriteBSHD", REPLAY_ROWS, REPLAY_ROWS - 1);
                assertTrue(surfaced.contains(expected),
                        context + ": expected \"" + expected + "\" in \"" + surfaced + "\"");
                assertEquals(replaysBefore, DspPlanAssertions.getTotalGraphReplays(sd),
                        context + ": nothing may launch for a call the guard refused");
                Nd4j.getExecutioner().commit();
                // No device record: the refused call launched nothing, so the next op is green.
                nextOp();
                assertEquals(keysBefore, keys, context + ": the refused call must leave the key cache untouched");
                assertEquals(valuesBefore, values, context + ": the refused call must leave the value cache untouched");

                // Exact fit, host-written, on the same plan: the last row is written.
                feeds.put("position", Nd4j.scalar(DataType.LONG, (long) (REPLAY_ROWS - 1)));
                sd.output(feeds, "out").values().forEach(INDArray::close);
                Nd4j.getExecutioner().commit();
                nextOp();
                final INDArray expectedKeys = keysBefore.dup();
                expectedKeys.get(NDArrayIndex.all(), NDArrayIndex.interval(REPLAY_ROWS - 1, REPLAY_ROWS),
                        NDArrayIndex.all(), NDArrayIndex.all()).assign(key);
                final INDArray expectedValues = valuesBefore.dup();
                expectedValues.get(NDArrayIndex.all(), NDArrayIndex.interval(REPLAY_ROWS - 1, REPLAY_ROWS),
                        NDArrayIndex.all(), NDArrayIndex.all()).assign(value);
                assertEquals(expectedKeys, keys, "exact-fit host-actual replay: key cache");
                assertEquals(expectedValues, values, "exact-fit host-actual replay: value cache");
                DspPlanAssertions.assertNoCaptureFailures(sd, "in-place decode after a guard-refused call");
            }
        });
    }

    /**
     * The captured-decode graph: {@code dot_product_attention_v2} over one query row writing its key/value windows in
     * place into {@code REPLAY_ROWS}-row BSHD caches at the placeholder {@code position}, plus 0.25. Compiled for DSP.
     */
    private static void buildInPlaceDecode(SameDiff sd) {
        final SDVariable q = sd.placeHolder("q", DataType.FLOAT, 1, 1, 1, 2);
        final SDVariable k = sd.placeHolder("k", DataType.FLOAT, 1, 1, 1, 2);
        final SDVariable v = sd.placeHolder("v", DataType.FLOAT, 1, 1, 1, 2);
        final SDVariable keyCache = sd.placeHolder("keys", DataType.FLOAT, 1, REPLAY_ROWS, 1, 2);
        final SDVariable valueCache = sd.placeHolder("values", DataType.FLOAT, 1, REPLAY_ROWS, 1, 2);
        final SDVariable cachePosition = sd.placeHolder("position", DataType.LONG);
        final SDVariable attentionBias = sd.placeHolder("bias", DataType.FLOAT, 1, 1, 1, REPLAY_ROWS);
        sd.nn.dotProductAttentionV2("attention", q, v, k, null, null, keyCache, valueCache, cachePosition,
                attentionBias, 1.0, 0.0, false, false).add("out", 0.25);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.compileDynamicShapePlan("out");
        sd.compileNativeDynamicShapePlan("out");
    }

    // ------------------------------------------------------------------------------------------------------------
    // Shared with the other KV writer tests of this package.

    /** The diagnostic of a refused window (describeKernelStatus of execution/KernelStatusRecord.h). */
    public static String expectedRefusal(String producer, long position, long maxStart) {
        return producer + ": cache window start " + position + " is outside [0, " + maxStart
                + "] (the KV capacity minus the window rows); nothing was written";
    }

    /**
     * Run the refused call, retire it and run the next op; returns the messages of the thrown exception's cause chain.
     * CPU must throw at the call. A device refusal surfaces at the first declarable-op entry or plan boundary after its
     * publication landed: the next op here, or a nested op of the same call when the publication landed that early.
     * Afterwards the record is clear and the process continues (one more op succeeds).
     */
    public static String refusalMessage(String context, boolean cpu, Runnable refusedCall) {
        try {
            refusedCall.run();
        } catch (RuntimeException atTheCall) {
            nextOp();
            return messages(atTheCall);
        }
        if (cpu) fail(context + ": CPU must refuse at the call");
        Nd4j.getExecutioner().commit();
        try {
            nextOp();
        } catch (RuntimeException atTheNextOp) {
            nextOp();
            return messages(atTheNextOp);
        }
        fail(context + ": the device refusal must surface at the next op");
        return null;
    }

    /** Any declarable op on the device: its entry surfaces a published refusal. */
    public static void nextOp() {
        final INDArray x = Nd4j.ones(DataType.FLOAT, 4);
        Nd4j.exec(DynamicCustomOp.builder("identity").addInputs(x).addOutputs(x.ulike()).build());
        Nd4j.getExecutioner().commit();
    }

    private static String messages(Throwable thrown) {
        final StringBuilder all = new StringBuilder();
        for (Throwable t = thrown; t != null; t = t.getCause()) {
            if (t.getMessage() != null) all.append(t.getMessage()).append(" | ");
            if (t.getCause() == t) break;
        }
        return all.toString();
    }

    private static void call(Writer writer, Caches caches, INDArray keyWindow, INDArray valueWindow, int window,
                             int position) {
        final INDArray cachePosition = Nd4j.scalar((long) position).castTo(DataType.INT64);
        final INDArray empty = Nd4j.empty(DataType.FLOAT);
        if (writer == Writer.IN_PLACE_BHSD) {
            // onnx_multi_head_attention in-place: query/key/value [B, W, hidden], caches BHSD [B, KVH, S, D].
            final INDArray query = Nd4j.linspace(DataType.FLOAT, 0.25, 0.125, B * window * QH * D)
                    .reshape(B, window, QH * D);
            Nd4j.exec(DynamicCustomOp.builder("onnx_multi_head_attention")
                    .addInputs(query, keyWindow.reshape(B, window, KVH * D),
                            valueWindow.reshape(B, window, KVH * D), empty, caches.key, caches.value, cachePosition)
                    .addIntegerArguments(QH, 1)
                    .addFloatingPointArguments(0.0)
                    .build());
            return;
        }
        // dot_product_attention_v2 with a cache position: queries, values, keys, query mask, value mask, key cache,
        // value cache, cache position, bias. Queries [B, W, QH, D], windows [B, W, KVH, D].
        final INDArray query = Nd4j.linspace(DataType.FLOAT, 0.25, 0.125, B * window * QH * D).reshape(B, window, QH, D);
        final DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(query, valueWindow, keyWindow, empty, empty, caches.key, caches.value, cachePosition, empty)
                .addFloatingPointArguments(1.0 / Math.sqrt(D), 0.0)
                .addBooleanArguments(true, false, true);
        if (writer.quantised()) builder.addIntegerArguments(0, writer.quantFormat);
        Nd4j.exec(builder.build());
    }

    /** A [B, W, KVH, D] window of distinct values. */
    private static INDArray window(int window, int seed) {
        return Nd4j.linspace(DataType.FLOAT, seed, 0.5, B * window * KVH * D).reshape(B, window, KVH, D);
    }

    /** The key and value caches of a writer and their contents before any call. */
    private static final class Caches {
        final Writer writer;
        final INDArray key;
        final INDArray value;
        final INDArray keyBefore;
        final INDArray valueBefore;

        Caches(Writer writer) {
            this.writer = writer;
            if (writer == Writer.IN_PLACE_BHSD) {
                key = Nd4j.valueArrayOf(new long[]{B, KVH, S, D}, SENTINEL, DataType.FLOAT);
                value = Nd4j.valueArrayOf(new long[]{B, KVH, S, D}, SENTINEL, DataType.FLOAT);
            } else if (writer == Writer.IN_PLACE_BSHD) {
                key = Nd4j.valueArrayOf(new long[]{B, S, KVH, D}, SENTINEL, DataType.FLOAT);
                value = Nd4j.valueArrayOf(new long[]{B, S, KVH, D}, SENTINEL, DataType.FLOAT);
            } else {
                // Row-inline: the code bytes then the FLOAT32 scale (codeBytes = D, or ceil(D / 2) for INT4).
                final int codeBytes = writer.quantFormat == KVCacheQuantize.FORMAT_INT4 ? (D + 1) / 2 : D;
                key = Nd4j.zeros(DataType.INT8, B, S, KVH, codeBytes + 4);
                value = Nd4j.zeros(DataType.INT8, B, S, KVH, codeBytes + 4);
            }
            keyBefore = key.dup();
            valueBefore = value.dup();
        }

        void assertUntouched(String context) {
            assertEquals(keyBefore, key, context + ": a refused call must leave the key cache untouched");
            assertEquals(valueBefore, value, context + ": a refused call must leave the value cache untouched");
        }

        void assertHoldTheWindowAt(String context, INDArray keyWindow, INDArray valueWindow, int position) {
            assertEquals(expected(keyBefore, keyWindow, position), key, context + ": key cache");
            assertEquals(expected(valueBefore, valueWindow, position), value, context + ": value cache");
        }

        private INDArray expected(INDArray before, INDArray window, int position) {
            final int rows = (int) window.size(1);
            final INDArray expected = before.dup();
            if (writer == Writer.IN_PLACE_BHSD) {
                expected.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(position, position + rows),
                        NDArrayIndex.all()).assign(window.permute(0, 2, 1, 3));
            } else if (writer == Writer.IN_PLACE_BSHD) {
                expected.get(NDArrayIndex.all(), NDArrayIndex.interval(position, position + rows), NDArrayIndex.all(),
                        NDArrayIndex.all()).assign(window);
            } else {
                // The writer stores exactly the rows kv_cache_quantize produces for the window.
                final INDArray rowsOfTheWindow = Nd4j.exec(new KVCacheQuantize(window, writer.quantFormat, true))[0];
                expected.get(NDArrayIndex.all(), NDArrayIndex.interval(position, position + rows), NDArrayIndex.all(),
                        NDArrayIndex.all()).assign(rowsOfTheWindow);
            }
            return expected;
        }
    }
}
