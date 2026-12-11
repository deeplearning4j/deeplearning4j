/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Layout witness for a compiled DSP lane: an external input whose layout changes under a live plan is re-admitted
 * on the live layout, an identical generated program is never built twice, and every result stays bit-exact with
 * native.
 *
 * <p>The external is a VARIABLE, not a placeholder. A placeholder's strides and order are part of the native plan
 * cache key (DynamicShapePlanExecutor's hashPlaceholderKeyShape), so a re-laid-out placeholder dispatches to another
 * plan. A VARIABLE is re-resolved by identity on the frozen fast path and reaches the SAME plan with its new layout,
 * where rebindExternalInputAliases notices the layout change and the segment shape key (rank, extents, non-unit
 * strides, dtype, order) drifts, which forces re-admission. The variable is re-laid-out as a dense F-order copy of the
 * same values: SameDiff stores a view as a dense copy, so a dense array of the other order is the layout change a
 * variable can carry.
 *
 * <p>OPENVINO (nd4j-native) is DIRECT_COMPILED: its segment re-admits on a drifted key even after the compilation
 * seal. The lane first executes on the C-order variable, then on the F-order one, then on the C-order one again. The
 * last step's island has exactly the first step's model text, so it must not compile a model:
 * {@code OPENVINO_MODEL_ARTIFACT source=compile} appears at most once per persistent key, and the return is served by
 * the in-process topology share or the compiled-model tier. NVRTC (CUDA) is checked pre-seal: the variable is
 * re-laid-out right after the first, compiling call, before the plan seals, and each CUBIN identity
 * ({@code JIT_ARTIFACT_CACHE store}) is stored at most once.
 *
 * <p>Operands are small integers, so every product and sum is exact in binary32 and a fused multiply-add cannot
 * differ from a separate multiply and add: bit-exactness here is a statement about addressing, not about rounding.
 *
 * <p>After every lane execution, {@link DspHandle#backendCacheStats()} must name exactly the backends that hold the
 * plan's segments, each with its segment count, and the lane's own entry must be nonzero: the per-backend report every
 * artifact's {@code getPlanBackendCacheStats} gives (a report that names one backend for all of them fails).
 */
class CompiledLaneLayoutReadmissionTest {
    private static final long ROWS = 6;
    private static final long COLS = 10;

    /**
     * Re-admission on a drifted layout: {@code executeSegmentWithSpecificBackend} on direct-compiled CPU lanes
     * ({@code needs compile: shape-key-changed}), or {@code rebindExternalInputAliases} on CUDA graph-captured lanes
     * ({@code EXT_REBIND: changedInputs=... rewarmedSegments=...}) followed by {@code phaseCompile} re-admission.
     */
    private static final Pattern SHAPE_KEY_READMISSION = Pattern.compile(
            "needs compile: shape-key-changed|EXT_REBIND: changedInputs=[1-9]\\d*[^\\n]*rewarmedSegments=[1-9]\\d*");
    /** An OpenVINO island build (with where its model came from and its persistent key) or an in-process share. */
    private static final Pattern OPENVINO_ARTIFACT = Pattern.compile(
            "OPENVINO_MODEL_ARTIFACT source=(compile|cache|bundle) key=([0-9a-f]{64}|<none>) model=island "
                    + "|ARTIFACT_CACHE engine=openvino seg\\[\\d+-\\d+\\] HIT tier=memory scope=shared");
    /** The NVRTC CUBIN cache's verdict for one compile: a store or disabled line (groups 1-2), or a disk HIT
     *  (ArtifactCacheWitness.h ARTIFACT_CACHE, group 3 its identity); a disabled cache cannot witness artifact reuse. */
    private static final Pattern NVRTC_ARTIFACT = Pattern.compile(
            "JIT_ARTIFACT_CACHE (store|disabled) engine=nvrtc(?: arch=[^\\s\"\\\\]+)?"
                    + "(?: identity=([^\\s\"\\\\]+))?"
                    + "|ARTIFACT_CACHE engine=nvrtc seg\\[-?\\d+--?\\d+\\] HIT tier=disk scope=shared identity=([0-9a-f]+)");

    static Stream<LaneUnderTest> lanes() {
        return Stream.of(LaneUnderTest.OPENVINO, LaneUnderTest.NVRTC);
    }

    /** One artifact event: whether it created a new artifact, and the artifact's identity (null for a share). */
    private static final class ArtifactEvent {
        final boolean created;
        final String identity;
        final String line;

        ArtifactEvent(boolean created, String identity, String line) {
            this.created = created;
            this.identity = identity;
            this.line = line;
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("lanes")
    void reLaidOutVariableReadmitsWithoutRebuildingIdenticalText(LaneUnderTest lane) {
        lane.requireRunnable();
        final String context = lane + "/layout-readmission";
        final INDArray x = integral(3);
        final INDArray wC = integral(5);
        final INDArray wF = wC.dup('f');
        assertEquals('f', wF.ordering(), context + ": the re-laid-out variable must be F-order");
        assertFalse(wF.isView(), context + ": a view would be stored as a dense C-order copy");
        final INDArray expected = nativeReference(x, wC);
        KernelCatalogComparison.assertBitExact(context + ": native is layout-independent", expected,
                nativeReference(x, wF));

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final int previousLevel = Nd4j.getNativeOps().dspDiagGetLevel();
        final Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create(); DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.SEGMENT
                        | DspDiagnostics.MEMORY)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.setLevel(Math.max(previousLevel, DspDiagnostics.LEVEL_DETAILED));
            DspDiagnostics.clear();
            final SDVariable in = sd.placeHolder("x", DataType.FLOAT, ROWS, COLS);
            final SDVariable w = sd.var("w", wC.dup('c'));
            in.mul(w).add(w).rename("out");
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            final Map<String, INDArray> feeds = Collections.singletonMap("x", x);
            final Supplier<INDArray> run = () -> sd.output(feeds, "out").get("out").dup('c');
            final Map<String, Integer> created = new HashMap<>();

            if (lane == LaneUnderTest.OPENVINO) {
                // C-order: the lane compiles and executes.
                KernelCatalogComparison.assertBitExact(context + " C-order", expected,
                        lane.executeInLane(sd, run, context + " C-order"));
                final DspHandle handle = sd.dsp();
                final long plan = handle.getNativePlanHandle().address();
                final List<ArtifactEvent> first = artifactEvents(lane, DspDiagnostics.getJsonReport());
                assertFalse(first.isEmpty(), context + ": the C-order run built no island");
                recordCreated(created, first, context + " C-order");
                assertBackendCacheStats(lane, handle, context + " C-order");

                // F-order after the seal: a DIRECT_COMPILED segment re-admits on the drifted key.
                assertReadmitted(lane, sd, w, wF, run, expected, plan, created, context + " F-order");

                // C-order again: the same model text as the first step, so no model may be compiled.
                final List<ArtifactEvent> back =
                        assertReadmitted(lane, sd, w, wC.dup('c'), run, expected, plan, created, context + " C-order again");
                for (ArtifactEvent event : back)
                    assertFalse(event.created, context + ": returning to the first layout compiled a model for text "
                            + "already built in this test: " + event.line);
            } else {
                // NVRTC: execute in-lane so FROZEN_INPUT_OPT records placeholderIndices before rebinding `w`
                // to F-order; the layout drift then hits the same native plan and re-admits the segment in-place.
                KernelCatalogComparison.assertBitExact(context + " C-order", expected,
                        lane.executeInLane(sd, run, context + " C-order"));
                final DspHandle handle = sd.dsp();
                assertTrue(handle.isCompiled(), context + ": the C-order run did not compile the plan");
                final long plan = handle.getNativePlanHandle().address();
                final List<ArtifactEvent> first = artifactEvents(lane, DspDiagnostics.getJsonReport());
                assertFalse(first.isEmpty(), context + ": the C-order run compiled no CUBIN");
                recordCreated(created, first, context + " C-order");
                assertReadmitted(lane, sd, w, wF, run, expected, plan, created, context + " F-order");
                for (int s = 0; s < handle.numSegments(); s++)
                    assertTrue(lane.ownsCompiledSegment(handle.segmentCompiledBackend(s)), context + ": segment " + s
                            + " was compiled by '" + handle.segmentCompiledBackend(s) + "', not " + lane);
            }
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * Rebinds {@code w} to {@code layout}, runs until the lane executed post-drift, and asserts the drift re-admitted
     * the segment on the same plan, created no artifact twice, and stayed bit-exact. Returns the artifact events of
     * the re-admission.
     */
    private static List<ArtifactEvent> assertReadmitted(LaneUnderTest lane, SameDiff sd, SDVariable w, INDArray layout,
                                                        Supplier<INDArray> run, INDArray expected, long plan,
                                                        Map<String, Integer> created, String context) {
        DspDiagnostics.clear();
        w.setArray(layout);
        final DspHandle handle = sd.dsp();
        final INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle, run, context);
        KernelCatalogComparison.assertBitExact(context, expected, actual);
        final String report = DspDiagnostics.getJsonReport();
        assertEquals(plan, handle.getNativePlanHandle().address(),
                context + ": the re-laid-out variable reached another native plan, so nothing was re-admitted");
        assertTrue(SHAPE_KEY_READMISSION.matcher(report).find(),
                context + ": no segment re-admitted on the drifted shape key");
        final List<ArtifactEvent> events = artifactEvents(lane, report);
        assertFalse(events.isEmpty(), context + ": the re-admission reached no artifact (no build, share or cache)");
        recordCreated(created, events, context);
        for (int s = 0; s < handle.numSegments(); s++)
            assertTrue(lane.ownsCompiledSegment(handle.segmentCompiledBackend(s)), context + ": segment " + s
                    + " was compiled by '" + handle.segmentCompiledBackend(s) + "', not " + lane);
        assertBackendCacheStats(lane, handle, context);
        return events;
    }

    /**
     * {@link DspHandle#backendCacheStats()} names exactly the backends holding the plan's segments, with each one's
     * segment count as {@link DspHandle#segmentCompiledBackend} reports it, and the lane's own entry is nonzero.
     */
    private static void assertBackendCacheStats(LaneUnderTest lane, DspHandle handle, String context) {
        final Map<String, Integer> expected = new TreeMap<>();
        for (int s = 0; s < handle.numSegments(); s++) {
            final String backend = handle.segmentCompiledBackend(s);
            if (backend != null && !backend.isEmpty()) expected.merge(backend, 1, Integer::sum);
        }
        final String stats = handle.backendCacheStats();
        final JsonObject report = new JsonParser().parse(stats).getAsJsonObject();
        assertTrue(report.has("backends"), context + ": backendCacheStats() has no backends list: " + stats);
        final Map<String, Integer> reported = new TreeMap<>();
        for (JsonElement element : report.getAsJsonArray("backends")) {
            final JsonObject backend = element.getAsJsonObject();
            reported.put(backend.get("name").getAsString(), backend.get("compiledSegments").getAsInt());
        }
        assertEquals(expected, reported, context + ": backendCacheStats() must name each backend holding a segment, "
                + "with its segment count: " + stats);
        int laneSegments = 0;
        for (Map.Entry<String, Integer> entry : reported.entrySet())
            if (lane.ownsCompiledSegment(entry.getKey())) laneSegments += entry.getValue();
        assertTrue(laneSegments > 0, context + ": backendCacheStats() reports no segment compiled by " + lane + ": "
                + stats);
    }

    /** Counts each created artifact's identity; an identity created twice is identical text built twice. */
    private static void recordCreated(Map<String, Integer> created, List<ArtifactEvent> events, String context) {
        for (ArtifactEvent event : events) {
            if (!event.created) continue;
            assertTrue(event.identity != null && !event.identity.equals("<none>"),
                    context + ": a created artifact carries no persistent identity, so reuse cannot be checked: "
                            + event.line);
            final int count = created.merge(event.identity, 1, Integer::sum);
            assertEquals(1, count, context + ": artifact " + event.identity + " was created " + count
                    + " times for identical text: " + event.line);
        }
    }

    private static List<ArtifactEvent> artifactEvents(LaneUnderTest lane, String report) {
        final List<ArtifactEvent> events = new ArrayList<>();
        if (lane == LaneUnderTest.OPENVINO) {
            final Matcher m = OPENVINO_ARTIFACT.matcher(report);
            while (m.find()) {
                // group(1) is null for a topology share, which builds nothing.
                events.add(new ArtifactEvent("compile".equals(m.group(1)), m.group(2), m.group()));
            }
        } else {
            final Matcher m = NVRTC_ARTIFACT.matcher(report);
            while (m.find()) {
                if ("disabled".equals(m.group(1)))
                    fail("the NVRTC artifact cache is disabled (no DSP persistent cache directory), so CUBIN reuse "
                            + "cannot be witnessed: " + m.group());
                // A disk HIT (group 1 null) creates nothing; its identity is group 3.
                events.add(new ArtifactEvent("store".equals(m.group(1)), m.group(1) != null ? m.group(2) : m.group(3),
                        m.group()));
            }
        }
        return events;
    }

    /** A C-order [ROWS, COLS] FLOAT array of integers in [-7, 7]. */
    private static INDArray integral(int seed) {
        final float[] values = new float[(int) (ROWS * COLS)];
        for (int i = 0; i < values.length; i++) values[i] = ((i * seed + 3) % 15) - 7;
        return Nd4j.createFromArray(values).reshape('c', ROWS, COLS);
    }

    /** x * w + w natively with the platform helpers off, as a C-order array. */
    private static INDArray nativeReference(INDArray x, INDArray w) {
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            return x.mul(w).addi(w).dup('c');
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
    }
}
