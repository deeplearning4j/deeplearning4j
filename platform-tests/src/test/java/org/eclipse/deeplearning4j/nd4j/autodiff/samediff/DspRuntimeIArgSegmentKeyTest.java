/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0194 segment-key identity: a runtime-class IArg (token_sample's STEP_SEED and GENERATED_OFFSET,
 * RowDispatchRuntimeState.cpp canonicalizeLiveArguments) is a value of the kernel interface, never part
 * of a compiled artifact's identity. The inner binding check (MlirCpuGraphBackend matchesLiveBinding)
 * already canonicalizes it; the plan's segment key (computeSegmentShapeKey) must agree, or every new
 * seed / decode offset drifts the key and recompiles the segment on a DIRECT_COMPILED lane.
 *
 * <p>One compile per plan: after the first lane-executed call, invocations that change only the IArg
 * values must record no binding-cache MISS, no RECOMPILE_TRIGGERED and no shape-key change, and must
 * still sample exactly what eager execution samples for the same values.
 */
@Tag("cpu")
@Tag("dsp")
class DspRuntimeIArgSegmentKeyTest {
    private static final int VOCAB = 17;
    private static final int MIN_NEW = 2;
    private static final long[] STOP_IDS = {0, 4, 16};
    // Positive seeds keep the STEP_SEED source class; the offsets cross the MIN_NEW boundary, so the
    // stop-id suppression switches on and off while the canonical class (offset 0) stays the same.
    // STEP_SEED is staged as the seed's two UINT32 words, lo then hi (RowDispatchRuntimeState.cpp scalarBytes):
    // Long.MAX_VALUE (hi 0x7fffffff, lo 0xffffffff), 2^32 - 1 (lo 0xffffffff, hi 0), 2^31 (lo's top bit) and
    // 2^32 (lo 0, hi 1) set the split's edge bits. A seed <= 0 is the CONTEXT_ROOT class, another artifact, so it
    // is not in this one-artifact loop (RandomFamilyRawBitParityTest carries those cells).
    private static final long[] SEEDS = {(1L << 32) + 7, (1L << 40) + 97, (1L << 48) + 3, 104729L,
            Long.MAX_VALUE, (1L << 32) - 1, 1L << 31, 1L << 32};
    private static final int[] OFFSETS = {0, MIN_NEW, MIN_NEW + 3};
    // MlirCpuGraphBackend.cpp compileSegment's CompiledBindings miss (lane-specific; ArtifactCacheWitness.h
    // ARTIFACT_CACHE, a DSP_DIAG(JIT) event).
    private static final Pattern BINDING_MISS =
            Pattern.compile("ARTIFACT_CACHE engine=cpu_mlir seg\\[\\d+-\\d+\\] MISS tier=memory");
    // NativeDynamicShapePlan_segments.cpp: DSP_SEG_EVENT(RECOMPILE_TRIGGERED) and the needs-compile reason
    // (lane-neutral).
    private static final String RECOMPILE = "RECOMPILE_TRIGGERED";
    private static final String KEY_CHANGED = "shape-key-changed";

    /**
     * Every GraphBackendArtifactKind::DIRECT_COMPILED lane: the LaneUnderTest that answers whether this artifact
     * carries it, and the GraphBackend name the plan's priority and segment pins select it by.
     */
    static Stream<Arguments> directCompiledLanes() {
        return Stream.of(
                Arguments.of(LaneUnderTest.CPU_MLIR, "MLIR CPU JIT"),
                Arguments.of(LaneUnderTest.OPENVINO, "OpenVINO"),
                Arguments.of(LaneUnderTest.ONEDNN_GRAPH, "OneDNN Graph"),
                Arguments.of(LaneUnderTest.TRITON, "Triton CPU"),
                Arguments.of(LaneUnderTest.ARM_ACL, "ARM ACL"),
                Arguments.of(LaneUnderTest.ANDROID_NNAPI, "Android NNAPI"),
                Arguments.of(LaneUnderTest.MLX, "MLX Apple Silicon"));
    }

    private static INDArray logits() {
        return Nd4j.linspace(-1.5, 2.5, VOCAB, DataType.FLOAT).reshape(1, VOCAB);
    }

    private static TokenSample sampler(SameDiff sd, long seed, int offset) {
        SDVariable x = sd.placeHolder("logits", DataType.FLOAT, 1, VOCAB);
        TokenSample op = new TokenSample(sd, x, 1.0, 0, 1.0, seed).withStopTokenSuppression(MIN_NEW, offset, STOP_IDS);
        op.outputVariable().rename("token");
        return op;
    }

    /** The live op's IArgs, rewritten in place: [topK, seed, minNew, offset, stopCount, stopIds...]. */
    private static void rebind(TokenSample op, long seed, int offset) {
        op.clearIArguments();
        op.addIArgument(0, seed);
        TokenSample.appendStopTokenSuppression(op, 2, MIN_NEW, offset, STOP_IDS);
        op.configureFromArguments();
    }

    private static long eager(INDArray input, long seed, int offset) {
        boolean previous = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff reference = SameDiff.create()) {
            sampler(reference, seed, offset);
            return reference.output(Collections.singletonMap("logits", input.dup()), "token").get("token").getLong(0);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previous);
        }
    }

    private static int occurrences(String text, String needle) {
        int count = 0;
        for (int at = text.indexOf(needle); at >= 0; at = text.indexOf(needle, at + needle.length())) count++;
        return count;
    }

    private static int occurrences(String text, Pattern pattern) {
        int count = 0;
        for (Matcher m = pattern.matcher(text); m.find(); ) count++;
        return count;
    }

    @ParameterizedTest(name = "{1}")
    @MethodSource("directCompiledLanes")
    void liveSeedAndOffsetValuesReuseTheOneCompiledArtifact(LaneUnderTest underTest, String lane) {
        if ("Triton CPU".equals(lane)) {
            assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.NATIVE_CPU,
                    "Triton CPU is only a candidate on CPU artifacts (CUDA uses Triton GPU)");
        }
        underTest.requireRunnable();
        boolean previous = InferenceSession.isDynamicShapePlanEnabled();
        int previousLevel = Nd4j.getNativeOps().dspDiagGetLevel();
        InferenceSession.setDynamicShapePlanEnabled(true);
        // The scope restores both the category mask and the level captured here when it closes.
        try (DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.EXECUTE | DspDiagnostics.JIT);
             SameDiff sd = SameDiff.create()) {
            DspDiagnostics.setLevel(Math.max(previousLevel, DspDiagnostics.LEVEL_DETAILED));
            INDArray input = logits();
            TokenSample op = sampler(sd, SEEDS[0], OFFSETS[0]);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> feeds = Collections.singletonMap("logits", input);
            sd.output(feeds, "token");
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, lane + " runtime-IArg warmup");
            // LaneUnderTest.selectForPlan's order: an explicit-only backend (MLIR CPU JIT) becomes one of the
            // plan's candidates only once the priority names it (getPlanAvailableBackends lists the candidates),
            // so the priority is set first and an available lane the plan still does not list is a failure.
            handle.setBackendPriority(lane);
            assertTrue(handle.availableBackends().contains(lane),
                    lane + " is available on this artifact but is not a candidate of the plan: " + handle.availableBackends());
            assertTrue(handle.numSegments() > 0, "the sampler must form a segment");
            for (int s = 0; s < handle.numSegments(); s++) {
                try {
                    BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, lane);
                } catch (IllegalStateException declined) {
                    // A typed admission decline is routing, not this witness's subject: the lane never compiles
                    // the sampler, so there is no artifact whose identity a runtime IArg could disturb.
                    assumeTrue(false, lane + " declines the sampler segment " + s + ": " + declined.getMessage());
                }
                handle.invalidateSegmentCache(s);
            }
            long first = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(feeds, "token").get("token").getLong(0), lane + " first compile");
            assertEquals(eager(input, SEEDS[0], OFFSETS[0]), first, lane + ": the compiled pick at the construction seed");

            // From here on only IArg VALUES change, all within the STEP_SEED class: the one artifact
            // compiled above must serve every invocation.
            Nd4j.getNativeOps().dspDiagClear();
            Set<Long> picks = new LinkedHashSet<>();
            for (long seed : SEEDS) {
                for (int offset : OFFSETS) {
                    rebind(op, seed, offset);
                    long expected = eager(input, seed, offset);
                    picks.add(expected);
                    long actual = sd.output(feeds, "token").get("token").getLong(0);
                    String context = lane + " seed=" + seed + " offset=" + offset;
                    assertEquals(expected, actual, context + ": DSP pick differs from eager");
                    for (int s = 0; s < handle.numSegments(); s++) {
                        assertTrue(handle.segmentCompiledBackend(s).contains(lane),
                                context + ": segment " + s + " left the lane: " + handle.segmentCompiledBackend(s));
                    }
                }
            }
            assertTrue(picks.size() > 1, "the fixture must distinguish changing seeds/offsets from one frozen pick");

            String events = handle.nativeJsonReport();
            assertNotNull(events, "the native diagnostics report is null");
            assertEquals(0, occurrences(events, BINDING_MISS),
                    lane + ": a runtime IArg value recompiled the segment (binding cache MISS). Events:\n" + events);
            assertEquals(0, occurrences(events, RECOMPILE),
                    lane + ": a runtime IArg value drifted the segment key (RECOMPILE_TRIGGERED). Events:\n" + events);
            assertEquals(0, occurrences(events, KEY_CHANGED),
                    lane + ": a runtime IArg value changed the segment key. Events:\n" + events);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previous);
        }
    }
}
