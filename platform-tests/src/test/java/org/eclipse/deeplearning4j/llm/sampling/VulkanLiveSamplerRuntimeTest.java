/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.llm.sampling;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.DspPlanCompilation;
import org.eclipse.deeplearning4j.nd4j.backends.VulkanTestDevices;
import org.eclipse.deeplearning4j.nd4j.linalg.rng.PhiloxReference;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TypicalPFilter;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.OpaqueRandomGenerator;

import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Scalar seed/offset content and the context-generator source are distinct runtime ABIs. */
@Tag(TagNames.VULKAN)
class VulkanLiveSamplerRuntimeTest {
    private static NativeOps ops;
    private static final int VOCAB = 17;
    private static final int MIN_NEW = 2;
    private static final long[] STOP_IDS = {0, 4, 16};

    @BeforeAll
    static void requireVulkan() {
        ops = MultiBackendNativeOpsHolder.getInstance().getOpsForDeviceType(DeviceType.VULKAN_GPU);
        assertNotNull(ops, "Requires nd4j-vulkan");
        assertSame(ops, NativeOpsHolder.getInstance().getDeviceNativeOps());
        VulkanTestDevices.Selection device = VulkanTestDevices.select(ops);
        assertNotNull(device, "Requires an actual Vulkan device");
        device.activate();
    }

    @Test
    void positiveInt64SeedAndInt32OffsetShareArtifactAcrossOwnersWithoutAdvancingGenerator() {
        withSavedGenerator(rng -> {
            long root = ops.getRandomGeneratorRootState(rng);
            long node = ops.getRandomGeneratorNodeState(rng);
            Set<String> artifact = null;
            Set<Long> expectedPicks = new LinkedHashSet<>();
            for (long seed : new long[]{1L << 32, (1L << 40) + 97, (1L << 48) + 3}) {
                for (int offset : new int[]{0, 1, 2, 5}) {
                    float[] reference = new float[VOCAB];
                    if (offset < MIN_NEW) for (long stop : STOP_IDS) reference[(int) stop] = Float.NEGATIVE_INFINITY;
                    expectedPicks.add((long) TokenSampleReference.sample(reference, 1.0, 0, 1.0, seed, 0L));
                    Set<String> current = capturedSampler(seed, offset, 1.0, false);
                    if (artifact == null) artifact = current;
                    else assertEquals(artifact, current, "Live scalar VALUES must not enter the shader/cache identity");
                    assertEquals(root, ops.getRandomGeneratorRootState(rng), "STEP_SEED is not a generator root");
                    assertEquals(node, ops.getRandomGeneratorNodeState(rng), "Scalar-only replay must not draw or advance RNG");
                }
            }
            assertTrue(expectedPicks.size() > 1, "Fixture must distinguish changing seeds/offsets from one frozen pick");
        });
    }

    @Test
    void offsetOnlyGreedyCaptureDoesNotNeedGeneratorAndUnmasksStopPolicyAtBoundary() {
        withSavedGenerator(rng -> {
            long root = ops.getRandomGeneratorRootState(rng);
            long node = ops.getRandomGeneratorNodeState(rng);
            Set<String> before = capturedSampler(0, 0, 0.0, true);
            assertEquals(before, capturedSampler(0, 1, 0.0, true));
            assertEquals(before, capturedSampler(0, MIN_NEW, 0.0, true));
            assertEquals(before, capturedSampler(0, MIN_NEW + 7, 0.0, true));
            assertEquals(root, ops.getRandomGeneratorRootState(rng));
            assertEquals(node, ops.getRandomGeneratorNodeState(rng), "GENERATED_OFFSET is an ordinary INT32 scalar");
        });
    }

    @Test
    void contextAndPositiveSeedHaveDistinctArtifactsAndContextUsesTheActualNativeRoot() {
        withSavedGenerator(rng -> {
            long nativeRoot = (1L << 44) + 23;
            ops.setRandomGeneratorStates(rng, nativeRoot, 91);
            Set<String> positive = capturedSampler(nativeRoot, 0, 1.0, false);
            long beforeContext = ops.getRandomGeneratorNodeState(rng);
            Set<String> context = capturedSampler(0, 0, 1.0, false);
            assertNotEquals(positive, context, "A scalar STEP_SEED and GENERATOR must not alias one descriptor ABI");
            assertEquals(nativeRoot, ops.getRandomGeneratorRootState(rng));
            assertNotEquals(beforeContext, ops.getRandomGeneratorNodeState(rng), "Context draws must advance actual native state");
            assertEquals(positive, capturedSampler(nativeRoot + 1, MIN_NEW, 1.0, false),
                    "Returning to positive source must reuse its own canonical artifact");
        });
    }

    @Test
    void liveArgumentsChangeAcrossRetainedCapturedReplaysWithinEachDeclaredSourceClass() {
        withSavedGenerator(rng -> {
            for (boolean scalar : new boolean[]{true, false}) {
                try (SameDiff graph = SameDiff.create(); INDArray input = Nd4j.zeros(DataType.FLOAT, 1, VOCAB)) {
                    SDVariable x = graph.placeHolder("logits", DataType.FLOAT, 1, VOCAB);
                    TokenSample sampler = new TokenSample(graph, x, 1.0, 0, 1.0, scalar ? (1L << 48) + 3 : 0)
                            .withStopTokenSuppression(MIN_NEW, 0, STOP_IDS);
                    sampler.outputVariable().rename("token");
                    graph.setDspAutoCompileEnabled(true);
                    graph.setDspNativeAutoCompileEnabled(true);
                    graph.setDspFallbackToAutoIfTritonUnavailable(false);
                    graph.output(Collections.singletonMap("logits", input), "token");
                    DspHandle handle = graph.dsp();
                    DspPlanCompilation.requireCompiled(handle, "Vulkan live IArgs mutation");
                    DspPlanCompilation.executeUntilLaneExecuted(handle,
                            () -> graph.output(Collections.singletonMap("logits", input), "token").get("token"), "VULKAN");
                    long retainedPlan = handle.getNativePlanHandle().address();
                    Set<String> retainedArtifacts = artifactIds(handle);
                    int previousReplays = handle.totalGraphReplays();
                    for (int frame = 0; frame < 8; ++frame) {
                        long seed = scalar ? (1L << 48) + 3 + 104729L * frame : 0;
                        int offset = frame % 2 == 0 ? 0 : MIN_NEW;
                        sampler.clearIArguments();
                        sampler.addIArgument(0, seed);
                        TokenSample.appendStopTokenSuppression(sampler, 2, MIN_NEW, offset, STOP_IDS);
                        sampler.configureFromArguments();
                        Nd4j.getRandom().setStates((1L << 44) + frame + 23, 91 + frame);
                        long rootBefore = ops.getRandomGeneratorRootState(rng);
                        long nodeBefore = ops.getRandomGeneratorNodeState(rng);
                        long drawSeed = scalar ? seed : contextSeed(rng);
                        float[] logits = new float[VOCAB];
                        if (offset < MIN_NEW) for (long stop : STOP_IDS) logits[(int) stop] = Float.NEGATIVE_INFINITY;
                        long expected = TokenSampleReference.sample(logits, 1.0, 0, 1.0, drawSeed, 0L);
                        INDArray actual = graph.output(Collections.singletonMap("logits", input), "token").get("token");
                        assertEquals(expected, actual.getLong(0), "Live current-owner seed/offset scalar=" + scalar + " frame=" + frame);
                        assertEquals(retainedPlan, graph.dsp().getNativePlanHandle().address(), "Live values cannot replace the plan");
                        assertTrue(handle.totalGraphReplays() > previousReplays,
                                "Changed scalar values must replay the retained capture, not silently re-record it");
                        previousReplays = handle.totalGraphReplays();
                        Set<String> current = artifactIds(handle);
                        assertEquals(retainedArtifacts, current, "Live values share the declared source-class artifact");
                        assertEquals(rootBefore, ops.getRandomGeneratorRootState(rng));
                        if (scalar) assertEquals(nodeBefore, ops.getRandomGeneratorNodeState(rng), "Scalar-only replay cannot advance RNG");
                        else assertNotEquals(nodeBefore, ops.getRandomGeneratorNodeState(rng), "Actual context draws must advance RNG");
                        DspPlanAssertions.assertNoSlotBySlotFallback(graph, "Vulkan live current owner");
                        DspPlanAssertions.assertNoFallbacks(graph, "Vulkan live current owner");
                    }
                    DspPlanAssertions.assertFullyReplaying(graph, "Vulkan live current owner");
                    DspPlanAssertions.assertAllSegmentsCompiledWith(graph, "Vulkan", "Vulkan live current owner");
                }
            }
        });
    }

    @Test
    void filterTailStoresRespectEachInvocationPredicateAndOffsetBoundary() {
        withSavedGenerator(rng -> {
            long root = ops.getRandomGeneratorRootState(rng);
            long node = ops.getRandomGeneratorNodeState(rng);
            for (int offset : new int[]{0, 1, MIN_NEW, MIN_NEW + 1}) {
                for (int vocab : new int[]{17, 31, 33}) {
                    try (SameDiff graph = SameDiff.create(); INDArray input = Nd4j.zeros(DataType.FLOAT, 1, vocab)) {
                        SDVariable x = graph.placeHolder("logits", DataType.FLOAT, 1, vocab);
                        TypicalPFilter filter = new TypicalPFilter(graph, x, 1.0)
                                .withStopTokenSuppression(MIN_NEW, offset, STOP_IDS);
                        filter.outputVariable().rename("filtered");
                        graph.setDspAutoCompileEnabled(true);
                        graph.setDspNativeAutoCompileEnabled(true);
                        graph.setDspFallbackToAutoIfTritonUnavailable(false);
                        graph.output(Collections.singletonMap("logits", input), "filtered");
                        DspHandle handle = graph.dsp();
                        DspPlanCompilation.requireCompiled(handle, "Vulkan per-element guarded filter stores");
                        DspPlanCompilation.executeUntilLaneExecuted(handle,
                                () -> graph.output(Collections.singletonMap("logits", input), "filtered").get("filtered"), "VULKAN");
                        float[] reference = new float[vocab];
                        if (offset < MIN_NEW) for (long stop : STOP_IDS) reference[(int) stop] = Float.NEGATIVE_INFINITY;
                        float[] expected = TokenSampleReference.withNativeMask(reference, DataType.FLOAT);
                        for (int replay = 0; replay < 8; ++replay) {
                            INDArray result = graph.output(Collections.singletonMap("logits", input), "filtered").get("filtered");
                            for (int column = 0; column < vocab; ++column)
                                assertEquals(expected[column], result.getFloat(0, column), 0f,
                                        "Per-element tail predicate replay=" + replay + " column=" + column + " offset=" + offset);
                        }
                        DspPlanAssertions.assertFullyReplaying(graph, "Vulkan per-element filter mask");
                        DspPlanAssertions.assertAllSegmentsCompiledWith(graph, "Vulkan", "Vulkan per-element filter mask");
                        DspPlanAssertions.assertNoSlotBySlotFallback(graph, "Vulkan per-element filter mask");
                        DspPlanAssertions.assertNoFallbacks(graph, "Vulkan per-element filter mask");
                    }
                }
            }
            assertEquals(root, ops.getRandomGeneratorRootState(rng));
            assertEquals(node, ops.getRandomGeneratorNodeState(rng), "Offset-only filters must not consume RNG state");
        });
    }

    private static Set<String> capturedSampler(long seed, int offset, double temperature, boolean uniqueStopMaximum) {
        try (SameDiff graph = SameDiff.create(); INDArray input = Nd4j.zeros(DataType.FLOAT, 1, VOCAB)) {
            float[] logits = new float[VOCAB];
            if (uniqueStopMaximum) {
                logits[0] = 4;
                logits[1] = 2;
                input.putScalar(0, 4);
                input.putScalar(1, 2);
            }
            SDVariable x = graph.placeHolder("logits", DataType.FLOAT, 1, VOCAB);
            double topP = temperature == 0.0 ? 0.0 : 1.0;
            TokenSample sampler = new TokenSample(graph, x, temperature, 0, topP, seed)
                    .withStopTokenSuppression(MIN_NEW, offset, STOP_IDS);
            sampler.outputVariable().rename("token");
            graph.setDspAutoCompileEnabled(true);
            graph.setDspNativeAutoCompileEnabled(true);
            graph.setDspFallbackToAutoIfTritonUnavailable(false);
            graph.output(Collections.singletonMap("logits", input), "token");
            DspHandle handle = graph.dsp();
            DspPlanCompilation.requireCompiled(handle, "Vulkan live sampler scalars");
            OpaqueRandomGenerator actualGenerator = new OpaqueRandomGenerator(Nd4j.getRandom().getStatePointer());
            long[] drawSeed = new long[1];
            Runnable observeNativeState = () -> drawSeed[0] = seed > 0 ? seed : contextSeed(actualGenerator);
            INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle, observeNativeState,
                    () -> graph.output(Collections.singletonMap("logits", input), "token").get("token"), "VULKAN");
            if (offset < MIN_NEW) for (long stop : STOP_IDS) logits[(int) stop] = Float.NEGATIVE_INFINITY;
            long expected = temperature == 0 ? TokenSampleReference.greedy(logits)
                    : TokenSampleReference.sample(logits, temperature, 0, 1.0, drawSeed[0], 0L);
            // The independent reference consumes the same uniform logits.
            // No near-CDF exemption or tolerance can hide a stale step seed.
            assertEquals(expected, actual.getLong(0), "Initial captured seed/offset result");
            for (int replay = 0; replay < 8; ++replay) {
                observeNativeState.run();
                INDArray result = graph.output(Collections.singletonMap("logits", input), "token").get("token");
                expected = temperature == 0 ? TokenSampleReference.greedy(logits)
                        : TokenSampleReference.sample(logits, temperature, 0, 1.0, drawSeed[0], 0L);
                assertEquals(expected, result.getLong(0), "Captured replay " + replay + " seed=" + seed + " offset=" + offset);
            }
            DspPlanAssertions.assertFullyReplaying(graph, "Vulkan sampler runtime");
            DspPlanAssertions.assertAllSegmentsCompiledWith(graph, "Vulkan", "Vulkan sampler runtime");
            DspPlanAssertions.assertNoSlotBySlotFallback(graph, "Vulkan sampler runtime");
            DspPlanAssertions.assertNoFallbacks(graph, "Vulkan sampler runtime");
            return artifactIds(handle);
        }
    }

    private static Set<String> artifactIds(DspHandle handle) {
        Set<String> artifacts = new LinkedHashSet<>();
        Pattern pattern = Pattern.compile("artifact=(vulkan-program:[0-9a-f]{64})");
        for (int segment = 0; segment < handle.numSegments(); ++segment) {
            Matcher match = pattern.matcher(handle.segmentCompilationAudit(segment));
            while (match.find()) artifacts.add(match.group(1));
        }
        assertFalse(artifacts.isEmpty(), "Actual compiled sampler must expose its successful artifact identity");
        return artifacts;
    }

    // Independent native RNG oracle, using the existing Philox reference.
    // relativeLong(0) is a DRAW from current root/node, not the root state itself.
    private static long contextSeed(OpaqueRandomGenerator generator) {
        int[] words = PhiloxReference.block(ops.getRandomGeneratorRootState(generator),
                ops.getRandomGeneratorNodeState(generator), 0);
        long bits = ((long) words[1] << 32) | (words[0] & 0xffffffffL);
        long nonnegative = bits >= 0 ? bits : Long.remainderUnsigned(bits, Long.MAX_VALUE);
        return nonnegative == 0 ? 1 : nonnegative;
    }

    private static void withSavedGenerator(GeneratorCheck check) {
        boolean previous = InferenceSession.isDynamicShapePlanEnabled();
        assertNotNull(Nd4j.getRandom().getStatePointer(), "Requires the actual native generator, never a dummy");
        OpaqueRandomGenerator rng = new OpaqueRandomGenerator(Nd4j.getRandom().getStatePointer());
        long root = ops.getRandomGeneratorRootState(rng);
        long node = ops.getRandomGeneratorNodeState(rng);
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            check.run(rng);
        } finally {
            ops.setRandomGeneratorStates(rng, root, node);
            InferenceSession.setDynamicShapePlanEnabled(previous);
        }
    }

    private interface GeneratorCheck {
        void run(OpaqueRandomGenerator generator);
    }
}
