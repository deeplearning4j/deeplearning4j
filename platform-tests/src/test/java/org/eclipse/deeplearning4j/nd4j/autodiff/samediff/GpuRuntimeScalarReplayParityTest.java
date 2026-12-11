/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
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
import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** Live seed/offset values must cross the production Java/native argument channel on a retained captured plan. */
@Tag("dsp")
class GpuRuntimeScalarReplayParityTest {
    private static final long ROOT = 1701, NODE = 8123;
    private static final Pattern BINDING = Pattern.compile(
            "GPU_RUNTIME_ARTIFACT: engine=(\\S+) module=(0x[0-9a-fA-F]+) scalarOwner=(0x[0-9a-fA-F]+) segment=(0x[0-9a-fA-F]+)");

    static Stream<Arguments> sources() {
        return Stream.of("NVRTC", "PTX Template", "Triton GPU").flatMap(backend ->
                Stream.of(DataType.FLOAT, DataType.DOUBLE).flatMap(dtype ->
                        Stream.of(true, false).map(seeded -> Arguments.of(backend, dtype, seeded))));
    }

    static Stream<Arguments> sharedSources() {
        return Stream.of(DataType.FLOAT, DataType.DOUBLE).flatMap(dtype ->
                Stream.of(true, false).map(seeded -> Arguments.of(dtype, seeded)));
    }

    private static long seed(boolean seeded, int frame, int owner) {
        // The high bits are significant: neither a FLOAT nor a generator-root
        // substitution can satisfy the seeded native oracle.
        return seeded ? (1L << 53) + 17 + 104729L * (frame + 7L * owner) : 0;
    }

    private static void arguments(TokenSample op, long seed, int offset) {
        op.clearIArguments();
        op.addIArgument(0, seed);  // topK=0, native per-call seed
        TokenSample.appendStopTokenSuppression(op, 2, 2, offset, new long[]{7});
        op.configureFromArguments();
    }

    private static TokenSample graph(SameDiff sd, DataType dtype, boolean seeded, int owner) {
        SDVariable logits = sd.placeHolder("logits", dtype, 4, 8);
        TokenSample op = new TokenSample(sd, logits.mul(1.0), 1.0, 0, 1.0, seed(seeded, 0, owner));
        arguments(op, seed(seeded, 0, owner), 0);
        op.outputVariable().rename("sample");
        sd.setOutputs("sample");
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        return op;
    }

    private static void select(DspHandle handle, String backend, String context) {
        assertTrue(handle.isCompiled(), context + ": native plan must exist");
        handle.setBackendPriority(backend);
        assertTrue(handle.availableBackends().contains("\"" + backend + "\""),
                context + ": missing requested CUDA backend candidate: " + handle.availableBackends());
        assertTrue(handle.numSegments() > 0, context + ": no segments");
        for (int s = 0; s < handle.numSegments(); ++s) {
            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, backend);
            handle.invalidateSegmentCache(s);
        }
    }

    private static int replays(DspHandle handle, String backend) {
        int total = 0;
        for (int s = 0; s < handle.numSegments(); ++s) {
            assertFalse(handle.isSegmentCaptureFailed(s), "capture failure for " + s);
            if (backend.equals(handle.segmentCompiledBackend(s))) total += handle.segmentReplayCount(s);
        }
        return total;
    }

    private static void warm(SameDiff sd, Map<String, INDArray> feed, String backend) {
        sd.outputSingle(feed, "sample");
        DspHandle handle = sd.dsp();
        select(handle, backend, "warm");
        DspPlanCompilation.executeUntilLaneExecuted(handle, () -> sd.outputSingle(feed, "sample"), "warm");
        for (int frame = 0; frame < 48 && replays(handle, backend) < 2; ++frame)
            sd.outputSingle(feed, "sample");
        assertTrue(replays(handle, backend) >= 2, "direct execution is not graph replay proof");
    }

    private static void assertFrame(SameDiff sd, TokenSample sampler, Map<String, INDArray> feed,
                                    String backend, boolean seeded, int frame, int owner) {
        DspHandle handle = sd.dsp();
        long plan = handle.getNativePlanHandle().address();
        int before = replays(handle, backend);
        long stepSeed = seed(seeded, frame, owner);
        int offset = frame % 2 == 0 ? 0 : 2;
        arguments(sampler, stepSeed, offset);
        // Direct custom-op execution is the native oracle. The target graph
        // stays enabled and captured; no target eager execution is permitted.
        Nd4j.getRandom().setStates(ROOT + owner, NODE + frame);
        TokenSample nativeOp = new TokenSample(feed.get("logits"), 1.0, 0, 1.0, stepSeed);
        arguments(nativeOp, stepSeed, offset);
        try (INDArray expected = Nd4j.exec(nativeOp)[0]) {
            long expectedRoot = Nd4j.getRandom().rootState();
            long expectedNode = Nd4j.getRandom().nodeState();
            Nd4j.getRandom().setStates(ROOT + owner, NODE + frame);
            INDArray actual = sd.outputSingle(feed, "sample");
            assertEquals(plan, sd.dsp().getNativePlanHandle().address(), "runtime values must not replace the plan");
            assertTrue(replays(sd.dsp(), backend) > before, "changed live values must execute the retained graph");
            assertEquals(DataType.INT64, actual.dataType());
            assertArrayEquals(expected.toLongVector(), actual.toLongVector(), "native token equality, frame=" + frame);
            assertEquals(expectedRoot, Nd4j.getRandom().rootState(), "root advancement");
            assertEquals(expectedNode, Nd4j.getRandom().nodeState(), "node advancement");
            if (seeded) {
                assertEquals(ROOT + owner, expectedRoot, "scalar-only sampling cannot mutate the generator");
                assertEquals(NODE + frame, expectedNode, "scalar-only sampling cannot advance the generator");
            }
        }
    }

    private static void requireTypedPhases(String engine, DataType dtype) {
        String storage = dtype == DataType.DOUBLE ? "F64" : "F32";
        String report = Nd4j.getNativeOps().kernelSpecObservedCoverageReport();
        boolean generated = false, completed = false;
        for (String line : report.split("\\R")) {
            if (!line.startsWith("COVERAGE_OBSERVED " + engine + " ")) continue;
            String[] fields = line.split(" ");
            if (fields.length != 13 || !fields[2].equals("declarable/token_sample")
                    || !fields[3].equals(storage) || !fields[4].equals("token_sample")
                    || !fields[9].equals(storage) || !fields[10].equals("I64")
                    || fields[11].equals("UNKNOWN")) continue;
            generated |= fields[5].equals("1");
            completed |= fields[6].equals("1") && fields[7].equals("1") && !fields[12].equals("NONE");
        }
        assertTrue(generated, "actual central source generation is required for " + engine + "/" + storage);
        assertTrue(completed, "same exact typed artifact needs successful compiler and completion receipts");
    }

    private static void requireIndependentBindings(String report, String engine, boolean requireSharedModule) {
        Map<String, Map<String, Set<String>>> ownersByModule = new HashMap<>();
        Set<String> owners = new HashSet<>();
        Matcher matches = BINDING.matcher(report);
        while (matches.find()) {
            if (!matches.group(1).equals(engine)) continue;
            owners.add(matches.group(3));
            ownersByModule.computeIfAbsent(matches.group(2), ignored -> new HashMap<>())
                    .computeIfAbsent(matches.group(4), ignored -> new HashSet<>()).add(matches.group(3));
        }
        assertTrue(owners.size() >= 2, "the two plans require distinct scalar storage owners");
        if (requireSharedModule)
            assertTrue(ownersByModule.values().stream().anyMatch(segments -> segments.size() >= 2
                            && segments.values().stream().flatMap(Set::stream).distinct().count() >= 2),
                    "Triton must prove two scalar owners sharing an actual loaded CUmodule, not merely equal source");
    }

    @ParameterizedTest(name = "Triton/{0}/seeded={1}/shared-module-concurrent")
    @MethodSource("sharedSources")
    void sharedCodeModuleKeepsConcurrentScalarOwnersIsolated(DataType dtype, boolean seeded) throws Exception {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "requires nd4j-cuda-12.9");
        Environment env = Nd4j.getEnvironment();
        boolean helpers = env.helpersAllowed();
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        env.allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(true);
        ExecutorService workers = Executors.newFixedThreadPool(2);
        CyclicBarrier bothLive = new CyclicBarrier(2);
        try (DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(DspDiagnostics.COMPILE | DspDiagnostics.JIT)) {
            DspDiagnostics.clear();
            Future<Long> first = workers.submit(() -> concurrentOwner(dtype, seeded, 0, bothLive));
            Future<Long> peer = workers.submit(() -> concurrentOwner(dtype, seeded, 1, bothLive));
            assertNotEquals(first.get(180, TimeUnit.SECONDS), peer.get(180, TimeUnit.SECONDS));
            requireIndependentBindings(DspDiagnostics.getJsonReport(), "triton", true);
            requireTypedPhases("triton", dtype);
        } finally {
            workers.shutdownNow();
            try {
                assertTrue(workers.awaitTermination(90, TimeUnit.SECONDS), "both plan owners must retire before restoring globals");
            } finally {
                env.allowHelpers(helpers);
                InferenceSession.setDynamicShapePlanEnabled(dsp);
            }
        }
    }

    private static long concurrentOwner(DataType dtype, boolean seeded, int owner, CyclicBarrier bothLive)
            throws Exception {
        boolean previous = InferenceSession.isDynamicShapePlanEnabled();
        long root = Nd4j.getRandom().rootState(), node = Nd4j.getRandom().nodeState();
        try (SameDiff sd = SameDiff.create(); INDArray logits = Nd4j.create(dtype, 4, 8)) {
            for (int row = 0; row < 4; ++row)
                for (int col = 0; col < 8; ++col) logits.putScalar(new long[]{row, col}, (col - 3) * 0.5);
            InferenceSession.setDynamicShapePlanEnabled(true);
            TokenSample op = graph(sd, dtype, seeded, owner);
            Map<String, INDArray> feeds = new HashMap<>();
            feeds.put("logits", logits);
            warm(sd, feeds, "Triton GPU");
            long plan = sd.dsp().getNativePlanHandle().address();
            bothLive.await(90, TimeUnit.SECONDS);
            for (int frame = 0; frame < 8; ++frame) {
                bothLive.await(30, TimeUnit.SECONDS);
                assertFrame(sd, op, feeds, "Triton GPU", seeded, frame, owner);
            }
            bothLive.await(30, TimeUnit.SECONDS);  // neither owner retires while its peer is still replaying
            return plan;
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previous);
            Nd4j.getRandom().setStates(root, node);
        }
    }

    @ParameterizedTest(name = "{0}/{1}/seeded={2}/live-scalars")
    @MethodSource("sources")
    void liveValuesRefreshOnEveryCapturedReplay(String backend, DataType dtype, boolean seeded) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "requires nd4j-cuda-12.9");
        Environment env = Nd4j.getEnvironment();
        boolean helpers = env.helpersAllowed();
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        long root = Nd4j.getRandom().rootState(), node = Nd4j.getRandom().nodeState();
        String engine = backend.equals("PTX Template") ? "ptx" : backend.equals("NVRTC") ? "nvrtc" : "triton";
        double[] data = new double[32];
        for (int i = 0; i < data.length; ++i) data[i] = (i % 8 - 3) * 0.5;
        try (INDArray raw = Nd4j.create(data, new long[]{4, 8});
             INDArray logits = Nd4j.create(dtype, 4, 8);
             SameDiff first = SameDiff.create(); SameDiff peer = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(DspDiagnostics.COMPILE | DspDiagnostics.JIT)) {
            logits.assign(raw);
            env.allowHelpers(false);
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            TokenSample sampler = graph(first, dtype, seeded, 0);
            TokenSample peerSampler = graph(peer, dtype, seeded, 1);
            Map<String, INDArray> feed = new HashMap<>();
            feed.put("logits", logits);
            warm(first, feed, backend);
            warm(peer, feed, backend);
            assertNotEquals(first.dsp().getNativePlanHandle().address(), peer.dsp().getNativePlanHandle().address());
            for (int frame = 0; frame < 8; ++frame) {
                assertFrame(first, sampler, feed, backend, seeded, frame, 0);
                assertFrame(peer, peerSampler, feed, backend, seeded, frame + 1, 1);
            }
            requireIndependentBindings(DspDiagnostics.getJsonReport(), engine, backend.equals("Triton GPU"));
            requireTypedPhases(engine, dtype);
        } finally {
            env.allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
            Nd4j.getRandom().setStates(root, node);
        }
    }
}
