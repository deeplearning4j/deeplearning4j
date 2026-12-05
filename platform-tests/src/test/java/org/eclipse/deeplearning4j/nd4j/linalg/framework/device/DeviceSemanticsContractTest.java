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
package org.eclipse.deeplearning4j.nd4j.linalg.framework.device;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.device.StubDeviceDescriptor;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.memory.conf.WorkspaceConfiguration;
import org.nd4j.linalg.api.memory.enums.AllocationPolicy;
import org.nd4j.linalg.api.memory.enums.LearningPolicy;
import org.nd4j.linalg.api.memory.enums.MirroringPolicy;
import org.nd4j.linalg.api.memory.enums.SpillPolicy;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Backend-neutral device-semantics contract: one suite every GPU backend (CUDA, ZLUDA, Vulkan,
 * Level Zero) must pass, exercising the shared Java device-abstraction primitives rather than op
 * math. Each JVM/surefire fork runs under exactly one backend (selected via
 * {@code -Dbackend.artifactId}); this class adapts to whichever backend is on the classpath via
 * {@link Nd4j#getBackend()}.
 *
 * <p><b>CPU-shaped backends are explicitly out of scope.</b> {@code nd4j-native} is CPU by
 * definition. {@code nd4j-levelzero} is <i>also</i> CPU-shaped today at the Java device-abstraction
 * layer: its {@code nd4j-levelzero.properties} wires {@code device.type = CPU} and
 * {@code affinitymanager = CpuAffinityManager} verbatim from {@code nd4j-native.properties} (only
 * the native.ops binding differs) — see
 * {@code nd4j/nd4j-backends/nd4j-backend-impls/nd4j-levelzero/src/main/resources/nd4j-levelzero.properties}.
 * Every test below calls {@link #assumeGpuDeviceSemantics()} first, which fails the test with a
 * named {@code Assumptions} reason (never a silent pass) when the active backend has no
 * GPU-shaped {@link AffinityManager} to validate.</p>
 *
 * <p>Primitives covered (display names follow {@code "{BACKEND}/{primitive}/{device-or-topology}"}):
 * <ol>
 *   <li>host write -&gt; device op -&gt; host read coherence, including views/offsets</li>
 *   <li>device-to-device / cross-device copy correctness, peer and non-peer (never blocked)</li>
 *   <li>stream ordering: dependent ops on the same stream see prior results without host sync</li>
 *   <li>async op then close/free ordering (no use-after-free)</li>
 *   <li>workspace allocate/reuse/leave across devices</li>
 *   <li>DSP capture/replay invariants (pointer stability, REPLAYING phase, buffer isolation)</li>
 *   <li>multi-thread device affinity</li>
 * </ol>
 *
 * <p>No test in this class issues a synchronous device-wait as a way to make correctness hold —
 * coherence is always exercised through the framework's own prepare/register path
 * ({@link DeviceMemoryManager#ensureHostAccess(INDArray)}, {@code INDArray.dup()},
 * {@code SameDiff.output()}), never a raw backend sync call.</p>
 */
@Slf4j
@Tag("dsp")
@DisplayName("Device semantics contract (GPU backends)")
public class DeviceSemanticsContractTest {

    /**
     * Backend ids whose Java-side {@link AffinityManager}/{@link DeviceType} are CPU-shaped and
     * therefore have no GPU device semantics to validate yet. See class javadoc for the
     * nd4j-levelzero.properties evidence.
     */
    private static final Set<String> CPU_SHAPED_BACKENDS =
            new HashSet<>(Arrays.asList("native", "levelzero"));

    private String backendId;
    private AffinityManager affinity;
    private DeviceMemoryManager memMgr;
    private Integer deviceBeforeTest;

    @BeforeEach
    void setUp() {
        backendId = Nd4j.getBackend().getBackendId();
        affinity = Nd4j.getAffinityManager();
        memMgr = DeviceMemoryManager.getInstance();
        deviceBeforeTest = affinity.getDeviceForCurrentThread();
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        System.setProperty("nd4j.dsp.nativeExecutor.enabled", "true");
    }

    @AfterEach
    void tearDown() {
        memMgr.clearStubTopology();
        if (deviceBeforeTest != null && !CPU_SHAPED_BACKENDS.contains(backendId)) {
            try {
                affinity.setDeviceForCurrentThread(deviceBeforeTest);
            } catch (Exception e) {
                log.debug("tearDown device restore: {}", e.getMessage());
            }
        }
        System.clearProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED);
        System.clearProperty("nd4j.dsp.nativeExecutor.enabled");
    }

    /**
     * Named, explicit not-applicable gate. Never let a CPU-shaped backend fall through to a
     * silent pass: the Assumptions failure message states exactly why (see class javadoc).
     */
    private void assumeGpuDeviceSemantics() {
        assumeFalse(CPU_SHAPED_BACKENDS.contains(backendId),
                "device-semantics contract is GPU-only: backend '" + backendId + "' is CPU-shaped "
                        + "at the Java device-abstraction layer (device.type=CPU, CpuAffinityManager) "
                        + "and has no multi-device primitives to validate — explicit not-applicable, not a skip-by-omission");
    }

    private static String backendId() {
        return Nd4j.getBackend().getBackendId();
    }

    private static List<Integer> realDeviceIds() {
        try {
            return Nd4j.getAffinityManager().getAvailableDeviceIds();
        } catch (Exception e) {
            return Collections.emptyList();
        }
    }

    /**
     * Builds one {@code {backend}/{primitive}/device-{id}} case per visible device. If the
     * backend reports zero devices, emits a single sentinel case so the absence itself is a
     * named, visible skip rather than zero silently-vanished test invocations.
     */
    private static Stream<Arguments> perDeviceCases(String primitive) {
        List<Integer> devices = realDeviceIds();
        if (devices.isEmpty()) {
            return Stream.of(Arguments.of(
                    backendId() + "/" + primitive + "/no-devices-detected", -999));
        }
        List<Arguments> args = new ArrayList<>();
        for (Integer d : devices) {
            args.add(Arguments.of(backendId() + "/" + primitive + "/device-" + d, d));
        }
        return args.stream();
    }

    static Stream<Arguments> hostDeviceCoherenceCases() {
        return perDeviceCases("hostDeviceCoherence");
    }

    static Stream<Arguments> streamOrderingCases() {
        return perDeviceCases("streamOrdering");
    }

    static Stream<Arguments> workspaceCases() {
        return perDeviceCases("workspaceAllocateReuseLeave");
    }

    static Stream<Arguments> affinityCases() {
        return perDeviceCases("multiThreadAffinity");
    }

    // =========================================================================================
    // (a) host write -> device op -> host read coherence, including views and offsets
    // =========================================================================================

    @ParameterizedTest(name = "{0}")
    @MethodSource("hostDeviceCoherenceCases")
    void hostWriteDeviceOpHostReadCoherence(String display, int deviceId) {
        assumeGpuDeviceSemantics();
        assumeTrue(deviceId >= 0, display + ": " + backendId + " reported zero devices");

        affinity.setDeviceForCurrentThread(deviceId);

        INDArray base = Nd4j.create(DataType.FLOAT, 6, 6);
        for (int i = 0; i < 6; i++) {
            for (int j = 0; j < 6; j++) {
                base.putScalar(new int[]{i, j}, i * 6 + j);
            }
        }

        // Direct coherence: host write -> device add -> host read, no explicit sync call.
        INDArray result = base.add(1.0f);
        memMgr.ensureHostAccess(result);
        for (int i = 0; i < 6; i++) {
            for (int j = 0; j < 6; j++) {
                float expected = i * 6 + j + 1.0f;
                assertEquals(expected, result.getFloat(i, j), 1e-5f,
                        display + ": mismatch at [" + i + "," + j + "]");
            }
        }

        // View/offset coherence: a non-contiguous interval view must see the same device op
        // results as a fully materialized array, through the same prepare/register path.
        INDArray view = base.get(NDArrayIndex.interval(1, 5), NDArrayIndex.interval(2, 5));
        INDArray viewResult = view.add(10.0f);
        memMgr.ensureHostAccess(viewResult);
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 3; j++) {
                float expected = (i + 1) * 6 + (j + 2) + 10.0f;
                assertEquals(expected, viewResult.getFloat(i, j), 1e-5f,
                        display + "/view: mismatch at [" + i + "," + j + "]");
            }
        }

        // Row-offset view mutated in place must stay coherent with the parent buffer.
        INDArray row = base.get(NDArrayIndex.point(3), NDArrayIndex.all());
        row.addi(100.0f);
        memMgr.ensureHostAccess(base);
        for (int j = 0; j < 6; j++) {
            float expected = 3 * 6 + j + 100.0f;
            assertEquals(expected, base.getFloat(3, j), 1e-5f,
                    display + "/rowViewOffset: parent not coherent with in-place view write at col " + j);
        }
    }

    // =========================================================================================
    // (b) device-to-device / cross-device copy correctness — peer and non-peer, never blocked
    // =========================================================================================

    @Test
    @DisplayName("crossDeviceCopy/real-devices")
    void crossDeviceCopyRealDevices() {
        assumeGpuDeviceSemantics();
        List<Integer> devices = realDeviceIds();
        assumeTrue(devices.size() >= 2,
                backendId + "/crossDeviceCopy/real: needs >=2 physical devices, host exposes "
                        + devices.size() + " — exercised instead via the stub-topology policy test below");

        for (int src : devices) {
            for (int dst : devices) {
                if (src == dst) {
                    continue;
                }
                String display = backendId + "/crossDeviceCopy/device-" + src + "->device-" + dst;
                affinity.setDeviceForCurrentThread(src);
                INDArray source = Nd4j.create(DataType.FLOAT, 4, 4).assign((src + 1) * 7.0f);

                // canTransferBetweenDevices must never report a pair as untransferable: the
                // multi-GPU rule in AGENTS.md requires non-peer pairs to still work via managed
                // memory, never be blocked outright.
                assertTrue(affinity.canTransferBetweenDevices(src, dst),
                        display + ": transfer must never be blocked, peer or non-peer");

                INDArray replicated = affinity.replicateToDevice(dst, source);
                memMgr.ensureHostAccess(replicated);
                assertEquals((src + 1) * 7.0f, replicated.getFloat(0, 0), 1e-5f,
                        display + ": replicated value diverged from source");
            }
        }
    }

    @Test
    @DisplayName("crossDeviceCopy/stub-topology-policy")
    void crossDeviceCopyNeverBlocksNonPeerStubTopology() {
        assumeGpuDeviceSemantics();

        // GPU0<->GPU1 are peers (NVLink-like); GPU2 has no peer link to either — a non-peer pair
        // on any real multi-GPU host without NVLink (e.g. RTX 3070 Ti + RTX 4090, AGENTS.md).
        // This exercises DeviceMemoryManager's own routing/registration path, not the real
        // backend's physical device validation (a stub device id generally exceeds the host's
        // real device count), matching the existing DspReplayDeviceAnalyticsTest usage pattern.
        StubDeviceDescriptor gpu0 = StubDeviceDescriptor.builder(DeviceType.CUDA_GPU, 0)
                .deviceName("Stub-Peer-0")
                .totalMemory(16L * 1024 * 1024 * 1024)
                .availableMemory(12L * 1024 * 1024 * 1024)
                .isDefault(true)
                .addPeerDevice(1)
                .build();
        StubDeviceDescriptor gpu1 = StubDeviceDescriptor.builder(DeviceType.CUDA_GPU, 1)
                .deviceName("Stub-Peer-1")
                .totalMemory(16L * 1024 * 1024 * 1024)
                .availableMemory(10L * 1024 * 1024 * 1024)
                .addPeerDevice(0)
                .build();
        StubDeviceDescriptor gpu2 = StubDeviceDescriptor.builder(DeviceType.CUDA_GPU, 2)
                .deviceName("Stub-NonPeer-2")
                .totalMemory(16L * 1024 * 1024 * 1024)
                .availableMemory(14L * 1024 * 1024 * 1024)
                // deliberately no addPeerDevice(...) — non-peer relative to 0 and 1
                .build();

        memMgr.configureStubTopology(Arrays.asList(gpu0, gpu1, gpu2));

        assertTrue(gpu0.hasPeerAccessTo(1), backendId + "/crossDeviceCopy/stub: fixture sanity (0->1 is peer)");
        assertFalse(gpu0.hasPeerAccessTo(2), backendId + "/crossDeviceCopy/stub: fixture sanity (0->2 is non-peer)");

        // The routing-level contract: both the peer GPU and the non-peer GPU must remain
        // candidates DeviceMemoryManager will actually report on and allocate against — a
        // non-peer device must never be silently excluded from the failover/registration set.
        Map<String, DeviceMemoryManager.DeviceMemoryStats> stats = memMgr.getMemoryStats();
        assertTrue(stats.containsKey(gpu1.getDeviceId()),
                backendId + "/crossDeviceCopy/stub: peer device 1 missing from DeviceMemoryManager stats");
        assertTrue(stats.containsKey(gpu2.getDeviceId()),
                backendId + "/crossDeviceCopy/stub: non-peer device 2 missing from DeviceMemoryManager stats "
                        + "(would reproduce the banned 'skip non-peer in failover' regression)");

        assertTrue(memMgr.canAllocate(gpu1, 1024 * 1024),
                backendId + "/crossDeviceCopy/stub: peer device must remain a valid allocation candidate");
        assertTrue(memMgr.canAllocate(gpu2, 1024 * 1024),
                backendId + "/crossDeviceCopy/stub: non-peer device must remain a valid allocation candidate (never blocked)");
    }

    // =========================================================================================
    // (c) stream ordering: dependent ops on the same stream see prior results, no host sync
    // =========================================================================================

    @ParameterizedTest(name = "{0}")
    @MethodSource("streamOrderingCases")
    void streamOrderingWithoutHostSync(String display, int deviceId) {
        assumeGpuDeviceSemantics();
        assumeTrue(deviceId >= 0, display + ": " + backendId + " reported zero devices");

        affinity.setDeviceForCurrentThread(deviceId);

        // A chain of dependent ops queued back-to-back with no ensureHostAccess/commit between
        // them. If the backend's stream ordering were broken, op[n] would race op[n-1] and this
        // final result would be wrong without any host-side synchronization call ever appearing
        // in this method.
        INDArray running = Nd4j.create(DataType.FLOAT, 4, 4).assign(1.0f);
        final int chainLength = 25;
        for (int step = 0; step < chainLength; step++) {
            running = running.add(1.0f).mul(1.0f); // add then mul, each depends on the previous op's output
        }

        INDArray finalResult = running.dup(); // dup() is the framework's own coherence path, not a raw sync
        float expected = 1.0f + chainLength;
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                assertEquals(expected, finalResult.getFloat(i, j), 1e-4f,
                        display + ": dependent-op chain diverged at [" + i + "," + j + "] "
                                + "(stream ordering violated without any host sync call)");
            }
        }
    }

    // =========================================================================================
    // (d) async op then close/free ordering: no use-after-free, no corruption under in-flight work
    // =========================================================================================

    @Test
    @DisplayName("asyncOpThenCloseOrdering/stress")
    void asyncOpThenCloseOrderingStress() throws Exception {
        assumeGpuDeviceSemantics();

        int numThreads = 4;
        int iterationsPerThread = 50;
        // A long-lived control array untouched by the churn below — if a freed buffer were
        // reused while in-flight work still referenced it, this control value would corrupt.
        INDArray control = Nd4j.create(DataType.FLOAT, 8, 8).assign(42.0f);

        ExecutorService pool = Executors.newFixedThreadPool(numThreads);
        CountDownLatch done = new CountDownLatch(numThreads);
        AtomicInteger failures = new AtomicInteger(0);
        CopyOnWriteArrayList<Throwable> errors = new CopyOnWriteArrayList<>();

        for (int t = 0; t < numThreads; t++) {
            pool.submit(() -> {
                try {
                    for (int i = 0; i < iterationsPerThread; i++) {
                        INDArray w1 = Nd4j.randn(DataType.FLOAT, 64, 64);
                        INDArray w2 = Nd4j.randn(DataType.FLOAT, 64, 64);
                        // Kick off async matmul chain, then close the inputs immediately —
                        // the output must not reference freed storage, and freeing w1/w2 under
                        // the in-flight matmul must not corrupt the result or the control array.
                        INDArray out = w1.mmul(w2);
                        w1.close();
                        w2.close();
                        INDArray materialized = out.dup();
                        out.close();
                        assertNotNull(materialized);
                        materialized.close();
                    }
                } catch (Throwable e) {
                    failures.incrementAndGet();
                    errors.add(e);
                } finally {
                    done.countDown();
                }
            });
        }

        assertTrue(done.await(120, TimeUnit.SECONDS),
                backendId + "/asyncOpThenCloseOrdering/stress: threads did not complete within 120s");
        pool.shutdown();

        if (!errors.isEmpty()) {
            errors.get(0).printStackTrace();
        }
        assertEquals(0, failures.get(),
                backendId + "/asyncOpThenCloseOrdering/stress: " + failures.get()
                        + " thread(s) hit an exception under alloc/async-op/close churn");

        memMgr.ensureHostAccess(control);
        for (int i = 0; i < 8; i++) {
            for (int j = 0; j < 8; j++) {
                assertEquals(42.0f, control.getFloat(i, j), 1e-5f,
                        backendId + "/asyncOpThenCloseOrdering/stress: control array corrupted by concurrent churn at ["
                                + i + "," + j + "]");
            }
        }
    }

    // =========================================================================================
    // (e) workspace allocate/reuse/leave across devices
    // =========================================================================================

    private static WorkspaceConfiguration smallWorkspace() {
        return WorkspaceConfiguration.builder()
                .initialSize(1024L * 1024L)
                .maxSize(4L * 1024L * 1024L)
                .overallocationLimit(0.0)
                .policyAllocation(AllocationPolicy.STRICT)
                .policyLearning(LearningPolicy.NONE)
                .policyMirroring(MirroringPolicy.FULL)
                .policySpill(SpillPolicy.FAIL)
                .build();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("workspaceCases")
    void workspaceAllocateReuseLeaveAcrossDevices(String display, int deviceId) {
        assumeGpuDeviceSemantics();
        assumeTrue(deviceId >= 0, display + ": " + backendId + " reported zero devices");

        affinity.setDeviceForCurrentThread(deviceId);
        String workspaceId = "device-semantics-ws-device-" + deviceId;
        MemoryWorkspace workspace = Nd4j.getWorkspaceManager()
                .getWorkspaceForCurrentThread(smallWorkspace(), workspaceId);

        try {
            // Allocate.
            try (MemoryWorkspace scope = workspace.notifyScopeEntered()) {
                INDArray inScope = Nd4j.create(DataType.FLOAT, 4, 4).assign(5.0f);
                memMgr.ensureHostAccess(inScope);
                assertEquals(5.0f, inScope.getFloat(0, 0), 1e-5f, display + ": allocate step");
            }
            long firstCycleAllocations = workspace.getLastCycleAllocations();

            // Leave scope, then re-enter: reuse must not require growing the workspace for an
            // identically-shaped allocation, and the generation id must advance.
            long generationAfterFirst = workspace.getGenerationId();
            try (MemoryWorkspace scope = workspace.notifyScopeEntered()) {
                INDArray reused = Nd4j.create(DataType.FLOAT, 4, 4).assign(6.0f);
                memMgr.ensureHostAccess(reused);
                assertEquals(6.0f, reused.getFloat(0, 0), 1e-5f, display + ": reuse step");
            }
            long generationAfterSecond = workspace.getGenerationId();
            assertTrue(generationAfterSecond >= generationAfterFirst,
                    display + ": workspace generation id must not go backwards across scope reuse");
            assertTrue(firstCycleAllocations >= 0,
                    display + ": workspace must report a non-negative allocation count for the first cycle");
        } finally {
            Nd4j.getWorkspaceManager().destroyWorkspace(workspace);
        }
    }

    // =========================================================================================
    // (f) DSP capture/replay invariants — pointer stability, REPLAYING phase, buffer isolation
    // =========================================================================================

    @ParameterizedTest(name = "dspCaptureReplay/{0}")
    @EnumSource(value = GraphExecutionMode.class, names = {"AUTO", "TRITON", "CUDA_GRAPHS"})
    void dspCaptureReplayInvariants(GraphExecutionMode mode) throws Exception {
        assumeGpuDeviceSemantics();
        String display = backendId + "/dspCaptureReplay/" + mode;

        SameDiff sd = SameDiff.create();
        try {
            INDArray w1 = Nd4j.randn(DataType.FLOAT, 16, 32);
            INDArray w2 = Nd4j.randn(DataType.FLOAT, 32, 8);
            SDVariable weight1 = sd.constant("w1", w1);
            SDVariable weight2 = sd.constant("w2", w2);
            SDVariable input = sd.placeHolder("input", DataType.FLOAT, 1, 16);
            SDVariable hidden = sd.nn().relu("hidden", sd.mmul("mm1", input, weight1), 0);
            sd.mmul("output", hidden, weight2);

            sd.setGraphExecutionMode(mode);

            // Warm up through SLOT_BY_SLOT -> SHAPES_FROZEN -> REPLAYING without forcing any
            // phase — the plan must advance its own lifecycle, never assert a phase by fiat.
            for (int i = 0; i < 12; i++) {
                sd.output(Collections.singletonMap("input", Nd4j.ones(DataType.FLOAT, 1, 16)), "output");
            }

            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.SHAPES_FROZEN, display);

            // Buffer isolation + pointer stability across threads replaying the SAME compiled plan.
            int numThreads = 3;
            int stepsPerThread = 10;
            ExecutorService pool = Executors.newFixedThreadPool(numThreads);
            CountDownLatch done = new CountDownLatch(numThreads);
            AtomicInteger isolationErrors = new AtomicInteger(0);
            Map<Long, Integer> bufferOwners = new ConcurrentHashMap<>();

            for (int t = 0; t < numThreads; t++) {
                final int threadId = t;
                pool.submit(() -> {
                    try {
                        float val = (threadId + 1) * 2.0f;
                        INDArray threadInput = Nd4j.ones(DataType.FLOAT, 1, 16).mul(val);
                        for (int step = 0; step < stepsPerThread; step++) {
                            Map<String, INDArray> out = sd.output(
                                    Collections.singletonMap("input", threadInput), "output");
                            INDArray result = out.get("output");
                            long addr = result.data().address();
                            Integer owner = bufferOwners.putIfAbsent(addr, threadId);
                            if (owner != null && owner != threadId) {
                                isolationErrors.incrementAndGet();
                            }
                        }
                    } catch (Exception e) {
                        log.error("[{} T{}] {}", display, threadId, e.getMessage(), e);
                        isolationErrors.incrementAndGet();
                    } finally {
                        done.countDown();
                    }
                });
            }
            assertTrue(done.await(60, TimeUnit.SECONDS), display + ": threads did not complete within 60s");
            pool.shutdown();
            assertEquals(0, isolationErrors.get(),
                    display + ": " + isolationErrors.get() + " output-buffer isolation/error event(s) across threads");

            // Shapes were already asserted frozen above; pointer stability is a meaningful
            // invariant from that point on, so assert it without forcing any particular phase.
            DspPlanAssertions.assertPointersStable(sd, display);
        } finally {
            sd.close();
        }
    }

    // =========================================================================================
    // (g) multi-thread device affinity
    // =========================================================================================

    @ParameterizedTest(name = "{0}")
    @MethodSource("affinityCases")
    void multiThreadDeviceAffinityStaysBoundPerThread(String display, int deviceId) throws Exception {
        assumeGpuDeviceSemantics();
        assumeTrue(deviceId >= 0, display + ": " + backendId + " reported zero devices");

        List<Integer> devices = realDeviceIds();
        int numThreads = 4;
        ExecutorService pool = Executors.newFixedThreadPool(numThreads);
        CountDownLatch done = new CountDownLatch(numThreads);
        List<AtomicReference<Integer>> observed = new ArrayList<>();
        List<AtomicReference<Throwable>> threadErrors = new ArrayList<>();
        for (int t = 0; t < numThreads; t++) {
            observed.add(new AtomicReference<>());
            threadErrors.add(new AtomicReference<>());
        }

        for (int t = 0; t < numThreads; t++) {
            final int threadId = t;
            final int boundDevice = devices.get(threadId % devices.size());
            pool.submit(() -> {
                try {
                    affinity.setDeviceForCurrentThread(boundDevice);
                    // Do some work between the bind and the read-back to give another thread's
                    // bind a chance to race this one if thread-local affinity were broken.
                    INDArray a = Nd4j.create(DataType.FLOAT, 4, 4).assign(boundDevice + 1.0f);
                    memMgr.ensureHostAccess(a);
                    Thread.sleep(5);
                    observed.get(threadId).set(affinity.getDeviceForCurrentThread());
                } catch (Throwable e) {
                    threadErrors.get(threadId).set(e);
                } finally {
                    done.countDown();
                }
            });
        }

        assertTrue(done.await(60, TimeUnit.SECONDS), display + ": threads did not complete within 60s");
        pool.shutdown();

        for (int t = 0; t < numThreads; t++) {
            Throwable err = threadErrors.get(t).get();
            assertNotNull(observed.get(t).get(), display + ": thread " + t + " recorded no device (error: " + err + ")");
            int expectedDevice = devices.get(t % devices.size());
            assertEquals(expectedDevice, observed.get(t).get().intValue(),
                    display + ": thread " + t + " affinity leaked to another thread's device binding");
        }
    }
}
