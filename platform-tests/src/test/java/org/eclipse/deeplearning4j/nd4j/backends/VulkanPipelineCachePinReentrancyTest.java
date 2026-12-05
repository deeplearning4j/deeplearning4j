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
package org.eclipse.deeplearning4j.nd4j.backends;

import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.VulkanNativeOps;

import java.util.Random;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * A pipeline-cache cold compile must not hold the cache lock across work that lets the execution stream retire
 * parked eager replays.
 *
 * <p>An eager Vulkan op parks its {@code VulkanReplayHandle}, and the pipeline pins the handle owns, on the
 * execution stream. The stream destroys the handle when it retires the op, inside whichever call into the stream
 * next observes the op complete (a submission, a synchronize, a completion query); that call holds the stream's
 * lock. Destroying the handle releases its pins: the pipeline-cache registry lock, then
 * {@code VulkanPipelineCache::mutex_}.
 *
 * <p>A cold compile ({@code VulkanPipelineCache::acquire}) lowers MLIR to SPIR-V. The row-dispatch lowering
 * rebuilds a host-current array for every operand whose values the invocation captured, and building such an array
 * uploads it to the device, which submits on the execution stream. When {@code acquire} keeps {@code mutex_}
 * through that lowering, the stream lock and {@code mutex_} are taken in opposite orders by the retirement and by
 * the compile: a thread that drains the stream holds the stream lock and waits for {@code mutex_}, while the
 * compiling thread holds {@code mutex_} and waits for the stream lock. A compile whose own submission drains the
 * stream re-locks the {@code mutex_} it already holds.
 *
 * <p>The scenario, per attempt. It depends on no timing except that a queued replay is still running when the
 * compile starts, and that is read back from the outcome of the attempt, never assumed:
 * <ol>
 *   <li>The compiling thread queues a run of matmuls on its launch context's execution stream. Each parks its
 *       replay handle; the newest one stays parked until the whole run completes, which takes a measured number of
 *       milliseconds.</li>
 *   <li>It then runs an elementwise add whose two operands are small host-current arrays holding values unique to
 *       the attempt. The values are part of the pipeline identity, so the add misses every cache tier and lowers
 *       MLIR to SPIR-V, and the lowering uploads those operands.</li>
 *   <li>A drainer thread polls the process-wide pipeline compile counter, which {@code acquire} bumps under
 *       {@code mutex_} before it lowers. The moment it moves, the drainer synchronizes the same stream: it takes the
 *       stream lock, waits for the queued matmuls, and retires their parked handles, releasing their pins.</li>
 * </ol>
 * With the lock held across the lowering, the compiling thread's first upload waits for the stream lock the
 * drainer holds while the drainer's pin release waits for {@code mutex_}: neither can proceed. Without it the
 * drainer's release waits only until the compile reaches its lowering, finishes, and the compile proceeds. An
 * attempt counts only when the drainer retired at least one parked handle during the compile; three such attempts
 * are required, and the test is skipped when the device finishes the queued matmuls too quickly to provide them,
 * because an attempt that missed the window proves nothing. Every attempt asserts that a fresh lowering ran, that
 * the add is numerically correct, and that no replay handle or pipeline pin outlives the drained stream. The
 * compile runs on its own thread, so a deadlock is reported as a failure that names the blocked threads instead of
 * hanging the build.
 *
 * <p>Run from platform-tests:
 * <pre>
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn test -Ptest-vulkan -Dtest=VulkanPipelineCachePinReentrancyTest \
 *     2&gt;&amp;1 | tee /tmp/vulkan-pin-reentrancy.log
 * </pre>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@Isolated("Reads process-wide replay handle counts and device-wide pinned bytes and synchronizes the shared default execution stream")
@DisplayName("Vulkan pipeline cache: stream-retired pin release during a cold compile")
public class VulkanPipelineCachePinReentrancyTest {

    /**
     * Square matmul edges, smallest first. Every operand has more than 65536 elements, the most a dispatch
     * description reads values from, so the matmul's pipeline identity holds no values and each matmul after the
     * first at an edge hits the pipeline cache.
     */
    private static final int[] MATMUL_EDGES = {512, 1024, 2048};
    /** Matmuls queued per measurement at one edge, ascending. */
    private static final int[] QUEUED_STEPS = {1, 4, 16, 64};
    private static final int MAX_QUEUED = 256;
    /** Time the device should still need after the last matmul is queued. */
    private static final double TARGET_TAIL_MILLIS = 400.0;
    /** Below this tail a replay cannot be held parked across a cold compile on this device. */
    private static final double MIN_TAIL_MILLIS = 40.0;
    private static final int COLD_ELEMENTS = 8;
    private static final int CONCLUSIVE_ATTEMPTS = 3;
    private static final int MAX_ATTEMPTS = 12;
    /** Longest a healthy cold compile, with the drainer waiting out the queued matmuls, takes. */
    private static final long COMPILE_PHASE_LIMIT_SECONDS = 120L;
    private static final long OTHER_PHASE_LIMIT_SECONDS = 300L;
    private static final long SCENARIO_LIMIT_MINUTES = 15L;

    private static boolean vulkanBackend;
    private static VulkanNativeOps vulkanOps;
    private static int selectedDeviceId = -1;
    private static boolean mlirEnabled;

    @BeforeAll
    static void setup() {
        vulkanBackend = Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
        if (!vulkanBackend) {
            log.warn("VulkanPipelineCachePinReentrancyTest: the active backend is not Vulkan; run with -Ptest-vulkan");
            return;
        }
        vulkanOps = NativeOpsHolder.getInstance().getVulkanNativeOps();
        assertNotNull(vulkanOps, "The Vulkan backend is active but exposes no Vulkan NativeOps");
        VulkanTestDevices.Selection selection = VulkanTestDevices.select(vulkanOps);
        if (selection != null) {
            selectedDeviceId = selection.deviceId();
            selection.activate();
            log.info("Selected {}", selection);
        }
        mlirEnabled = Nd4j.getEnvironment().isMlirEnabled();
        log.info("Vulkan MLIR enabled: {}", mlirEnabled);
    }

    private static void requireVulkanMlir() {
        assumeTrue(vulkanBackend, "Needs the Vulkan backend: run with -Ptest-vulkan");
        assumeTrue(selectedDeviceId >= 0, "getAvailableDevices()==0: no Vulkan device present");
        assumeTrue(mlirEnabled, "The chip build has no MLIR to SPIR-V compiler, so no pipeline is ever lowered");
        assumeTrue(vulkanOps.getVulkanSpirvCompileCount() >= 0, "The binding reports no SPIR-V compile counter");
    }

    @Test
    @DisplayName("a stream drain that retires a parked eager replay during a cold compile releases its pins without deadlock")
    @Timeout(value = 20, unit = TimeUnit.MINUTES)
    void coldCompileWhileStreamRetiresParkedReplay() {
        requireVulkanMlir();
        Watchdog watchdog = new Watchdog();
        FutureTask<Integer> scenario = new FutureTask<>(() -> runScenario(watchdog));
        Thread compiler = new Thread(scenario, "vulkan-pin-reentrancy-compiler");
        compiler.setDaemon(true);
        watchdog.compiler = compiler;
        compiler.start();
        int conclusive = awaitScenario(scenario, watchdog);
        log.info("{} attempts retired a parked replay while the cold compile was running", conclusive);
    }

    /**
     * Inner extents of the two calls: the rows stay 4 and the ids stay equal, so the two pipeline identities differ only
     * in the extent. ADMISSION (arithmetic, ScatterIndexTemplates.h:652-660): rows = ids = 4 and outputs = 4 * K = 384 /
     * 844, so the owner-computes bound {@code outputs > 2^28 / rows} is nowhere near (about 1.5e3 / 3.4e3 element-rows
     * against 268435456). Deliberately small: the cold compile of this op class at inner 70001 is the open
     * INC-f0fdb2a808ad hang, and a flat vector with one id per element is refused above 16384 rows (INC-d3ce26e2c5e4).
     */
    private static final int[] EXTENT_INNER = {96, 211};

    private static DynamicCustomOp extentOp(int inner) {
        float[] data = new float[4 * inner];
        for (int i = 0; i < data.length; i++) data[i] = (i % 97) * 0.01f;
        INDArray x = Nd4j.createFromArray(data).reshape(4, inner);
        return DynamicCustomOp.builder("segment_softmax")
                .addInputs(x, Nd4j.createFromArray(0L, 0L, 1L, 1L))
                .addIntegerArguments(2).build();
    }

    /**
     * One op class at two extents is ONE pipeline compile (ADR-0115 extents amendment, invariant row EXT-INV): the
     * pipeline identity must be keyed by the op class, dtypes, ranks, layout class and capabilities, never by the
     * extents, so the second call reuses the first call's pipeline. The first call must compile (PRECONDITION: a first
     * call that compiled nothing was served from an earlier test's pipeline or ran natively, and then this row proves
     * nothing, so it FAILS instead of passing); the second, at another extent, must compile nothing.
     *
     * <p>Red-first against the unfixed code: the pipeline identity bakes the extents (static memref shapes), so the
     * second call misses the in-memory cache and compiles again. If the first run on the current jar shows ONE compile
     * for two extents, the invariant is already met: stop and re-derive the row and the amendment's motivation rather
     * than call it red. A refusal or any exception is an ERROR of the row, never a pass: run it alone and read the log.
     * The SPIR-V word equality of the two modules (spec) has no Java accessor in this binding and is not asserted here;
     * the compile counter is the invariant's own measure (VulkanPipelineCache::totalPipelineCompiles).
     * Only segment_softmax is covered: gather's Vulkan eager admission and extent baking were never read, and the third
     * spec row (an im2col-style mixed-radix decode) is not written (its argument layout was not read).</p>
     *
     * <p>Cache independence: the counter counts in-memory pipeline-cache MISSES whatever the SPIR-V source, a disk-cache
     * hit included (VulkanPipelineCache.h:318-326), so the disk tier cannot make a count 0. Only an in-memory hit from an
     * earlier test in this JVM could, so the in-memory caches are dropped first through the existing
     * invalidateTritonCache (precedent: VulkanDiskCacheTest, "drop in-memory entries ... whatever ran earlier in this
     * JVM"). No directory is deleted and the PRECONDITION is unchanged.</p>
     */
    @Test
    @DisplayName("one op class at two extents compiles one pipeline, not two")
    @Timeout(value = 20, unit = TimeUnit.MINUTES)
    void oneOpClassAtTwoExtentsCompilesOnce() {
        requireVulkanMlir();
        assertEquals(1, vulkanOps.setDevice(selectedDeviceId),
                () -> "setDevice(" + selectedDeviceId + ") failed: " + vulkanOps.lastErrorMessage());
        Nd4j.getAffinityManager().setDeviceForCurrentThread(selectedDeviceId);
        // device-wide in-memory pipeline caches: drop them so the first call is a miss whatever ran earlier in this JVM
        // (VulkanDiskCacheTest); the compile counter counts in-memory misses whatever the SPIR-V source.
        vulkanOps.invalidateTritonCache();
        String name = "segment_softmax";
        long[] compiles = new long[EXTENT_INNER.length];
        for (int e = 0; e < EXTENT_INNER.length; e++) {
            DynamicCustomOp op = extentOp(EXTENT_INNER[e]);
            long before = vulkanOps.getVulkanPipelineCompileCount();
            Nd4j.exec(op);
            compiles[e] = vulkanOps.getVulkanPipelineCompileCount() - before;
        }
        assertTrue(compiles[0] >= 1, "PRECONDITION: " + name + " at inner extent " + EXTENT_INNER[0]
                + " compiled no pipeline even after dropping the in-memory caches (it ran natively, or never reached the "
                + "lowering), so this row cannot show the invariant");
        assertEquals(0L, compiles[1], name + ": the second inner extent (" + EXTENT_INNER[1] + ") must reuse the first "
                + "extent's (" + EXTENT_INNER[0] + ") pipeline, but compiled " + compiles[1]
                + " more (first call: " + compiles[0] + ")");
    }

    // ── scenario (runs on the compiling thread) ──────────────────────────────────────────────────────────────────

    private static int runScenario(Watchdog watchdog) {
        watchdog.enter("binding the compiling thread to the device", OTHER_PHASE_LIMIT_SECONDS);
        assertEquals(1, vulkanOps.setDevice(selectedDeviceId),
                () -> "setDevice(" + selectedDeviceId + ") failed: " + vulkanOps.lastErrorMessage());
        Nd4j.getAffinityManager().setDeviceForCurrentThread(selectedDeviceId);
        Pointer stream = vulkanOps.lcExecutionStream(vulkanOps.defaultLaunchContext());
        assertNotNull(stream, "The default launch context has no execution stream");
        assertFalse(stream.isNull(), "The default launch context has no execution stream");

        // Nothing is parked here, so this cold compile cannot see a retirement; it only initializes the per-thread
        // and per-device state that an attempt would otherwise create on its first compile.
        watchdog.enter("warming the cold-compile path", OTHER_PHASE_LIMIT_SECONDS);
        drain(stream);
        ColdAdd warm = new ColdAdd(System.nanoTime());
        warm.exec();
        drain(stream);
        warm.verify();
        warm.close();

        watchdog.enter("sizing the parked workload", OTHER_PHASE_LIMIT_SECONDS);
        PinnedWorkload workload = sizePinnedWorkload(stream);
        try {
            log.info("Parked workload: {}x{} matmul, {} queued, device needs {} ms after the last is queued",
                    workload.edge, workload.edge, workload.queued, workload.tailMillis);
            assumeTrue(workload.tailMillis >= MIN_TAIL_MILLIS,
                    "A queued matmul run finishes within " + MIN_TAIL_MILLIS + " ms of being queued on this device,"
                            + " so a replay cannot be held parked across a cold compile");
            int conclusive = 0;
            for (int attempt = 0; attempt < MAX_ATTEMPTS && conclusive < CONCLUSIVE_ATTEMPTS; attempt++) {
                if (runAttempt(attempt, workload, stream, watchdog)) {
                    conclusive++;
                }
            }
            assumeTrue(conclusive >= CONCLUSIVE_ATTEMPTS,
                    "Only " + conclusive + " of " + MAX_ATTEMPTS + " attempts kept a replay parked until the"
                            + " drainer synchronized the stream");
            return conclusive;
        } finally {
            workload.close();
        }
    }

    /**
     * One cold compile with replays parked on the stream. Returns whether the drainer's synchronize retired at
     * least one parked handle while the compile was running; an attempt that did not is not evidence either way, and
     * the parked run is lengthened for the next one.
     */
    private static boolean runAttempt(int attempt, PinnedWorkload workload, Pointer stream, Watchdog watchdog) {
        watchdog.enter("attempt " + attempt + ": preparing", OTHER_PHASE_LIMIT_SECONDS);
        ColdAdd cold = new ColdAdd(System.nanoTime() ^ (0x9E3779B97F4A7C15L * (attempt + 1L)));
        drain(stream);
        vulkanOps.enforceModuleResidencyBudget(selectedDeviceId);
        int handlesBefore = vulkanOps.vulkanGetLiveReplayHandleCount();
        long pinnedBefore = vulkanOps.getModuleResidencyPinnedBytes(selectedDeviceId);

        workload.enqueue();
        int parkedAfterEnqueue = vulkanOps.vulkanGetLiveReplayHandleCount() - handlesBefore;

        // Read after the matmuls are queued: only a miss taken by the add may move the counter the drainer watches.
        long pipelineCompilesBefore = vulkanOps.getVulkanPipelineCompileCount();
        long spirvCompilesBefore = vulkanOps.getVulkanSpirvCompileCount();
        Trigger trigger = new Trigger(pipelineCompilesBefore);
        Thread drainer = new Thread(() -> trigger.run(stream), "vulkan-pin-reentrancy-drainer");
        drainer.setDaemon(true);

        watchdog.drainer = drainer;
        watchdog.enter("attempt " + attempt + ": cold compile while the stream drains", COMPILE_PHASE_LIMIT_SECONDS);
        drainer.start();
        long coldStart = System.nanoTime();
        try {
            cold.exec();
        } finally {
            trigger.cancel();
        }
        double coldMillis = (System.nanoTime() - coldStart) / 1.0e6;
        try {
            drainer.join(TimeUnit.SECONDS.toMillis(COMPILE_PHASE_LIMIT_SECONDS));
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
            throw new AssertionError("Interrupted while waiting for the drainer thread", interrupted);
        }

        watchdog.enter("attempt " + attempt + ": verifying", OTHER_PHASE_LIMIT_SECONDS);
        assertFalse(drainer.isAlive(), "The drainer thread did not finish its stream synchronization");
        assertNull(trigger.failure, () -> "The drainer thread failed: " + trigger.failure);
        assertTrue(trigger.fired,
                "The add never missed the pipeline cache (compile counter unchanged at " + pipelineCompilesBefore
                        + "): its operand values are not part of the pipeline identity");
        assertEquals(1, trigger.syncStatus,
                () -> "streamSynchronize in the drainer thread failed: " + vulkanOps.lastErrorMessage());
        long spirvCompiled = vulkanOps.getVulkanSpirvCompileCount() - spirvCompilesBefore;
        assertTrue(spirvCompiled >= 1,
                "The add was served without lowering MLIR to SPIR-V, so no lowering-time upload ran (compiles: "
                        + spirvCompiled + ")");

        drain(stream);
        cold.verify();
        int handlesAfter = vulkanOps.vulkanGetLiveReplayHandleCount();
        assertTrue(handlesAfter <= handlesBefore,
                () -> "Replay handles outlived the drained stream: " + handlesAfter + " live, " + handlesBefore
                        + " before the attempt");
        vulkanOps.enforceModuleResidencyBudget(selectedDeviceId);
        long pinnedAfter = vulkanOps.getModuleResidencyPinnedBytes(selectedDeviceId);
        assertTrue(pinnedAfter <= pinnedBefore,
                () -> "Pipelines stay pinned after every replay handle was destroyed: " + pinnedAfter
                        + " bytes pinned, " + pinnedBefore + " before the attempt");
        cold.close();

        int retired = trigger.handlesBeforeSync - trigger.handlesAfterSync;
        log.info("attempt {}: queued={} parkedAfterEnqueue={} retiredByDrainer={} spirvCompiles={} coldMillis={}",
                attempt, workload.queued, parkedAfterEnqueue, retired, spirvCompiled, coldMillis);
        if (retired < 1) {
            workload.queued = Math.min(MAX_QUEUED, workload.queued * 2);
            return false;
        }
        return true;
    }

    /**
     * The smallest matmul run whose completion the device still needs {@link #TARGET_TAIL_MILLIS} for after the last
     * matmul was queued; the largest run tried when none reaches it.
     */
    private static PinnedWorkload sizePinnedWorkload(Pointer stream) {
        PinnedWorkload candidate = null;
        for (int edge : MATMUL_EDGES) {
            if (candidate != null) {
                candidate.close();
            }
            candidate = new PinnedWorkload(edge);
            // The first matmul at an edge compiles its pipeline and uploads the operands.
            candidate.enqueue();
            drain(stream);
            for (int queued : QUEUED_STEPS) {
                candidate.queued = queued;
                if (candidate.measureTail(stream) >= TARGET_TAIL_MILLIS) {
                    return candidate;
                }
            }
        }
        return candidate;
    }

    private static void drain(Pointer stream) {
        assertEquals(1, vulkanOps.streamSynchronize(stream),
                () -> "streamSynchronize failed: " + vulkanOps.lastErrorMessage());
    }

    // ── supervision (runs on the test thread) ────────────────────────────────────────────────────────────────────

    private static int awaitScenario(FutureTask<Integer> scenario, Watchdog watchdog) {
        long deadline = System.nanoTime() + TimeUnit.MINUTES.toNanos(SCENARIO_LIMIT_MINUTES);
        while (true) {
            try {
                return scenario.get(1, TimeUnit.SECONDS);
            } catch (TimeoutException stillRunning) {
                long now = System.nanoTime();
                Phase phase = watchdog.phase;
                if (now - phase.sinceNanos > phase.limitNanos) {
                    throw new AssertionError(stallReport(watchdog, phase, TimeUnit.NANOSECONDS.toSeconds(now - phase.sinceNanos)));
                }
                if (now > deadline) {
                    throw new AssertionError("The scenario did not finish within " + SCENARIO_LIMIT_MINUTES
                            + " minutes; last phase: " + phase.name + threadState(watchdog));
                }
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
                throw new AssertionError("Interrupted while waiting for the scenario; last phase: "
                        + watchdog.phase.name + threadState(watchdog), interrupted);
            } catch (ExecutionException failed) {
                Throwable cause = failed.getCause();
                if (cause instanceof Error) {
                    throw (Error) cause;
                }
                if (cause instanceof RuntimeException) {
                    throw (RuntimeException) cause;
                }
                throw new AssertionError("The scenario failed in phase '" + watchdog.phase.name + "': " + cause, cause);
            }
        }
    }

    private static String stallReport(Watchdog watchdog, Phase phase, long seconds) {
        return "No progress for " + seconds + " s in phase '" + phase.name + "'. In a cold-compile phase this is the"
                + " pin-release self-deadlock: a stream synchronize retired a parked eager replay and its pin release"
                + " waits for VulkanPipelineCache::mutex_, while VulkanPipelineCache::acquire() holds mutex_ across"
                + " the MLIR to SPIR-V lowering whose uploads wait for the stream lock the synchronize holds."
                + threadState(watchdog);
    }

    private static String threadState(Watchdog watchdog) {
        StringBuilder text = new StringBuilder();
        appendThread(text, "compiler", watchdog.compiler);
        appendThread(text, "drainer", watchdog.drainer);
        return text.toString();
    }

    private static void appendThread(StringBuilder text, String role, Thread thread) {
        if (thread == null) {
            return;
        }
        text.append('\n').append(role).append(" thread '").append(thread.getName()).append("' state=")
                .append(thread.getState());
        StackTraceElement[] frames = thread.getStackTrace();
        for (int i = 0; i < Math.min(frames.length, 12); i++) {
            text.append("\n    at ").append(frames[i]);
        }
    }

    // ── fixtures ─────────────────────────────────────────────────────────────────────────────────────────────────

    /** A named stretch of the scenario and how long it may last before the test thread calls it stalled. */
    private static final class Phase {
        final String name;
        final long sinceNanos;
        final long limitNanos;

        Phase(String name, long limitSeconds) {
            this.name = name;
            this.sinceNanos = System.nanoTime();
            this.limitNanos = TimeUnit.SECONDS.toNanos(limitSeconds);
        }
    }

    /** State the test thread reads to tell a deadlock from a slow scenario. */
    private static final class Watchdog {
        volatile Thread compiler;
        volatile Thread drainer;
        volatile Phase phase = new Phase("starting", OTHER_PHASE_LIMIT_SECONDS);

        void enter(String name, long limitSeconds) {
            phase = new Phase(name, limitSeconds);
        }
    }

    /**
     * Polls the process-wide pipeline compile counter and, the moment it moves (a cold compile holds the pipeline
     * cache lock and is about to lower MLIR), synchronizes the execution stream.
     */
    private static final class Trigger {
        private final long compilesBefore;
        volatile boolean cancelled;
        volatile boolean fired;
        volatile int handlesBeforeSync;
        volatile int handlesAfterSync;
        volatile int syncStatus = Integer.MIN_VALUE;
        volatile Throwable failure;

        Trigger(long compilesBefore) {
            this.compilesBefore = compilesBefore;
        }

        void run(Pointer stream) {
            try {
                while (vulkanOps.getVulkanPipelineCompileCount() == compilesBefore) {
                    if (cancelled) {
                        return;
                    }
                    Thread.yield();
                }
                fired = true;
                handlesBeforeSync = vulkanOps.vulkanGetLiveReplayHandleCount();
                syncStatus = vulkanOps.streamSynchronize(stream);
                handlesAfterSync = vulkanOps.vulkanGetLiveReplayHandleCount();
            } catch (Throwable thrown) {
                failure = thrown;
            }
        }

        void cancel() {
            cancelled = true;
        }
    }

    /** A matmul run whose replay handles park on the stream until the whole run has completed. */
    private static final class PinnedWorkload {
        final int edge;
        final INDArray left;
        final INDArray right;
        final INDArray product;
        int queued = 1;
        double tailMillis;

        PinnedWorkload(int edge) {
            this.edge = edge;
            // Built on the host: the operands never run a kernel of their own, so the only pipelines this
            // workload compiles are the matmul's.
            float[] data = new float[edge * edge];
            for (int i = 0; i < data.length; i++) {
                data[i] = ((i % 13) - 6) * 0.01f;
            }
            this.left = Nd4j.create(data, new long[] {edge, edge});
            this.right = Nd4j.create(data, new long[] {edge, edge});
            this.product = Nd4j.createUninitialized(DataType.FLOAT, (long) edge, (long) edge);
        }

        void enqueue() {
            for (int i = 0; i < queued; i++) {
                Nd4j.matmul(left, right, product);
            }
        }

        /** Milliseconds the device still needs once enqueue() has returned. */
        double measureTail(Pointer stream) {
            drain(stream);
            enqueue();
            long queuedAt = System.nanoTime();
            drain(stream);
            tailMillis = (System.nanoTime() - queuedAt) / 1.0e6;
            return tailMillis;
        }

        void close() {
            left.close();
            right.close();
            product.close();
        }
    }

    /** An elementwise add of two small host-current arrays whose values are unique to this instance. */
    private static final class ColdAdd {
        final float[] leftValues;
        final float[] rightValues;
        final INDArray left;
        final INDArray right;
        final INDArray sum;
        final CustomOp op;

        ColdAdd(long seed) {
            Random random = new Random(seed);
            this.leftValues = values(random);
            this.rightValues = values(random);
            this.left = Nd4j.createFromArray(leftValues);
            this.right = Nd4j.createFromArray(rightValues);
            this.sum = Nd4j.createUninitialized(DataType.FLOAT, (long) COLD_ELEMENTS);
            this.op = DynamicCustomOp.builder("add").addInputs(left, right).addOutputs(sum).build();
        }

        void exec() {
            Nd4j.getExecutioner().exec(op);
        }

        void verify() {
            float[] expected = new float[COLD_ELEMENTS];
            for (int i = 0; i < expected.length; i++) {
                expected[i] = leftValues[i] + rightValues[i];
            }
            assertArrayEquals(expected, sum.toFloatVector(), 1e-3f, "The cold-compiled add produced wrong values");
        }

        void close() {
            left.close();
            right.close();
            sum.close();
        }

        private static float[] values(Random random) {
            float[] values = new float[COLD_ELEMENTS];
            for (int i = 0; i < values.length; i++) {
                values[i] = 1.0f + random.nextInt(1 << 20) / 1024.0f;
            }
            return values;
        }
    }
}
