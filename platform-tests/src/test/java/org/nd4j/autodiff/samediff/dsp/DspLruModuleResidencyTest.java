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
package org.nd4j.autodiff.samediff.dsp;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Tests for the backend-neutral module-residency LRU: the Triton CUmodule LRU in
 * {@code TritonGraphBackend} (CUDA) and the VkPipeline LRU in
 * {@code VulkanPipelineCache} (Vulkan). Both enforce the same per-device budget
 * ({@link Environment#tritonModuleResidencyBudgetBytes()}), never evict a module
 * pinned by a live captured graph / recorded replay, and share the counters
 * {@link Environment#moduleResidencyEvictionCount()},
 * {@link Environment#moduleResidencyReloadCount()} and
 * {@link Environment#moduleResidencyPinnedOverBudgetCount()}.
 *
 * <ul>
 *   <li>A tiny budget evicts (the eviction counter moves) and execution stays
 *       numerically correct, because evicted modules are transparently rebuilt
 *       (Triton: disk cache; Vulkan: retained SPIR-V words).</li>
 *   <li>An unlimited budget never evicts.</li>
 *   <li>A compiled DSP plan keeps its modules pinned: compiling another graph
 *       under a 1-byte budget cannot evict them (the pinned-over-budget counter
 *       moves instead) and the first plan's replay stays correct.</li>
 *   <li>A plan destroyed right after an enqueued (not yet awaited) replay does
 *       not leak its pins: once that work completed, its modules become
 *       evictable and the next load/acquire on the device evicts them, and the
 *       teardown itself performs no host wait (Vulkan {@code teardownHostWaits=}).</li>
 *   <li>Closing a captured plan returns the device's pinned module bytes
 *       ({@link NativeOps#getModuleResidencyPinnedBytes(int)}) to the pre-plan
 *       baseline: no capture/recording keeps a module pinned past its plan.</li>
 *   <li>Device modules are shared per device by kernel content: an equivalent
 *       plan built after the first was destroyed compiles nothing and loads
 *       nothing from disk (Triton shared CUmodule table; Vulkan pipeline cache),
 *       and its capture pins the shared modules.</li>
 *   <li>An evicted module is rebuilt from its retained binary (the reload counter
 *       moves) with correct results; on Vulkan the rebuild performs no MLIR to
 *       SPIR-V lowering.</li>
 *   <li>A tiny warn threshold fires the residency-warn diagnostic path.</li>
 * </ul>
 *
 * <p>Run from {@code platform-tests}:
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=DspLruModuleResidencyTest \
 *       -Dbackend.artifactId=nd4j-cuda-12.9   (or nd4j-vulkan) \
 *       2&gt;&amp;1 | tee /tmp/dsp-lru-residency.log
 * </pre>
 */
@Slf4j
@Tag("dsp")
public class DspLruModuleResidencyTest {

    private static final int IN_DIM = 16;
    private static final int HIDDEN = 32;
    private static final int OUT_DIM = 16;
    private static final int EW_ROWS = 32;
    private static final int EW_COLS = 64;

    private static final long TINY_BUDGET_BYTES = 1L * 1024 * 1024;          // 1 MiB
    // Smaller than any compiled module: every unpinned module is evictable and
    // the pinned set alone always exceeds it.
    private static final long ONE_BYTE_BUDGET = 1L;
    private static final long UNLIMITED_BUDGET_BYTES = 0L;                   // 0 = unlimited
    // A tiny elementwise Triton kernel compiles to ~2.5 KiB of PTX, so a
    // 4 KiB warn threshold is above the actual module size and will never
    // trip the warn path.  1 byte guarantees any loaded module exceeds it.
    private static final long TINY_WARN_BYTES = 1L;
    // tritonCaptureMinExec value that keeps CUDA graph capture from ever starting
    // within a test (documented on Environment#tritonCaptureMinExec()).
    private static final int NO_CAPTURE_MIN_EXEC = 9999;

    private SameDiff sd;
    private SameDiff other;
    private long savedBudgetBytes = -1L;
    private long savedWarnBytes = -1L;
    private int savedCaptureMinExec = -1;

    @BeforeEach
    public void setUp() {
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);

        // Snapshot whatever the environment currently has so we can restore.
        savedBudgetBytes = readBudgetBytes();
        savedWarnBytes = readWarnBytes();
    }

    @AfterEach
    public void tearDown() {
        closeQuietly(sd);
        sd = null;
        closeQuietly(other);
        other = null;
        // Restore the original budget/warn settings.
        if (savedBudgetBytes >= 0L) {
            try {
                writeBudgetBytes(savedBudgetBytes);
            } catch (Throwable t) {
                log.warn("Failed to restore moduleResidencyBudgetBytes", t);
            }
        }
        if (savedWarnBytes >= 0L) {
            try {
                writeWarnBytes(savedWarnBytes);
            } catch (Throwable t) {
                log.warn("Failed to restore moduleResidencyWarnBytes", t);
            }
        }
        if (savedCaptureMinExec >= 0) {
            try {
                env().setTritonCaptureMinExec(savedCaptureMinExec);
            } catch (Throwable t) {
                log.warn("Failed to restore tritonCaptureMinExec", t);
            }
            savedCaptureMinExec = -1;
        }
        Nd4j.getExecutioner().commit();
    }

    private static void closeQuietly(SameDiff target) {
        if (target == null) return;
        try {
            target.close();
        } catch (Throwable t) {
            log.warn("SameDiff.close() failed in tearDown", t);
        }
    }

    // ──────────────────────────────────────────────────────────────────────
    // Fixtures — graphs whose sections compile to device modules.
    // ──────────────────────────────────────────────────────────────────────

    /**
     * Build a multi-segment graph. Several different op kernels (matmul,
     * relu, tanh, sigmoid, gelu, softmax) are chained so the backend emits
     * multiple distinct device modules.
     */
    private SameDiff buildManyKernelGraph() {
        SameDiff out = SameDiff.create();
        SDVariable x = out.placeHolder("x", DataType.FLOAT, 4, IN_DIM);

        SDVariable w0 = out.var("w0", Nd4j.randn(DataType.FLOAT, IN_DIM, HIDDEN).muli(0.05));
        SDVariable w1 = out.var("w1", Nd4j.randn(DataType.FLOAT, HIDDEN, HIDDEN).muli(0.05));
        SDVariable w2 = out.var("w2", Nd4j.randn(DataType.FLOAT, HIDDEN, HIDDEN).muli(0.05));
        SDVariable w3 = out.var("w3", Nd4j.randn(DataType.FLOAT, HIDDEN, HIDDEN).muli(0.05));
        SDVariable w4 = out.var("w4", Nd4j.randn(DataType.FLOAT, HIDDEN, OUT_DIM).muli(0.05));

        SDVariable h0 = out.mmul("h0", x, w0);
        SDVariable a0 = out.nn.relu("a0", h0, 0);
        SDVariable h1 = out.mmul("h1", a0, w1);
        SDVariable a1 = out.math.tanh("a1", h1);
        SDVariable h2 = out.mmul("h2", a1, w2);
        SDVariable a2 = out.nn.sigmoid("a2", h2);
        SDVariable h3 = out.mmul("h3", a2, w3);
        SDVariable a3 = out.nn.gelu("a3", h3);
        SDVariable h4 = out.mmul("h4", a3, w4);
        out.nn.softmax("y", h4, -1);
        out.setOutputs("y");
        return out;
    }

    /**
     * Build a pure elementwise graph. Has no matmul, so the chain cannot be
     * absorbed into a MATMUL section as an epilogue: on CUDA the section is
     * compiled as a standalone ELEMENTWISE Triton kernel (full MLIR → PTX →
     * cuModuleLoad into the device's shared module table); on Vulkan every op
     * resolves a SPIR-V pipeline from the device's pipeline cache.
     */
    private SameDiff buildElementwiseGraph(double... biasValue) {
        SameDiff out = SameDiff.create();
        SDVariable x = out.placeHolder("x", DataType.FLOAT, EW_ROWS, EW_COLS);
        SDVariable b = out.var("b", biasValue.length == 0
                ? Nd4j.randn(DataType.FLOAT, EW_ROWS, EW_COLS).muli(0.1)
                : Nd4j.create(DataType.FLOAT, EW_ROWS, EW_COLS).assign(biasValue[0]));
        SDVariable y0 = x.add(b);
        SDVariable y1 = y0.mul(y0);
        SDVariable y2 = out.math.tanh(y1);
        SDVariable y3 = out.nn.sigmoid(y2);
        SDVariable y4 = y3.add(x);
        SDVariable y5 = y4.mul(b);
        SDVariable y6 = out.math.neg(y5);
        out.math.abs("y", y6);
        out.setOutputs("y");
        return out;
    }

    /**
     * A second elementwise graph over the same placeholder shape built from
     * different ops, so it compiles device modules distinct from
     * {@link #buildElementwiseGraph()} and competes with it for the budget.
     */
    private SameDiff buildOtherElementwiseGraph() {
        SameDiff out = SameDiff.create();
        SDVariable x = out.placeHolder("x", DataType.FLOAT, EW_ROWS, EW_COLS);
        SDVariable c = out.var("c", Nd4j.rand(DataType.FLOAT, EW_ROWS, EW_COLS).addi(0.5));
        SDVariable z0 = x.sub(c);
        SDVariable z1 = out.math.sin(z0);
        SDVariable z2 = out.math.exp(z1);
        SDVariable z3 = z2.div(c);
        SDVariable z4 = out.math.cos(z3);
        SDVariable z5 = out.math.square(z4);
        out.math.sqrt("y", z5.add(1.0));
        out.setOutputs("y");
        return out;
    }

    private static Map<String, INDArray> elementwiseInputs() {
        Map<String, INDArray> in = new LinkedHashMap<>();
        in.put("x", Nd4j.randn(DataType.FLOAT, EW_ROWS, EW_COLS).muli(0.5));
        return in;
    }

    private static Map<String, INDArray> inputs() {
        Map<String, INDArray> in = new LinkedHashMap<>();
        in.put("x", Nd4j.randn(DataType.FLOAT, 4, IN_DIM).muli(0.5));
        return in;
    }

    private void enableDsp(SameDiff target) {
        target.setDspAutoCompileEnabled(true);
        target.setDspNativeAutoCompileEnabled(true);
        target.setGraphExecutionMode(GraphExecutionMode.AUTO);
    }

    private static boolean isTritonAvailable() {
        try {
            return Nd4j.getNativeOps().isTritonAvailable();
        } catch (Throwable t) {
            return false;
        }
    }

    private static boolean isCudaBackend() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA;
    }

    private static boolean isVulkanBackend() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
    }

    private static boolean hasModuleResidencyLru() {
        return (isCudaBackend() && isTritonAvailable()) || isVulkanBackend();
    }

    private static int currentDevice() {
        Integer device = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        assertNotNull(device, "no device bound to the test thread");
        return device;
    }

    // ──────────────────────────────────────────────────────────────────────
    // Helpers — Environment knob and counter accessors.
    // ──────────────────────────────────────────────────────────────────────

    private static Environment env() {
        return Nd4j.getEnvironment();
    }

    private static long readBudgetBytes() {
        return env().tritonModuleResidencyBudgetBytes();
    }

    private static void writeBudgetBytes(long bytes) {
        env().setTritonModuleResidencyBudgetBytes(bytes);
    }

    private static long readWarnBytes() {
        return env().tritonModuleResidencyWarnBytes();
    }

    private static void writeWarnBytes(long bytes) {
        env().setTritonModuleResidencyWarnBytes(bytes);
    }

    private static String counters() {
        Environment e = env();
        return "evictions=" + e.moduleResidencyEvictionCount()
                + " evictedBytes=" + e.moduleResidencyEvictedBytes()
                + " reloads=" + e.moduleResidencyReloadCount()
                + " pinnedOverBudget=" + e.moduleResidencyPinnedOverBudgetCount()
                + " residentBytes(device " + currentDevice() + ")="
                + Nd4j.getNativeOps().getModuleResidencyBytes(currentDevice())
                + " pinnedBytes=" + Nd4j.getNativeOps().getModuleResidencyPinnedBytes(currentDevice())
                + " compiles=" + e.moduleResidencyCompileCount()
                + " diskLoads=" + e.moduleResidencyDiskLoadCount()
                + " sharedHits=" + e.moduleResidencySharedHitCount();
    }

    /**
     * Run the model under SLOT_BY_SLOT (always-correct reference) and return
     * a duplicated copy of the output so the source can be closed safely.
     */
    private INDArray referenceOutput(SameDiff fixture, Map<String, INDArray> inputs) {
        fixture.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
        Map<String, INDArray> raw = fixture.output(inputs, "y");
        INDArray dup = raw.get("y").dup();
        // Re-enable DSP for the test pass.
        enableDsp(fixture);
        return dup;
    }

    private static INDArray run(SameDiff fixture, Map<String, INDArray> inputs) {
        return fixture.output(inputs, "y").get("y").dup();
    }

    /**
     * Executions after which a DSP plan holds a live recorded replay whose
     * modules are pinned.
     *
     * <p>Vulkan ({@code graph/vulkan/NativeDynamicShapePlan.cpp}): a segment's
     * first execution is an eager warm-up; the compile execution creates ONE
     * {@code VulkanReplayHandle} (capture, record, finalize, first replay) and
     * stores it in the segment; every later execution only replays that same
     * command buffer and acquires no pipeline. The handle (and its pins) goes
     * away only on a boundary-shape change or input-size drift (capture
     * invalidation), a rebuild, or plan free. DSP auto-compile may begin one
     * call later than the first, so five executions always end in replays.
     *
     * <p>CUDA: the Triton CUDA graph is captured from the
     * (tritonCaptureMinExec+1)-th execution, which then owns (pins) the modules.
     * With capture switched off ({@link #NO_CAPTURE_MIN_EXEC}) there is nothing
     * to wait for, so the plain five executions apply.
     */
    private static int planWarmups() {
        int warmups = 5;
        if (!isVulkanBackend()) {
            int captureMinExec = env().tritonCaptureMinExec();
            if (captureMinExec < NO_CAPTURE_MIN_EXEC) {
                warmups = Math.max(warmups, captureMinExec + 3);
            }
        }
        return warmups;
    }

    /**
     * Run graph B (DSP) through planWarmups() executions with correct results
     * (so on Vulkan its own plan is compiled and only replays from then on,
     * keeping its pinned set constant between calls), then retire every
     * queued submission so stream-ordered releases have run.
     */
    private void runOtherAndDrain(Map<String, INDArray> in, INDArray otherRef, String label) {
        int runs = planWarmups();
        for (int i = 0; i < runs; i++) {
            INDArray got = run(other, in);
            assertClose(otherRef, got, 1e-3, 1e-4, label + " iteration " + i);
            got.close();
        }
        Nd4j.getExecutioner().commit();
    }

    /**
     * Integral {@code key=value} counters of {@code getPlanCaptureStats} for the DSP plan of
     * {@code fixture}. On Vulkan {@code hostWaits=} is the device context's host-wait count
     * (fence / timeline / compute-idle waits), summed over the devices the plan's replay handles
     * run on ({@code submitDevices=}): read through a live plan, it counts every host wait on
     * those devices, whichever plan or stream issued it. {@code teardownHostWaits=} is the
     * subset made inside plan/segment resource release, replay-handle destruction or stream
     * destruction (a thread-local teardown scope), so it isolates teardown from host reads that
     * other work on the device performs.
     */
    private static Map<String, Long> planStats(SameDiff fixture) {
        var executor = fixture.getOrCreateSession().getDynamicShapePlanExecutor();
        assertNotNull(executor, "the fixture has no DSP plan executor");
        assertNotNull(executor.getNativePlanHandle(), "the fixture has no native DSP plan");
        String text = Nd4j.getNativeOps().getPlanCaptureStats(executor.getNativePlanHandle());
        assertNotNull(text, "getPlanCaptureStats returned null");
        Map<String, Long> values = new HashMap<>();
        for (String token : text.trim().split("\\s+")) {
            int eq = token.indexOf('=');
            if (eq <= 0) continue;
            try {
                values.put(token.substring(0, eq), Long.parseLong(token.substring(eq + 1)));
            } catch (NumberFormatException ignored) {
                // Non-integral fields are not counters.
            }
        }
        assertTrue(values.containsKey("hostWaits"),
                "getPlanCaptureStats does not expose hostWaits: " + text);
        if (isVulkanBackend()) {
            assertTrue(values.containsKey("teardownHostWaits"),
                    "getPlanCaptureStats does not expose teardownHostWaits: " + text);
        }
        return values;
    }

    private static void assertClose(INDArray expected, INDArray actual, double rtol, double atol,
                                    String label) {
        assertNotNull(actual, label + ": actual is null");
        assertTrue(Arrays.equals(expected.shape(), actual.shape()),
                label + ": shape mismatch — expected "
                        + Arrays.toString(expected.shape())
                        + " actual=" + Arrays.toString(actual.shape()));
        long n = expected.length();
        double worstAbs = 0;
        double worstRel = 0;
        int firstBad = -1;
        for (long i = 0; i < n; i++) {
            double e = expected.getDouble(i);
            double a = actual.getDouble(i);
            double absDiff = Math.abs(e - a);
            double relDiff = absDiff / (Math.abs(e) + 1e-12);
            if (absDiff > atol && relDiff > rtol && firstBad < 0) {
                firstBad = (int) i;
            }
            if (absDiff > worstAbs) worstAbs = absDiff;
            if (relDiff > worstRel) worstRel = relDiff;
        }
        if (firstBad >= 0) {
            fail(label + ": diverges at index " + firstBad
                    + " expected=" + expected.getDouble(firstBad)
                    + " actual=" + actual.getDouble(firstBad)
                    + " (worstAbs=" + worstAbs + " worstRel=" + worstRel
                    + " atol=" + atol + " rtol=" + rtol + ")");
        }
    }

    // ──────────────────────────────────────────────────────────────────────
    // Tests
    // ──────────────────────────────────────────────────────────────────────

    @Test
    @DisplayName("Tiny residency budget evicts modules and execution remains correct")
    public void testSmallBudgetTriggersEviction() {
        assumeTrue(hasModuleResidencyLru(),
                "module-residency LRU requires a module-compiling backend (Triton on CUDA, or Vulkan)");

        sd = buildElementwiseGraph();
        other = buildOtherElementwiseGraph();
        Map<String, INDArray> in = elementwiseInputs();
        // References under SLOT_BY_SLOT before any DSP state is built. On Vulkan
        // these eager runs leave their pipelines resident and UNPINNED (each
        // eager op's replay handle released its pins on completion).
        INDArray ref = referenceOutput(sd, in);
        INDArray otherRef = referenceOutput(other, in);

        // A 1-byte budget is smaller than any module: every unpinned module is
        // evicted the moment the LRU runs (next module load / pipeline acquire).
        writeBudgetBytes(ONE_BYTE_BUDGET);
        env().clearModuleResidencyEvictionCounters();

        // Same inputs every iteration, so the reference applies to each run.
        for (int i = 0; i < 5; i++) {
            INDArray got = run(sd, in);
            assertClose(ref, got, 1e-3, 1e-4, "Iteration " + i + " under a 1-byte residency budget");
            got.close();
            INDArray gotOther = run(other, in);
            assertClose(otherRef, gotOther, 1e-3, 1e-4,
                    "Second graph iteration " + i + " under a 1-byte residency budget");
            gotOther.close();
        }

        assertTrue(env().moduleResidencyEvictionCount() > 0,
                "a 1-byte budget must evict at least one unpinned module; " + counters());
        assertTrue(env().moduleResidencyEvictedBytes() > 0,
                "evicted bytes must move with the eviction count; " + counters());
        assertTrue(Nd4j.getNativeOps().getModuleResidencyBytes(currentDevice()) >= 0,
                "this backend must report per-device module residency; " + counters());
    }

    @Test
    @DisplayName("Moderately small residency budget keeps the many-kernel graph correct")
    public void testSmallBudgetManyKernelGraphCorrect() {
        assumeTrue(hasModuleResidencyLru(),
                "module-residency LRU requires a module-compiling backend (Triton on CUDA, or Vulkan)");

        sd = buildManyKernelGraph();
        Map<String, INDArray> in = inputs();
        INDArray ref = referenceOutput(sd, in);

        writeBudgetBytes(TINY_BUDGET_BYTES);
        for (int i = 0; i < 5; i++) {
            INDArray got = run(sd, in);
            assertClose(ref, got, 1e-3, 1e-4, "Iteration " + i + " under a 1 MiB residency budget");
            got.close();
        }
    }

    @Test
    @DisplayName("Unlimited residency budget never evicts and produces correct results")
    public void testUnlimitedBudgetNoEviction() {
        assumeTrue(hasModuleResidencyLru(),
                "module-residency LRU requires a module-compiling backend (Triton on CUDA, or Vulkan)");

        sd = buildManyKernelGraph();
        other = buildElementwiseGraph();
        Map<String, INDArray> in = inputs();
        Map<String, INDArray> ewIn = elementwiseInputs();
        INDArray ref = referenceOutput(sd, in);
        INDArray otherRef = referenceOutput(other, ewIn);

        // Unlimited budget — the LRU must never evict.
        writeBudgetBytes(UNLIMITED_BUDGET_BYTES);
        env().clearModuleResidencyEvictionCounters();

        for (int i = 0; i < 3; i++) {
            INDArray got = run(sd, in);
            assertClose(ref, got, 1e-3, 1e-4, "Iteration " + i + " under unlimited residency budget");
            got.close();
            INDArray gotOther = run(other, ewIn);
            assertClose(otherRef, gotOther, 1e-3, 1e-4,
                    "Elementwise iteration " + i + " under unlimited residency budget");
            gotOther.close();
        }
        assertEquals(0L, env().moduleResidencyEvictionCount(),
                "an unlimited budget must never evict; " + counters());
        assertEquals(0L, env().moduleResidencyPinnedOverBudgetCount(),
                "an unlimited budget can never be exceeded; " + counters());
    }

    @Test
    @DisplayName("CUDA capture reserves its full module set even under a 1-byte residency budget")
    public void testCaptureAcquiresCompleteResidencySetUnderOneByteBudget() {
        assumeTrue(!isVulkanBackend() && hasModuleResidencyLru(), "CUDA Triton capture residency test");
        savedCaptureMinExec = env().tritonCaptureMinExec();
        assertTrue(savedCaptureMinExec < NO_CAPTURE_MIN_EXEC,
                "this test requires real CUDA capture, not uncaptured execution");
        sd = buildElementwiseGraph();
        other = buildOtherElementwiseGraph();
        Map<String, INDArray> in = elementwiseInputs();
        INDArray ref = referenceOutput(sd, in);
        INDArray otherRef = referenceOutput(other, in);
        long baselinePins = Nd4j.getNativeOps().getModuleResidencyPinnedBytes(currentDevice());
        writeBudgetBytes(ONE_BYTE_BUDGET);
        for (int i = 0; i < planWarmups(); i++) {
            INDArray a = run(sd, in);
            assertClose(ref, a, 1e-3, 1e-4, "plan A capture under a 1-byte budget " + i);
            a.close();
            INDArray b = run(other, in);
            assertClose(otherRef, b, 1e-3, 1e-4, "plan B capture under a 1-byte budget " + i);
            b.close();
        }
        long capturedPins = Nd4j.getNativeOps().getModuleResidencyPinnedBytes(currentDevice());
        assertTrue(capturedPins > baselinePins, "capture must own persistent module pins; " + counters());
        long replaysA = nativeModuleReplayCount(sd);
        long replaysB = nativeModuleReplayCount(other);
        assertTrue(replaysA > 0 && replaysB > 0,
                "both plans must launch real captured graphs, not uncaptured kernels");
        long reloads = env().moduleResidencyReloadCount();
        for (int i = 0; i < 3; i++) {
            INDArray a = run(sd, in);
            assertClose(ref, a, 1e-3, 1e-4, "plan A replay after residency acquisition " + i);
            a.close();
            INDArray b = run(other, in);
            assertClose(otherRef, b, 1e-3, 1e-4, "plan B replay after residency acquisition " + i);
            b.close();
        }
        assertEquals(reloads, env().moduleResidencyReloadCount(),
                "both captures must retain the complete set without replay reloads; " + counters());
        assertTrue(nativeModuleReplayCount(sd) > replaysA, "plan A must continue graph replay");
        assertTrue(nativeModuleReplayCount(other) > replaysB, "plan B must continue graph replay");
        ref.close();
        otherRef.close();
    }

    private static long nativeModuleReplayCount(SameDiff fixture) {
        var executor = fixture.getOrCreateSession().getDynamicShapePlanExecutor();
        assertNotNull(executor, "fixture must own a native plan executor");
        var handle = executor.getNativePlanHandle();
        assertNotNull(handle, "fixture must own a native plan handle");
        NativeOps ops = Nd4j.getNativeOps();
        int segments = ops.getPlanSegmentCount(handle);
        assertTrue(segments > 0, "fixture must contain native segments");
        long count = 0;
        for (int s = 0; s < segments; s++) count += ops.getPlanSegmentReplayCount(handle, s);
        return count;
    }

    @Test
    @DisplayName("Modules pinned by a live compiled DSP plan survive evictions and its replay stays correct")
    public void testPinnedPlanModulesNeverEvicted() {
        assumeTrue(hasModuleResidencyLru(),
                "module-residency LRU requires a module-compiling backend (Triton on CUDA, or Vulkan)");

        sd = buildElementwiseGraph();
        other = buildOtherElementwiseGraph();
        Map<String, INDArray> in = elementwiseInputs();
        INDArray ref = referenceOutput(sd, in);
        INDArray otherRef = referenceOutput(other, in);

        // Compile plan A with no budget pressure and run it until it replays a
        // live capture (see planWarmups() for the traced handle lifetime): its
        // modules are now pinned by the live plan for as long as it lives.
        writeBudgetBytes(UNLIMITED_BUDGET_BYTES);
        int warmups = planWarmups();
        for (int i = 0; i < warmups; i++) {
            INDArray warm = run(sd, in);
            assertClose(ref, warm, 1e-3, 1e-4, "plan A warm-up " + i);
            warm.close();
        }

        // Squeeze the budget to 1 byte and compile a different graph: every
        // module it loads drives the LRU, which may only evict unpinned modules.
        // Plan A's (and plan B's own) modules are pinned, so the pinned set
        // alone stays over budget and the pinned-over-budget path fires.
        writeBudgetBytes(ONE_BYTE_BUDGET);
        env().clearModuleResidencyEvictionCounters();
        for (int i = 0; i < 3; i++) {
            INDArray gotOther = run(other, in);
            assertClose(otherRef, gotOther, 1e-3, 1e-4, "plan B iteration " + i + " under a 1-byte budget");
            gotOther.close();
        }
        assertTrue(env().moduleResidencyPinnedOverBudgetCount() > 0,
                "pinned modules alone exceed a 1-byte budget, so the LRU must report "
                        + "pinned-over-budget instead of evicting them; " + counters());
        if (isVulkanBackend()) {
            assertTrue(Nd4j.getNativeOps().getModuleResidencyBytes(currentDevice()) > 0,
                    "pipelines pinned by the live plans must stay resident under a 1-byte budget; "
                            + counters());
        }

        // Plan A replays the very pipelines/modules it recorded: correct only
        // if none of them was destroyed by the evictions above. Had any of them
        // been evicted, the replay would have had to rebuild it, so the reload
        // counter must not move either.
        long reloadsBeforeReplay = env().moduleResidencyReloadCount();
        for (int i = 0; i < 3; i++) {
            INDArray got = run(sd, in);
            assertClose(ref, got, 1e-3, 1e-4, "plan A replay " + i + " after evictions under a 1-byte budget");
            got.close();
        }
        assertEquals(reloadsBeforeReplay, env().moduleResidencyReloadCount(),
                "plan A's pinned modules must survive the 1-byte budget, so replaying it "
                        + "rebuilds nothing; " + counters());
    }

    /**
     * Capture ownership is a per-module count of live capture handles, never a per-kernel flag:
     * every capture that bakes a module into a graph retains it for the handle that owns that
     * graph, the handle's destruction releases it, and only a count of 0 is evictable. Plan A
     * captures and is destroyed (its handle releases its holds); an equivalent plan C, whose
     * kernels are the same, then captures again. C's capture must take its own holds: under a
     * 1-byte budget C's modules stay resident and pinned, and C's replay stays correct with no
     * reload.
     *
     * <p>Both backends share device modules across plans by kernel content. Vulkan: pipelines
     * live in the device's pipeline cache, so C acquires exactly the pipelines A recorded.
     * CUDA/Triton: each device has one shared CUmodule table keyed by the kernel's content hash;
     * a segment's compile entry holds a reference to its module, and a freed plan only drops its
     * references, so under an unlimited budget A's modules stay resident and C's compile takes
     * them from the table. Either way C's compile performs zero module compiles and zero disk
     * loads and hits the resident modules ({@link Environment#moduleResidencyCompileCount()},
     * {@link Environment#moduleResidencyDiskLoadCount()},
     * {@link Environment#moduleResidencySharedHitCount()}, asserted identically on both
     * backends), and C's capture of those already-resident modules must pin them.
     */
    @Test
    @DisplayName("A plan re-captured after an equivalent plan was destroyed keeps its modules pinned")
    public void testRecapturedPlanModulesPinnedAfterEquivalentPlanDestroyed() {
        assumeTrue(hasModuleResidencyLru(),
                "module-residency LRU requires a module-compiling backend (Triton on CUDA, or Vulkan)");

        Map<String, INDArray> in = elementwiseInputs();
        NativeOps ops = Nd4j.getNativeOps();
        int device = currentDevice();
        other = buildOtherElementwiseGraph();
        INDArray otherRef = referenceOutput(other, in);
        int warmups = planWarmups();

        // Plan A: captured with no budget pressure, then destroyed.
        writeBudgetBytes(UNLIMITED_BUDGET_BYTES);
        SameDiff planA = buildElementwiseGraph(0.125);
        String planAKeys;
        float[] referenceAValues;
        try {
            INDArray refA = referenceOutput(planA, in);
            for (int i = 0; i < warmups; i++) {
                INDArray warm = run(planA, in);
                assertClose(refA, warm, 1e-3, 1e-4, "plan A warm-up " + i);
                warm.close();
            }
            Nd4j.getExecutioner().commit();
            ops.enforceModuleResidencyBudget(device); // retire transient eager pins; budget is unlimited
            planAKeys = ops.getModuleResidencyKeys(device);
            assertNotNull(planAKeys, "this backend must expose module content keys");
            // Sorted by the native diagnostic; keep duplicate hashes (a multiset).
            planAKeys = planAKeys.lines().filter(line -> line.endsWith(" pinned=1"))
                    .collect(Collectors.joining("\n"));
            assertTrue(!planAKeys.isEmpty(), "plan A must capture content-keyed modules");
            referenceAValues = refA.data().asFloat();
            refA.close();
        } finally {
            planA.close();
        }
        Nd4j.getExecutioner().commit();

        // Plan C: the same graph structure (same kernels), captured after A's handle died.
        // Give C deterministically different weights. Prepare their storage before resetting
        // counters: eager initialization is not part of compiling the equivalent DSP graph.
        sd = buildElementwiseGraph(-0.375);
        Nd4j.getExecutioner().commit();
        // Reference run, DSP compile, warm-ups and capture must reuse A's content.
        env().clearModuleResidencyEvictionCounters();
        assertEquals(0L, env().moduleResidencyCompileCount(),
                "a module-compiling backend must report its module-source counters (-1 means "
                        + "not applicable) and clear them; " + counters());
        assertEquals(0L, env().moduleResidencyDiskLoadCount(), counters());
        assertEquals(0L, env().moduleResidencySharedHitCount(), counters());
        INDArray refC = referenceOutput(sd, in);
        for (int i = 0; i < warmups; i++) {
            INDArray warm = run(sd, in);
            assertClose(refC, warm, 1e-3, 1e-4, "plan C warm-up " + i);
            warm.close();
        }
        Nd4j.getExecutioner().commit();
        ops.enforceModuleResidencyBudget(device); // same completed-recording snapshot as A
        // One assertion path for both backends: the module-source counters are shared
        // natively (Triton module table on CUDA, VulkanPipelineCache::acquire on Vulkan).
        // C's variable b holds different values than A's, which cannot affect module identity: a
        // section's external inputs (placeholders and variables) are kernel pointer
        // arguments described only by dtype/shape/strides, never values baked into the IR
        // (TritonIRBuilder_module.cpp, buildModule's external-input loop), and Vulkan binds
        // them as descriptor buffers.
        assertEquals(0L, env().moduleResidencyCompileCount(),
                "plan C's modules are content-identical to plan A's, which stay resident on the "
                        + "device, so C must compile none; " + counters());
        assertEquals(0L, env().moduleResidencyDiskLoadCount(),
                "plan C must take plan A's still-resident modules, not load them from a disk "
                        + "cache or bundle; " + counters());
        assertTrue(env().moduleResidencySharedHitCount() > 0,
                "plan C must reuse the resident modules by content; " + counters());
        String planCKeys = ops.getModuleResidencyKeys(device);
        assertNotNull(planCKeys, "this backend must expose module content keys");
        assertEquals(planAKeys, planCKeys.lines().filter(line -> line.endsWith(" pinned=1"))
                        .collect(Collectors.joining("\n")),
                "equivalent rebuilt graphs must capture the same module content hashes despite "
                        + "different external weights; " + counters());
        assertTrue(!Arrays.equals(referenceAValues, refC.data().asFloat()),
                "different external weights must change results, not be baked into the reused module");
        long pinnedByC = ops.getModuleResidencyPinnedBytes(device);
        assertTrue(pinnedByC > 0,
                "plan C's capture must pin the shared modules it baked; " + counters());
        if (!isVulkanBackend()) {
            // Graph B never captures on CUDA, so plan C is the only pin owner and B's
            // launches keep driving the LRU.
            savedCaptureMinExec = env().tritonCaptureMinExec();
            env().setTritonCaptureMinExec(NO_CAPTURE_MIN_EXEC);
        }

        // Under a 1-byte budget graph B's loads/acquires evict everything unpinned.
        writeBudgetBytes(ONE_BYTE_BUDGET);
        env().clearModuleResidencyEvictionCounters();
        for (int i = 0; i < 3; i++) {
            INDArray gotOther = run(other, in);
            assertClose(otherRef, gotOther, 1e-3, 1e-4, "graph B iteration " + i + " under a 1-byte budget");
            gotOther.close();
        }
        assertTrue(env().moduleResidencyPinnedOverBudgetCount() > 0,
                "plan C's capture holds its modules, so they alone exceed a 1-byte budget and the "
                        + "LRU must report pinned-over-budget instead of evicting them; " + counters());
        assertTrue(ops.getModuleResidencyBytes(device) > 0,
                "plan C's pinned modules must stay resident under a 1-byte budget; " + counters());
        assertTrue(ops.getModuleResidencyPinnedBytes(device) >= pinnedByC,
                "no module plan C's capture pinned may be released while C is alive; "
                        + counters());

        // Plan C replays the modules its capture baked: correct only if none was evicted, and an
        // evicted one would have had to be reloaded.
        long reloadsBeforeReplay = env().moduleResidencyReloadCount();
        for (int i = 0; i < 3; i++) {
            INDArray got = run(sd, in);
            assertClose(refC, got, 1e-3, 1e-4, "plan C replay " + i + " under a 1-byte budget");
            got.close();
        }
        assertEquals(reloadsBeforeReplay, env().moduleResidencyReloadCount(),
                "plan C's pinned modules must survive the 1-byte budget, so replaying it "
                        + "reloads nothing; " + counters());
    }

    @Test
    @DisplayName("A plan destroyed right after an async replay releases its pins once that replay completes")
    public void testPlanDestroyedAfterAsyncReplayReleasesPins() {
        assumeTrue(hasModuleResidencyLru(),
                "module-residency LRU requires a module-compiling backend (Triton on CUDA, or Vulkan)");

        sd = buildElementwiseGraph();
        other = buildOtherElementwiseGraph();
        Map<String, INDArray> in = elementwiseInputs();
        INDArray ref = referenceOutput(sd, in);
        INDArray otherRef = referenceOutput(other, in);
        NativeOps ops = Nd4j.getNativeOps();
        int device = currentDevice();

        // Establish B's exact pinned module set first. CUDA B never captures;
        // Vulkan B's replay holds a stable set of pins across these runs.
        int captureMinExec = env().tritonCaptureMinExec();
        if (!isVulkanBackend()) {
            savedCaptureMinExec = captureMinExec;
            env().setTritonCaptureMinExec(NO_CAPTURE_MIN_EXEC);
        }
        writeBudgetBytes(ONE_BYTE_BUDGET);
        runOtherAndDrain(in, otherRef, "graph B before plan A captures");
        long baselineBytes = ops.enforceModuleResidencyBudget(device);
        assertTrue(baselineBytes >= 0, "this backend must implement the explicit residency sweep");
        assertEquals(ops.getModuleResidencyPinnedBytes(device), baselineBytes, counters());
        String baselineKeys = ops.getModuleResidencyKeys(device);
        assertNotNull(baselineKeys, "this backend must expose module content keys");
        assertTrue(!baselineKeys.contains(" pinned=0"), "the 1-byte sweep must leave only pinned modules");

        // Plan A replays a live capture, so its modules are pinned.
        writeBudgetBytes(UNLIMITED_BUDGET_BYTES);
        if (!isVulkanBackend()) env().setTritonCaptureMinExec(captureMinExec);
        int warmups = planWarmups();
        for (int i = 0; i < warmups; i++) {
            INDArray warm = run(sd, in);
            assertClose(ref, warm, 1e-3, 1e-4, "plan A warm-up " + i);
            warm.close();
        }
        if (!isVulkanBackend()) {
            // Graph B never captures on CUDA, so plan A is the only pin owner
            // and B's launches keep driving the LRU.
            env().setTritonCaptureMinExec(NO_CAPTURE_MIN_EXEC);
        }

        // Under a 1-byte budget graph B's loads evict everything unpinned:
        // what stays resident is plan A's pinned set (plus B's own live set).
        writeBudgetBytes(ONE_BYTE_BUDGET);
        env().clearModuleResidencyEvictionCounters();
        runOtherAndDrain(in, otherRef, "graph B while plan A is alive");
        long bytesWithPlan = ops.enforceModuleResidencyBudget(device);
        assertEquals(ops.getModuleResidencyPinnedBytes(device), bytesWithPlan, counters());
        String keysWithPlan = ops.getModuleResidencyKeys(device);
        assertNotNull(keysWithPlan, "this backend must expose module content keys");
        assertTrue(!keysWithPlan.contains(" pinned=0"), "the 1-byte sweep must leave only pinned modules");
        assertTrue(keysWithPlan.lines().count() > baselineKeys.lines().count(),
                "plan A must add pinned modules: before=" + baselineKeys
                        + " with A=" + keysWithPlan + "; " + counters());

        // Enqueue one more replay of plan A and destroy the plan without any
        // host read of its output. Its last replay may still be executing:
        // the pins it holds must be released stream-ordered (never leaked
        // until the device context dies), and never before that work retired.
        long evictionsBeforeClose = env().moduleResidencyEvictionCount();
        Map<String, INDArray> enqueued = sd.output(in, "y");
        assertNotNull(enqueued.get("y"), "plan A produced no output");
        Map<String, Long> statsBeforeClose = null;
        if (isVulkanBackend()) {
            statsBeforeClose = planStats(other);
            assertTrue(statsBeforeClose.getOrDefault("submitDevices", 0L) >= 1,
                    "graph B's plan has no replay handle, so its stats count no device's "
                            + "teardown host waits: " + statsBeforeClose);
        }
        sd.close();
        sd = null;
        if (isVulkanBackend()) {
            // Plan teardown is handle-scoped (CUDA parity): a replay still in flight is
            // retired stream-ordered by its handle and the plan's stream is handed back without
            // a wait, so destroying the plan never makes the host wait on the device -- no
            // device-wide synchronize, no stream synchronize, no replay-idle wait. Measured with
            // teardownHostWaits, which counts only waits made inside plan/segment release,
            // replay-handle destruction and stream destruction, so host reads by any other work
            // on the device cannot mask or fake a teardown wait.
            Map<String, Long> statsAfterClose = planStats(other);
            long teardownWaits = statsAfterClose.get("teardownHostWaits")
                    - statsBeforeClose.get("teardownHostWaits");
            assertEquals(0L, teardownWaits,
                    "destroying plan A must not wait on the host for the device: " + teardownWaits
                            + " teardown host waits; " + counters());
        }

        // The work completes; graph B's next loads/acquires/submits on the
        // device are the release points, after which the 1-byte budget evicts
        // plan A's now-unpinned modules.
        Nd4j.getExecutioner().commit();
        runOtherAndDrain(in, otherRef, "graph B after plan A was destroyed");
        long bytesAfter = ops.enforceModuleResidencyBudget(device);
        assertEquals(baselineKeys, ops.getModuleResidencyKeys(device),
                "after A's async replay retires, the exact pre-A pinned module multiset must remain, "
                        + "not merely a smaller byte total; " + counters());
        assertEquals(baselineBytes, bytesAfter, counters());
        // Modules live in the device's shared table/cache on both backends, so a
        // freed plan's modules are unloaded only by the LRU: once unpinned they
        // are its victims under the 1-byte budget.
        assertTrue(env().moduleResidencyEvictionCount() > evictionsBeforeClose,
                "releasing plan A's pins under a 1-byte budget must evict its modules; "
                        + counters());
    }

    /**
     * Leak check for capture/recording module holds: closing a plan that captured (CUDA: Triton
     * CUDA graph whose capture handle retains its CUmodules; Vulkan: recorded replay whose handle
     * pins its pipelines) must release every hold, so the device's pinned module bytes return
     * exactly to the pre-plan baseline. Pinned bytes are independent of the residency budget (an
     * unlimited budget may legitimately keep unpinned modules resident); the 1-byte budget pass
     * additionally proves the released modules are really unloadable: an explicit sweep leaves
     * exactly the pre-A pinned content-key multiset, with no arbitrary last-loaded survivor.
     *
     * <p>Graph B runs before and after plan A on the same device: it is the release point for
     * stream-ordered pin releases (Vulkan polls deferred releases at replay submit; CUDA sweeps
     * newly unpinned modules at the next launch) and, on Vulkan, its own live plan keeps a
     * constant pinned set that is part of the baseline. On CUDA graph B never captures.
     */
    @Test
    @DisplayName("Closing a captured plan returns the device's pinned module bytes to the pre-plan baseline")
    public void testClosedPlanReleasesAllModulePins() {
        assumeTrue(hasModuleResidencyLru(),
                "module-residency LRU requires a module-compiling backend (Triton on CUDA, or Vulkan)");

        NativeOps ops = Nd4j.getNativeOps();
        int device = currentDevice();
        Map<String, INDArray> in = elementwiseInputs();
        other = buildOtherElementwiseGraph();
        INDArray otherRef = referenceOutput(other, in);
        int captureMinExec = env().tritonCaptureMinExec();
        if (!isVulkanBackend()) {
            savedCaptureMinExec = captureMinExec;
            env().setTritonCaptureMinExec(NO_CAPTURE_MIN_EXEC);
        }

        // Baseline: graph B warm under a 1-byte budget, every earlier release retired.
        writeBudgetBytes(ONE_BYTE_BUDGET);
        runOtherAndDrain(in, otherRef, "graph B before plan A");
        long residentBaseline = ops.enforceModuleResidencyBudget(device);
        long pinnedBaseline = ops.getModuleResidencyPinnedBytes(device);
        assertTrue(pinnedBaseline >= 0,
                "this backend must report per-device pinned module bytes; " + counters());
        assertEquals(pinnedBaseline, residentBaseline, counters());
        String baselineKeys = ops.getModuleResidencyKeys(device);
        assertNotNull(baselineKeys, "this backend must expose module content keys");
        assertTrue(!baselineKeys.contains(" pinned=0"), "the 1-byte sweep must leave only pinned modules");

        // Plan A: compiled with no budget pressure and run until it replays a live capture.
        writeBudgetBytes(UNLIMITED_BUDGET_BYTES);
        if (!isVulkanBackend()) {
            env().setTritonCaptureMinExec(captureMinExec);
        }
        int warmups = planWarmups();
        sd = buildElementwiseGraph();
        INDArray ref = referenceOutput(sd, in);
        for (int i = 0; i < warmups; i++) {
            INDArray warm = run(sd, in);
            assertClose(ref, warm, 1e-3, 1e-4, "plan A warm-up " + i);
            warm.close();
        }
        long pinnedWithPlan = ops.getModuleResidencyPinnedBytes(device);
        assertTrue(pinnedWithPlan > pinnedBaseline,
                "plan A's capture must pin its modules: pinned " + pinnedBaseline
                        + " bytes before the plan, " + pinnedWithPlan + " with it; " + counters());

        // Close A under the 1-byte budget (the release points enforce the budget they see:
        // Vulkan unpin, Triton plan free and unpin sweep), drain the device, then let graph B run
        // (capture off on CUDA) so the stream-ordered releases and the unpin sweep happen.
        writeBudgetBytes(ONE_BYTE_BUDGET);
        sd.close();
        sd = null;
        Nd4j.getExecutioner().commit();
        if (!isVulkanBackend()) {
            env().setTritonCaptureMinExec(NO_CAPTURE_MIN_EXEC);
        }
        runOtherAndDrain(in, otherRef, "graph B after plan A was closed");

        long residentAfter = ops.enforceModuleResidencyBudget(device);
        assertEquals(baselineKeys, ops.getModuleResidencyKeys(device),
                "closing A and draining its last submission must restore the exact pinned module "
                        + "content-key multiset; " + counters());
        assertEquals(pinnedBaseline, ops.getModuleResidencyPinnedBytes(device),
                "closing plan A must release every module hold its capture took: pinned "
                        + pinnedBaseline + " bytes before the plan, " + pinnedWithPlan
                        + " with it; " + counters());
        assertEquals(pinnedBaseline, residentAfter,
                "the 1-byte sweep must leave exactly the baseline's pinned bytes; " + counters());
    }

    @Test
    @DisplayName("An evicted module is rebuilt from its retained binary with correct results")
    public void testEvictedModuleRebuiltFromRetainedBinary() {
        assumeTrue(hasModuleResidencyLru(),
                "module-residency LRU requires a module-compiling backend (Triton on CUDA, or Vulkan)");

        sd = buildElementwiseGraph();
        other = buildOtherElementwiseGraph();
        Map<String, INDArray> in = elementwiseInputs();
        NativeOps ops = Nd4j.getNativeOps();

        if (isVulkanBackend()) {
            // Eager runs compile every pipeline of both graphs, then release
            // their pins when each op's replay completes.
            writeBudgetBytes(UNLIMITED_BUDGET_BYTES);
            INDArray ref = referenceOutput(sd, in);
            INDArray otherRef = referenceOutput(other, in);

            // Under a 1-byte budget each eager acquire evicts every other
            // unpinned pipeline: running graph B evicts graph A's pipelines.
            writeBudgetBytes(ONE_BYTE_BUDGET);
            env().clearModuleResidencyEvictionCounters();
            INDArray otherAgain = referenceOutput(other, in);
            assertClose(otherRef, otherAgain, 1e-5, 1e-6, "graph B eager run under a 1-byte budget");
            assertTrue(env().moduleResidencyEvictionCount() > 0,
                    "graph B's acquires must evict graph A's unpinned pipelines; " + counters());

            // Graph A again: every pipeline it needs was evicted and must be
            // rebuilt from the retained SPIR-V words, never lowered again.
            long spirvBefore = ops.getVulkanSpirvCompileCount();
            long reloadsBefore = env().moduleResidencyReloadCount();
            INDArray again = referenceOutput(sd, in);
            assertClose(ref, again, 1e-5, 1e-6, "graph A rebuilt from evicted SPIR-V");
            assertTrue(env().moduleResidencyReloadCount() > reloadsBefore,
                    "evicted pipelines must be rebuilt as reloads; " + counters());
            if (spirvBefore >= 0) {
                assertEquals(spirvBefore, ops.getVulkanSpirvCompileCount(),
                        "rebuilding an evicted pipeline must not lower MLIR to SPIR-V again; " + counters());
            }
            return;
        }

        // CUDA/Triton: under a 1-byte budget every module load evicts the other
        // unpinned modules, and a launch of an evicted kernel reloads it from
        // the binary its shared module retained (no recompilation). CUDA graph
        // capture is held off for this test so no module becomes capture-pinned:
        // every launch runs the module directly and an evicted one must be
        // reloaded. The Triton disk cache is DISABLED for the eviction phase:
        // recovery must not depend on it (before the retained binary, a reload
        // with the cache disabled, wiped or bypassed failed with KERNEL_FAILURE).
        INDArray ref = referenceOutput(sd, in);
        INDArray otherRef = referenceOutput(other, in);
        savedCaptureMinExec = env().tritonCaptureMinExec();
        env().setTritonCaptureMinExec(NO_CAPTURE_MIN_EXEC);
        final boolean savedCacheEnabled = env().tritonCacheEnabled();
        env().setTritonCacheEnabled(false);
        try {
            writeBudgetBytes(ONE_BYTE_BUDGET);
            env().clearModuleResidencyEvictionCounters();
            for (int i = 0; i < 4; i++) {
                INDArray got = run(sd, in);
                assertClose(ref, got, 1e-3, 1e-4, "graph A iteration " + i + " under a 1-byte budget");
                got.close();
                INDArray gotOther = run(other, in);
                assertClose(otherRef, gotOther, 1e-3, 1e-4, "graph B iteration " + i + " under a 1-byte budget");
                gotOther.close();
            }
            assertTrue(env().moduleResidencyEvictionCount() > 0,
                    "alternating two graphs under a 1-byte budget must evict; " + counters());
            assertTrue(env().moduleResidencyReloadCount() > 0,
                    "an evicted Triton kernel must be reloaded from its retained binary on its next launch, "
                            + "with the disk cache disabled; " + counters());
        } finally {
            env().setTritonCacheEnabled(savedCacheEnabled);
        }
    }

    @Test
    @DisplayName("Setting a tiny warn threshold fires the residency-warn diagnostic path")
    public void testWarnBytesEmitsWarning() {
        // The residency warn latch is backend-neutral natively: Triton reports
        // resident CUmodules, Vulkan reports the SPIR-V pipelines its
        // per-device VulkanPipelineCache keeps resident. Backends that compile
        // no device modules (CPU, CUDA without Triton) have nothing to report.
        assumeTrue(hasModuleResidencyLru(),
                "module-residency warn requires a module-compiling backend (Triton on CUDA, or Vulkan)");

        // Use a pure elementwise graph so the backend actually compiles a
        // device module (on CUDA the matmul-heavy graph in buildManyKernelGraph
        // routes every section to cuBLAS / native ordered execution, which
        // never goes through registerLoadedKernel and therefore never drives
        // the warn path).
        sd = buildElementwiseGraph();

        // The native warn path emits via sd_printf (libc fd 1) and DSP_DIAG.
        // Java's System.setOut only replaces the Java PrintStream — it does
        // not intercept native fd 1 writes, so we cannot observe the warning
        // message itself from Java. Instead, the native warn code path
        // increments a dedicated counter exposed through
        // TritonConfig::moduleResidencyWarnFireCount(). We reset the counter
        // here and assert it strictly increased after execution.
        clearWarnFireCount();
        long before = readWarnFireCount();

        // A 1-byte warn threshold: any module load exceeds it, so the warning
        // path must fire.
        writeWarnBytes(TINY_WARN_BYTES);

        enableDsp(sd);
        // Two passes to make sure the warning happens during load and
        // any subsequent retention-check pass.
        Map<String, INDArray> in = elementwiseInputs();
        sd.output(in, "y");
        sd.output(in, "y");

        long after = readWarnFireCount();
        assertTrue(after > before,
                "expected the module-residency warn path to fire at least once "
                        + "after compiling with a tiny warn threshold; "
                        + "warnFireCount before=" + before + " after=" + after
                        + " (warnBytes=" + TINY_WARN_BYTES + ")");
    }

    private static long readWarnFireCount() {
        return env().tritonModuleResidencyWarnFireCount();
    }

    private static void clearWarnFireCount() {
        env().clearTritonModuleResidencyWarnFireCount();
    }
}
