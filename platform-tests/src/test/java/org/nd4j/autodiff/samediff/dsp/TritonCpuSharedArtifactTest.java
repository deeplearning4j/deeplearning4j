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

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.LaneUnderTest;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.loss.LossReduce;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.eclipse.deeplearning4j.nd4j.NativeKernelReference;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;
import static org.nd4j.autodiff.samediff.dsp.TritonCpuLaneAssertions.assertRanInTritonCpu;

/**
 * Ownership of the Triton-CPU lane's compiled segments (graph/gpu/TritonCpuGraphBackend.cpp).
 *
 * <p>TritonCpuGraphBackend is a process-wide singleton whose cache is keyed by slot range, plan
 * shape key and kernelspec::segmentEmissionIdentity, with no segment instance in the key, so two
 * plans with the same graph share one compiled program. The cache only shares; each plan segment
 * owns the programs it compiled (GraphSegment::compiledGraphBackendArtifact, CPU-MLIR's model).
 * Programs are immutable, and everything an execution mutates is owned by that execution:
 * <ul>
 *   <li>stage scratch is allocated per invocation (CPU-MLIR's runtime-bytes model), never stored in
 *       the shared program;</li>
 *   <li>invalidateCache() only stops future sharing; a segment that already compiled keeps running
 *       its own programs, exactly;</li>
 *   <li>each compiled range's SCRATCH arguments are rebased onto the segment-wide scratch list
 *       (TritonGraphBackend_compile.cu's scratchBase);</li>
 *   <li>slots a range declines lane-locally (a TILED_DOT matmul, cpuMatmulContractionRejection) run
 *       in slot order between the compiled stages through the plan's NativeSlotExecutor.</li>
 * </ul>
 * Every case checks parity against the same graph run natively with DSP disabled.
 */
@Slf4j
@Tag("dsp")
public class TritonCpuSharedArtifactTest {

    /** The rows the graphs of this class compile in Triton CPU (matmul runs natively). */
    private static final List<String> GRAPH_ROWS = List.of("tanh", "mul_scalar", "multiply", "sigmoid",
            "mean_sqerr_loss", "absolute_difference_loss");
    private static final int THREADS = 4;
    private static final int STEPS_PER_THREAD = 25;

    private boolean savedCompileAll;

    private static boolean isTritonAvailable() {
        try {
            return Nd4j.getNativeOps().isTritonAvailable();
        } catch (Throwable t) {
            return false;
        }
    }

    private static boolean isNativeBackend() {
        String backend = Nd4j.getBackend().getClass().getName().toLowerCase();
        return backend.contains("native") || backend.contains("cpu");
    }

    @BeforeEach
    void setUp() {
        assumeTrue(isNativeBackend(), "the Triton-CPU lane exists only on the CPU backend");
        assumeTrue(isTritonAvailable(), "Triton unavailable on this build");
        savedCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        Nd4j.getEnvironment().setTritonCompileAll(true);
    }

    @AfterEach
    void tearDown() {
        Nd4j.getEnvironment().setTritonCompileAll(savedCompileAll);
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    // ─── Graphs ────────────────────────────────────────────────────────────────

    /**
     * Elementwise chain plus a loss reduction (a LOSS_REDUCTION row's finished-pass scalars live in
     * stage scratch) whose scalar scales the prediction again.
     */
    private static SameDiff lossScaledGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 16);
        SDVariable label = sd.placeHolder("label", DataType.FLOAT, 4, 16);
        SDVariable pred = sd.math().tanh("t", x).mul("pred", 2.0);
        SDVariable loss = sd.loss().meanSquaredError("loss", label, pred, null,
                LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT);
        pred.mul("out", loss);
        return sd;
    }

    /**
     * Two compiled ranges separated by a FLOAT matmul. A default (non-SERIAL_FMA) FLOAT matmul is a
     * TILED_DOT contraction, which this lane declines lane-locally, so the segment runs it natively
     * between the two ranges. Each range ends in a loss reduction with a different pass count
     * (SUM folds one pass; MEAN_BY_NONZERO_WEIGHT_COUNT folds the sum and the weight count), so the
     * second range's scratch is larger than the first's -- without rebasing, the second range would
     * address the first range's smaller buffer.
     */
    private static SameDiff twoRangeGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 16);
        SDVariable label1 = sd.placeHolder("label1", DataType.FLOAT, 4, 16);
        SDVariable w = sd.placeHolder("w", DataType.FLOAT, 16, 8);
        SDVariable label2 = sd.placeHolder("label2", DataType.FLOAT, 4, 8);
        SDVariable p1 = sd.math().tanh("t1", x).mul("p1", 2.0);
        SDVariable l1 = sd.loss().absoluteDifference("l1", label1, p1, null, LossReduce.SUM);
        SDVariable mm = sd.mmul("mm", p1, w);
        SDVariable p2 = sd.nn().sigmoid("s2", mm).mul("p2", l1);
        sd.loss().meanSquaredError("l2", label2, p2, null, LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT);
        return sd;
    }

    private static Map<String, INDArray> lossScaledFeeds(long seed) {
        Map<String, INDArray> feeds = new LinkedHashMap<>();
        Nd4j.getRandom().setSeed(seed);
        feeds.put("x", Nd4j.rand(DataType.FLOAT, 4, 16).subi(0.5).muli(4.0));
        feeds.put("label", Nd4j.rand(DataType.FLOAT, 4, 16));
        return Collections.unmodifiableMap(feeds);
    }

    private static Map<String, INDArray> twoRangeFeeds(long seed) {
        Map<String, INDArray> feeds = new LinkedHashMap<>();
        Nd4j.getRandom().setSeed(seed);
        feeds.put("x", Nd4j.rand(DataType.FLOAT, 4, 16).subi(0.5).muli(4.0));
        feeds.put("label1", Nd4j.rand(DataType.FLOAT, 4, 16));
        feeds.put("w", Nd4j.rand(DataType.FLOAT, 16, 8).subi(0.5));
        feeds.put("label2", Nd4j.rand(DataType.FLOAT, 4, 8));
        return Collections.unmodifiableMap(feeds);
    }

    // ─── Helpers ───────────────────────────────────────────────────────────────

    /** The graph run natively with DSP disabled: the parity reference. Not thread-safe (global flag). */
    private static Map<String, INDArray> runNative(SameDiff sd, Map<String, INDArray> feeds, String... outputs) {
        boolean prevDsp = InferenceSession.isDynamicShapePlanEnabled();
        try {
            InferenceSession.setDynamicShapePlanEnabled(false);
            Map<String, INDArray> result = new LinkedHashMap<>();
            // The native kernels (helpers off): with helpers on, sigmoid is oneDNN's eltwise_logistic.
            for (Map.Entry<String, INDArray> e : NativeKernelReference.compute(() -> sd.output(feeds, outputs)).entrySet())
                result.put(e.getKey(), e.getValue().dup());
            return result;
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(prevDsp);
        }
    }

    private static SameDiff tritonPlan(SameDiff sd) {
        sd.setGraphExecutionMode(GraphExecutionMode.TRITON);
        return sd;
    }

    /** True when {@code a} and {@code b} agree in shape and dtype and, for FLOAT storage, in every element's raw
     *  bits; false otherwise, which sends the pair to the central comparison. */
    private static boolean sameBits(INDArray a, INDArray b) {
        if (a.dataType() != DataType.FLOAT || b.dataType() != DataType.FLOAT || !a.equalShapes(b)) return false;
        float[] left = a.dup('c').data().asFloat();
        float[] right = b.dup('c').data().asFloat();
        for (int i = 0; i < left.length; i++) {
            if (Float.floatToRawIntBits(left[i]) != Float.floatToRawIntBits(right[i])) return false;
        }
        return true;
    }

    /** The first output of {@code actual} that is not native's, or null. Native's own bits sit inside any bound the
     *  catalog declares, so only an output that differs reaches the central lane comparison: native's bits, or the
     *  bound declared for {@link #GRAPH_ROWS} on the Triton lane (ADR-0184 decision 5). */
    private static String mismatch(Map<String, INDArray> expected, Map<String, INDArray> actual) {
        for (Map.Entry<String, INDArray> e : expected.entrySet()) {
            INDArray act = actual.get(e.getKey());
            if (act == null) return "missing output '" + e.getKey() + "'";
            if (sameBits(e.getValue(), act)) continue;
            try {
                KernelCatalogComparison.assertLaneMatchesNative(LaneUnderTest.TRITON, GRAPH_ROWS,
                        "output '" + e.getKey() + "' vs native", e.getValue(), act);
            } catch (AssertionError failure) {
                return failure.getMessage();
            }
        }
        return null;
    }

    private static void assertParity(String context, Map<String, INDArray> expected, Map<String, INDArray> actual) {
        String failure = mismatch(expected, actual);
        assertTrue(failure == null, context + ": " + failure);
    }

    private static String causeChain(Throwable t) {
        StringBuilder sb = new StringBuilder();
        for (Throwable c = t; c != null; c = c.getCause()) {
            if (sb.length() > 0) sb.append(" <- ");
            sb.append(c.getClass().getSimpleName()).append(": ").append(c.getMessage());
        }
        return sb.toString();
    }

    // ─── Two plans sharing one artifact, executed concurrently ─────────────────

    @Test
    public void testConcurrentPlansSharingOneArtifactMatchNative() throws Exception {
        final String[] outputs = {"out", "loss"};
        // Each worker owns its own plan (its own SameDiff) and its own inputs; all plans have
        // the same graph and shapes, so they resolve to the one cached Triton-CPU artifact.
        List<SameDiff> plans = new ArrayList<>();
        List<Map<String, INDArray>> feeds = new ArrayList<>();
        List<Map<String, INDArray>> expected = new ArrayList<>();
        for (int t = 0; t < THREADS; t++) {
            Map<String, INDArray> f = lossScaledFeeds(1000 + t);
            feeds.add(f);
            expected.add(runNative(lossScaledGraph(), f, outputs));
            SameDiff plan = tritonPlan(lossScaledGraph());
            // Serial warmup compiles (or reuses) the shared artifact before the race.
            assertParity("warmup plan " + t, expected.get(t), plan.output(f, outputs));
            plans.add(plan);
        }
        for (int t = 1; t < THREADS; t++) {
            assertTrue(mismatch(expected.get(0), expected.get(t)) != null,
                    "test fixture error: worker inputs must produce different results, or a shared "
                            + "scratch could not be told apart from a correct run");
        }

        ExecutorService pool = Executors.newFixedThreadPool(THREADS);
        CountDownLatch start = new CountDownLatch(1);
        CountDownLatch done = new CountDownLatch(THREADS);
        AtomicInteger wrong = new AtomicInteger();
        AtomicInteger errors = new AtomicInteger();
        List<String> firstFailures = Collections.synchronizedList(new ArrayList<>());
        try {
            for (int t = 0; t < THREADS; t++) {
                final int worker = t;
                pool.submit(() -> {
                    try {
                        start.await();
                        for (int step = 0; step < STEPS_PER_THREAD; step++) {
                            try {
                                String failure = mismatch(expected.get(worker),
                                        plans.get(worker).output(feeds.get(worker), outputs));
                                if (failure != null) {
                                    wrong.incrementAndGet();
                                    if (firstFailures.size() < 8)
                                        firstFailures.add("worker " + worker + " step " + step + ": " + failure);
                                }
                            } catch (Exception e) {
                                errors.incrementAndGet();
                                if (firstFailures.size() < 8)
                                    firstFailures.add("worker " + worker + " step " + step + ": " + causeChain(e));
                            }
                        }
                        try {
                            assertRanInTritonCpu(plans.get(worker), "worker " + worker + " plan");
                        } catch (AssertionError e) {
                            errors.incrementAndGet();
                            firstFailures.add(e.getMessage());
                        }
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                    } finally {
                        done.countDown();
                    }
                });
            }
            start.countDown();
            assertTrue(done.await(300, TimeUnit.SECONDS), "workers did not finish within 300s");
        } finally {
            pool.shutdownNow();
            for (SameDiff plan : plans) plan.close();
        }
        assertEquals(0, errors.get(), "executions failed: " + firstFailures);
        assertEquals(0, wrong.get(), "executions diverged from native (shared execution state): " + firstFailures);
    }

    // ─── Two compiled ranges with different scratch around a native matmul ──────

    @Test
    public void testNativeTiledDotMatmulBetweenRangesAndScratchRebasingMatchNative() {
        final String[] outputs = {"p2", "l1", "l2"};
        Map<String, INDArray> feeds = twoRangeFeeds(77);
        Map<String, INDArray> expected = runNative(twoRangeGraph(), feeds, outputs);

        SameDiff sd = tritonPlan(twoRangeGraph());
        try {
            // Run with helpers off so the native TILED_DOT matmul gap between the two Triton ranges
            // uses the same framework contraction order as runNative().
            NativeKernelReference.compute(() -> {
                for (int i = 0; i < 4; i++) {
                    assertParity("iteration " + i, expected, sd.output(feeds, outputs));
                }
                return null;
            });
            assertRanInTritonCpu(sd, "two-range graph");

            // The matmul must be handled inside the Triton-CPU segment (either compiled directly or
            // dispatched via NativeSlotExecutor) alongside the compiled Triton ranges around it.
            DspHandle handle = sd.dsp();
            boolean matmulHandledInTriton = false;
            int compiledInTriton = 0;
            StringBuilder audits = new StringBuilder();
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                String json = handle.segmentCompilationAudit(i);
                audits.append("segment ").append(i).append(" [").append(backend).append("]: ").append(json).append('\n');
                if (!TritonCpuLaneAssertions.TRITON_CPU.equals(backend) || json == null || json.isEmpty()) continue;
                JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
                for (JsonElement entry : audit.getAsJsonArray("operations")) {
                    JsonObject op = entry.getAsJsonObject();
                    boolean wasCompiled = op.get("wasCompiled").getAsBoolean();
                    if (wasCompiled) compiledInTriton++;
                    if ("matmul".equals(op.get("opName").getAsString())
                            && (wasCompiled || op.get("isNativeHandled").getAsBoolean()))
                        matmulHandledInTriton = true;
                }
            }
            assertTrue(matmulHandledInTriton,
                    "fixture did not reach the path under test: the TILED_DOT matmul was neither compiled nor "
                            + "natively handled in a Triton-CPU segment. Audits:\n" + audits);
            assertTrue(compiledInTriton >= 2,
                    "expected compiled Triton ranges around the matmul. Audits:\n" + audits);
        } finally {
            sd.close();
        }
    }

    // ─── invalidateCache() racing executions ───────────────────────────────────

    @Test
    public void testInvalidateCacheRacingExecutionNeverCorruptsOrCrashes() throws Exception {
        final String[] outputs = {"out", "loss"};
        List<Map<String, INDArray>> feeds = new ArrayList<>();
        List<Map<String, INDArray>> expected = new ArrayList<>();
        for (int t = 0; t < THREADS; t++) {
            Map<String, INDArray> f = lossScaledFeeds(2000 + t);
            feeds.add(f);
            expected.add(runNative(lossScaledGraph(), f, outputs));
        }

        ExecutorService pool = Executors.newFixedThreadPool(THREADS + 1);
        CountDownLatch start = new CountDownLatch(1);
        CountDownLatch workersDone = new CountDownLatch(THREADS);
        AtomicBoolean stop = new AtomicBoolean(false);
        AtomicInteger correct = new AtomicInteger();
        AtomicInteger wrong = new AtomicInteger();
        AtomicInteger errors = new AtomicInteger();
        AtomicInteger invalidations = new AtomicInteger();
        List<String> failures = Collections.synchronizedList(new ArrayList<>());
        try {
            // The process-wide cache only shares compiled programs; each plan segment owns the
            // programs it compiled. Invalidating the cache -- before, during or between a plan's
            // compile and its executions -- must never fail or change any execution.
            pool.submit(() -> {
                try {
                    start.await();
                    while (!stop.get()) {
                        Nd4j.getNativeOps().invalidateTritonCache();
                        invalidations.incrementAndGet();
                        Thread.yield();
                    }
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            });
            for (int t = 0; t < THREADS; t++) {
                final int worker = t;
                pool.submit(() -> {
                    SameDiff plan = tritonPlan(lossScaledGraph());
                    try {
                        start.await();
                        for (int step = 0; step < STEPS_PER_THREAD; step++) {
                            try {
                                String failure = mismatch(expected.get(worker), plan.output(feeds.get(worker), outputs));
                                if (failure == null) {
                                    correct.incrementAndGet();
                                } else {
                                    wrong.incrementAndGet();
                                    if (failures.size() < 8)
                                        failures.add("worker " + worker + " step " + step + ": " + failure);
                                }
                            } catch (Exception e) {
                                errors.incrementAndGet();
                                if (failures.size() < 8)
                                    failures.add("worker " + worker + " step " + step + ": " + causeChain(e));
                            }
                        }
                        try {
                            assertRanInTritonCpu(plan, "worker " + worker + " plan");
                        } catch (AssertionError e) {
                            errors.incrementAndGet();
                            failures.add(e.getMessage());
                        }
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                    } finally {
                        plan.close();
                        workersDone.countDown();
                    }
                });
            }
            start.countDown();
            assertTrue(workersDone.await(300, TimeUnit.SECONDS), "workers did not finish within 300s");
        } finally {
            stop.set(true);
            pool.shutdown();
            assertTrue(pool.awaitTermination(30, TimeUnit.SECONDS), "invalidator did not stop");
        }
        // The cache is empty now; a fresh plan must compile and match again.
        SameDiff after = tritonPlan(lossScaledGraph());
        try {
            assertParity("after the race warmup", expected.get(0), after.output(feeds.get(0), outputs));
            assertParity("after the race replay", expected.get(0), after.output(feeds.get(0), outputs));
            assertRanInTritonCpu(after, "plan built after the race");
        } finally {
            after.close();
        }
        log.info("invalidate race: {} correct executions, {} invalidations", correct.get(), invalidations.get());
        assertTrue(invalidations.get() > 0, "the invalidator never ran");
        assertEquals(0, errors.get(), "executions failed under cache invalidation: " + failures);
        assertEquals(0, wrong.get(), "executions produced wrong values under cache invalidation: " + failures);
        assertEquals(THREADS * STEPS_PER_THREAD, correct.get(), "every execution must complete and match native");
    }
}
