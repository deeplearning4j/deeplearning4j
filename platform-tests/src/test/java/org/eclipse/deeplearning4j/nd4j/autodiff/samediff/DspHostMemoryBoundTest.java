/*
 *  ******************************************************************************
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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.Map;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Invariant: compiling and running many small, distinct SameDiff graphs under DSP keeps host RSS
 * bounded. Each graph's native plan and compile memory is released when its SameDiff closes, so
 * host physical memory growth across a run of small graphs must plateau after an initial warm-up,
 * not keep climbing with every additional graph.
 *
 * <p>Reproduces, at a scale that runs in seconds, the shape KvCacheGradientContractTest hit at
 * full scale: every parameterized case builds its own {@code SameDiff}, runs first- and
 * second-order gradients under DSP, and (unlike that test) closes the graph through
 * try-with-resources, so this test isolates the close()-time release path from GC timing.</p>
 *
 * <p>{@link #hostRssStaysBoundedAcrossManyDroppedGraphsWithoutClose} covers the complementary
 * case — the exact pattern {@code KvCacheGradientContractTest} used before it was fixed to close
 * its graphs: every graph is dropped without calling {@code close()}. That case is not bounded by
 * this class's own test, nor by {@code NativePlanCacheOwner}'s close()-time release; each distinct
 * shape still forces a fresh Triton/LLVM/NVRTC compile on
 * {@code TritonGraphBackend_compile.cu}'s parallel compile workers, and it is that compile, not
 * the small graph itself, that must not leave host RSS growing per graph.</p>
 */
@Slf4j
public class DspHostMemoryBoundTest {

    private static final int GRAPH_COUNT = 20;
    private static final int WARMUP_GRAPHS = 3;
    /** Total host RSS growth allowed across every graph after warm-up. */
    private static final long MAX_POST_WARMUP_GROWTH_BYTES = 64L * 1024 * 1024;

    @Test
    @Timeout(value = 10, unit = TimeUnit.MINUTES)
    public void hostRssStaysBoundedAcrossManySmallDistinctGraphs() {
        long[] deltas = new long[GRAPH_COUNT];

        for (int i = 0; i < GRAPH_COUNT; i++) {
            long before = Pointer.physicalBytes();
            runOneDistinctGradientGraph(i);
            Nd4j.getExecutioner().commit();
            long after = Pointer.physicalBytes();
            deltas[i] = after - before;
            log.info("DspHostMemoryBoundTest: graph {} host physicalBytes delta={} bytes (before={} after={})",
                    i, deltas[i], before, after);
        }

        long postWarmupGrowth = 0;
        for (int i = WARMUP_GRAPHS; i < GRAPH_COUNT; i++) {
            postWarmupGrowth += deltas[i];
        }
        log.info("DspHostMemoryBoundTest: total post-warmup ({} graphs) host RSS growth={} bytes, bound={} bytes",
                GRAPH_COUNT - WARMUP_GRAPHS, postWarmupGrowth, MAX_POST_WARMUP_GROWTH_BYTES);

        assertTrue(postWarmupGrowth <= MAX_POST_WARMUP_GROWTH_BYTES,
                "host RSS grew " + postWarmupGrowth + " bytes across the " + (GRAPH_COUNT - WARMUP_GRAPHS)
                        + " graphs run after warm-up, exceeding the " + MAX_POST_WARMUP_GROWTH_BYTES
                        + " byte bound; each closed graph's native plan and compiled DSP artifacts "
                        + "must be released on close() instead of accumulating per graph");
    }

    /**
     * Builds and closes one small SameDiff graph whose shape is distinct from every other
     * iteration's (so each one dispatches to, and compiles, its own DSP plan), running both a
     * first-order and a second-order gradient under the default DSP config before closing.
     */
    private void runOneDistinctGradientGraph(int index) {
        long dim = 4 + index;
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.var("x", Nd4j.rand(DataType.FLOAT, dim, dim));

            // First order: y = sum(x^3), dy/dx = 3x^2.
            SDVariable y = x.mul(x).mul(x).sum();
            sd.setLossVariables(y);
            Map<String, INDArray> firstOrder = sd.calculateGradients(Collections.emptyMap(), "x");
            assertNotNull(firstOrder.get("x"), "first-order gradient missing for graph " + index);

            // Second order: differentiate the (symbolic, still-differentiable) first derivative
            // again, forcing a second, distinct DSP-compiled execution on the same SameDiff.
            SDVariable dydx = x.mul(x).mul(3.0);
            SDVariable secondLoss = dydx.mul(dydx).sum();
            sd.setLossVariables(secondLoss);
            Map<String, INDArray> secondOrder = sd.calculateGradients(Collections.emptyMap(), "x");
            assertNotNull(secondOrder.get("x"), "second-order gradient missing for graph " + index);
        }
    }

    /** Matches SameDiffNativePlanCacheReleaseTest#reclaim: force and await collection of abandoned owners. */
    private static final int RECLAIM_ATTEMPTS = 20;

    /**
     * A dropped (never-closed) SameDiff's native plan cache is reclaimed only once the JVM GC
     * collects the abandoned {@code SameDiff}/{@code NativePlanCacheOwner} and
     * {@code DeallocatorService} runs its cleanup — see {@code NativePlanCacheOwner.create()}'s
     * {@code LowMemoryReclaim.reclaimIfLow()} call and {@code SameDiffNativePlanCacheReleaseTest
     * #reclaim(NativeOps, int, long, int)}, which uses the identical
     * {@code System.gc(); flushCollectedReferences()} retry loop against device free memory.
     * Without forcing collection here, this test would measure GC timing (an uncollected but
     * not leaked owner), not a real leak.
     */
    private static void forceAbandonedPlanCacheReclaim() {
        for (int attempt = 0; attempt < RECLAIM_ATTEMPTS; attempt++) {
            System.gc();
            Nd4j.getDeallocatorService().flushCollectedReferences();
            try {
                Thread.sleep(20);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return;
            }
        }
    }

    @Test
    @Timeout(value = 10, unit = TimeUnit.MINUTES)
    public void hostRssStaysBoundedAcrossManyDroppedGraphsWithoutClose() {
        long[] deltas = new long[GRAPH_COUNT];

        for (int i = 0; i < GRAPH_COUNT; i++) {
            long before = Pointer.physicalBytes();
            runOneDistinctGradientGraphWithoutClosing(i);
            Nd4j.getExecutioner().commit();
            forceAbandonedPlanCacheReclaim();
            long after = Pointer.physicalBytes();
            deltas[i] = after - before;
            log.info("DspHostMemoryBoundTest(noClose): graph {} host physicalBytes delta={} bytes (before={} after={})",
                    i, deltas[i], before, after);
        }

        long postWarmupGrowth = 0;
        for (int i = WARMUP_GRAPHS; i < GRAPH_COUNT; i++) {
            postWarmupGrowth += deltas[i];
        }
        log.info("DspHostMemoryBoundTest(noClose): total post-warmup ({} graphs) host RSS growth={} bytes, bound={} bytes",
                GRAPH_COUNT - WARMUP_GRAPHS, postWarmupGrowth, MAX_POST_WARMUP_GROWTH_BYTES);

        assertTrue(postWarmupGrowth <= MAX_POST_WARMUP_GROWTH_BYTES,
                "host RSS grew " + postWarmupGrowth + " bytes across the " + (GRAPH_COUNT - WARMUP_GRAPHS)
                        + " graphs run after warm-up, none of them closed (the KvCacheGradientContractTest "
                        + "pattern), exceeding the " + MAX_POST_WARMUP_GROWTH_BYTES + " byte bound; a dropped, "
                        + "never-closed graph's own native plan cache is expected to survive until it is "
                        + "collected, but the DSP compile triggered by its distinct shape must not leave host "
                        + "RSS growing per graph regardless of whether the graph itself is ever closed");
    }

    /**
     * Builds one small SameDiff graph whose shape is distinct from every other iteration's and
     * never calls {@code close()} on it, the exact pattern {@code KvCacheGradientContractTest}
     * used for its per-case {@code SameDiff sd = SameDiff.create()} fields before it was fixed to
     * close every graph it creates.
     */
    private void runOneDistinctGradientGraphWithoutClosing(int index) {
        long dim = 104 + index;
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.rand(DataType.FLOAT, dim, dim));

        SDVariable y = x.mul(x).mul(x).sum();
        sd.setLossVariables(y);
        Map<String, INDArray> firstOrder = sd.calculateGradients(Collections.emptyMap(), "x");
        assertNotNull(firstOrder.get("x"), "first-order gradient missing for graph " + index);

        SDVariable dydx = x.mul(x).mul(3.0);
        SDVariable secondLoss = dydx.mul(dydx).sum();
        sd.setLossVariables(secondLoss);
        Map<String, INDArray> secondOrder = sd.calculateGradients(Collections.emptyMap(), "x");
        assertNotNull(secondOrder.get("x"), "second-order gradient missing for graph " + index);
        // Deliberately not closed: sd becomes unreachable when this method returns.
    }

    /**
     * Invariant: when a single frozen DSP plan (fixed placeholder shapes, zero plan switches)
     * contains data-dependent internal shapes followed by downstream view ops (e.g. Piper VITS
     * duration-predicted {@code mel_frames} feeding HiFi-GAN {@code conv1d}/{@code deconv2d} ->
     * {@code reshape}/{@code squeeze}/{@code permute}), replacing a producer's cached output array
     * on shape drift must retire the old owning {@code DataBuffer} once downstream views update
     * instead of permanently orphaning it in {@code planOwnedArrays_}.
     */
    @Test
    @Timeout(value = 5, unit = TimeUnit.MINUTES)
    public void hostRssStaysBoundedAcrossDataDependentShapeChangesWithDownstreamView() {
        final int iterations = 20;
        final int warmup = 3;
        final long cols = 1024L;
        final long[] rowCycle = {4096L, 3072L, 5120L, 2560L, 4608L, 6144L, 3584L};

        try (SameDiff sd = SameDiff.create()) {
            SDVariable shapeVec = sd.placeHolder("shapeVec", DataType.INT64, 2);
            SDVariable filled = sd.fill("filled", shapeVec, DataType.FLOAT, 1.5);
            SDVariable added = filled.add("added", 0.5);
            // Downstream view op sharing `added`'s DataBuffer: on each subsequent iteration with a
            // different row count, `added` runs before `viewed` and sees `viewed` still holding
            // the previous iteration's view of `added`'s old DataBuffer.
            SDVariable viewed = added.reshape(-1, 512);
            SDVariable scaled = viewed.mul("scaled", 2.0);
            SDVariable out = scaled.sum("out");

            long rssAfterWarmup = 0L;
            long rssFinal = 0L;
            for (int i = 0; i < iterations; i++) {
                long rows = rowCycle[i % rowCycle.length];
                try (INDArray shapeArr = Nd4j.createFromArray(new long[]{rows, cols})) {
                    Map<String, INDArray> res = sd.output(Collections.singletonMap("shapeVec", shapeArr), out.name());
                    try (INDArray outArr = res.get(out.name())) {
                        assertNotNull(outArr, "missing output at iteration " + i);
                        double expected = (double) rows * cols * 4.0;
                        assertEquals(expected, outArr.getDouble(0), expected * 1e-4,
                                "numeric mismatch at iteration " + i + " (rows=" + rows + ")");
                    }
                }
                Nd4j.getExecutioner().commit();
                long rss = Pointer.physicalBytes();
                log.info("DspHostMemoryBoundTest(dynamicView): iter={} rows={} physicalBytes={}MB",
                        i, rows, rss / (1024L * 1024L));
                if (i == warmup - 1) {
                    rssAfterWarmup = rss;
                }
                rssFinal = rss;
            }

            long growth = rssFinal - rssAfterWarmup;
            log.info("DspHostMemoryBoundTest(dynamicView): post-warmup ({} iters) physicalBytes growth={}MB (bound={}MB)",
                    iterations - warmup, growth / (1024L * 1024L), MAX_POST_WARMUP_GROWTH_BYTES / (1024L * 1024L));
            assertTrue(growth <= MAX_POST_WARMUP_GROWTH_BYTES,
                    "host RSS grew " + (growth / (1024L * 1024L)) + "MB across " + (iterations - warmup)
                            + " data-dependent shape changes on a single frozen plan (bound "
                            + (MAX_POST_WARMUP_GROWTH_BYTES / (1024L * 1024L)) + "MB); old owning slot buffers "
                            + "shared with previous-step downstream views must be retired via deferredSlotDeletes_");
        }
    }
}
