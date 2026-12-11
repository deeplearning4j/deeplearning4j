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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.LongPointer;
import org.junit.jupiter.api.MethodOrderer;
import org.junit.jupiter.api.Order;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestMethodOrder;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.serde.SDZSerializer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.OpaqueDataBuffer;

import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * In-tree repro for the kompile embedding-lane CUDA 700 (task #57):
 * bge-base-en-v1.5 DSP warmup at [32 x 512] under the production flag set
 * fails with "slot 579 (xw_plus_b) ... transformAny(...) cached kernel failed
 * cudaStreamSynchronize error code [700]" and poisons the CUDA context.
 *
 * Root cause chain: the warmup's dot_product_attention_v2 materializes
 * [32,12,512,512] fp32 scores (402MB per layer). When device memory is
 * already consumed (in production: the LFM2-extract model loaded and resident
 * FIRST, then bge loaded after), those allocations OOM and take
 * CudaMemoryPool::allocateFailover. On non-peer device pairs the managed
 * fallback used to prefetch on the DEFAULT stream — unordered against the
 * consuming kernels — so demand paging raced kernel access and surfaced as
 * error 700 at arbitrary downstream sync points.
 *
 * {@link #testBgeWarmupFailoverUnderMemoryPressure()} reproduces that
 * mechanism deterministically: it ballasts the device below one attention
 * scores allocation so the warmup MUST route through allocateFailover —
 * no second model required, pressure source is irrelevant to the bug.
 *
 * The model is an external artifact (~/.kompile/models/bge-base-en-v1.5) —
 * the test SKIPS when absent, so CI without the model is unaffected.
 *
 * Run with the production flags (they arrive as system properties):
 *   mvn test -Dbackend.artifactId=nd4j-cuda-12.9 -Dtest='Dsp700BgeWarmupReproTest' \
 *     -Dnd4j.triton.graphCapture=true -Dnd4j.triton.compileAll=true \
 *     -Dnd4j.triton.sectionFusion=true -Dnd4j.triton.consolidatedArgTable=true \
 *     -Dnd4j.triton.argDirtyTracking=true -Dnd4j.triton.tf32=true \
 *     -Dnd4j.cublas.tf32=true -Dnd4j.cublas.captureWorkspace=1 \
 *     -Dnd4j.dsp.batchedGemm=true -Dnd4j.dsp.freezeMergeSegments=true \
 *     -Dnd4j.optimizer.enabled=true -Dnd4j.optimizer.fp16=true
 *
 * Model variant via -Dbge.model.file (default model.opt.sdz; plain model.sdz
 * gives the optimizer-on/off discriminator).
 */
@Slf4j
@Tag("manual-repro")
@TestMethodOrder(MethodOrderer.OrderAnnotation.class)
public class Dsp700BgeWarmupReproTest {

    private static final String MODEL_DIR =
            System.getProperty("bge.model.dir",
                    System.getProperty("user.home") + "/.kompile/models/bge-base-en-v1.5");
    private static final String MODEL_FILE = System.getProperty("bge.model.file", "model.opt.sdz");
    private static final int BATCH = Integer.getInteger("bge.batch", 32);
    private static final int SEQ = Integer.getInteger("bge.seq", 512);
    // Bounded shape for the deterministic failover method — small enough that the
    // whole DSP plan fits on-device, so ONLY the ballast forces the failover path.
    private static final int P_BATCH = Integer.getInteger("bge.pressure.batch", 8);
    private static final int P_SEQ = Integer.getInteger("bge.pressure.seq", 256);
    // bge-base attention head count — sizes the scores tensor the warmup materializes.
    private static final int HEADS = 12;

    /**
     * The failover-concept repro (deterministic, bounded, runs on any box with the
     * model): a SMALL-shape plan that comfortably fits the device, then ballast
     * free device memory below one attention-scores allocation so the warmup's
     * attention temps are FORCED through CudaMemoryPool::allocateFailover
     * (OOM -> managed host-resident fallback), consumed by async GEMMs, and
     * freed through the event-deferred direct-free path. Green means the whole
     * OOM -> failover -> consume -> deferred-free lifecycle is ordered — the run
     * completes or fails with a clean OOM, never error 700. This is the
     * mechanism the production LFM-then-bge sequence triggers: any prior
     * resident model is just ballast with extra steps.
     */
    @Test
    @Order(1)
    public void testBgeWarmupFailoverUnderMemoryPressure() throws Exception {
        logDeviceMemory("pressure: start");
        // Closed at the end: an unclosed graph keeps its plan's slot buffers on every device its
        // slots were placed on until a GC happens to run, and the next test starts on top of them.
        try (SameDiff sd = loadModelOrSkip()) {
            logDeviceMemory("pressure: model loaded");
            runUnderMemoryPressure(sd);
            logDeviceMemory("pressure: ballast released");
        }
        logDeviceMemory("pressure: graph closed");
    }

    private void runUnderMemoryPressure(SameDiff sd) {
        Map<String, INDArray> feed = buildFeed(sd, P_BATCH, P_SEQ);

        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        // Ballast the device that holds the model, so the warmup's allocations next to its weights fail over.
        int device = weightDevice(sd);
        DeviceMemoryManager.getInstance().switchDevice(device, "Dsp700BgeWarmupReproTest", "ballast the weights' device");

        long scoresBytes = 4L * P_BATCH * HEADS * P_SEQ * P_SEQ;
        long targetFree = Math.min(256L * 1024 * 1024, scoresBytes / 2);

        // DEVICE-ONLY ballast (allocateBoth=false): INDArray ballast drags a host
        // primary along with every device chunk, which trips JavaCPP's
        // maxPhysicalBytes guard long before the device fills.
        List<OpaqueDataBuffer> ballast = new ArrayList<>();
        try {
            long deviceLimit = Nd4j.getEnvironment().getDeviceLimit(device);
            long free = nativeOps.getDeviceFreeMemory(device);
            long capRemaining = deviceLimit > 0
                    ? Math.max(0L, deviceLimit - Nd4j.getEnvironment().getDeviceCounter(device))
                    : free;
            long effectiveFree = Math.min(free, capRemaining);
            log.info("device {} free before ballast: {} MB (capRemaining={} MB, target < {} MB, scores alloc = {} MB)",
                    device, free >> 20, capRemaining >> 20, targetFree >> 20, scoresBytes >> 20);
            // Adaptive chunking: big strides far from the target, small ones close to
            // it, bounded by BOTH physical free VRAM and remaining per-device MemoryCounter
            // cap so a large chunk does not overshoot the cap and fail over early while
            // leaving more than scoresBytes of cap headroom.
            while (effectiveFree > targetFree + 8L * 1024 * 1024) {
                long chunkBytes = Math.max(8L * 1024 * 1024,
                        Math.min(256L * 1024 * 1024, effectiveFree - targetFree - 4L * 1024 * 1024));
                long counterBefore = Nd4j.getEnvironment().getDeviceCounter(device);
                ballast.add(OpaqueDataBuffer.allocateDataBuffer(chunkBytes / 4, DataType.FLOAT, false));
                long nextFree = nativeOps.getDeviceFreeMemory(device);
                long nextCounter = Nd4j.getEnvironment().getDeviceCounter(device);
                long nextCapRemaining = deviceLimit > 0
                        ? Math.max(0L, deviceLimit - nextCounter)
                        : nextFree;
                long counterGain = nextCounter - counterBefore;
                if (nextFree >= free - chunkBytes / 2 && counterGain < chunkBytes / 2) {
                    log.info("ballast chunk ({} MB) did not reduce device free ({} MB -> {} MB) or cap remaining ({} MB -> {} MB) — stopping",
                            chunkBytes >> 20, free >> 20, nextFree >> 20, capRemaining >> 20, nextCapRemaining >> 20);
                    break;
                }
                free = nextFree;
                capRemaining = nextCapRemaining;
                effectiveFree = Math.min(free, capRemaining);
            }
            log.info("device {} free after {} ballast chunks: {} MB (capRemaining={} MB)",
                    device, ballast.size(), free >> 20, capRemaining >> 20);
            // Failover engages via ANY of three triggers: hard OOM (free < one scores alloc),
            // the pool's proactive soft limit (≤2% physical free), or the per-device native
            // memory cap enforced by DeviceMemoryManager (MemoryCounter::validateDevice routes
            // allocations that would exceed deviceLimit off-device before touching VRAM).
            long total = nativeOps.getDeviceTotalMemory(device);
            boolean softLimitRegion = total > 0 && free < total / 50; // ≤2% free
            long deviceCounter = Nd4j.getEnvironment().getDeviceCounter(device);
            boolean deviceCapRegion = deviceLimit > 0 && (deviceLimit - deviceCounter) < scoresBytes;
            assertTrue(free < scoresBytes || softLimitRegion || deviceCapRegion,
                    "ballast failed to push free memory (" + (free >> 20) + " MB) below one scores " +
                            "allocation (" + (scoresBytes >> 20) + " MB), into the soft-limit region, or " +
                            "to the device cap (counter=" + (deviceCounter >> 20) + " MB, limit=" +
                            (deviceLimit >> 20) + " MB) — failover path not exercised");

            execTwice(sd, feed, "under-pressure");
        } finally {
            for (OpaqueDataBuffer b : ballast) {
                try {
                    // closeBuffer, not raw NativeOps.dbClose: the raw call frees the memory but never
                    // takes it off DeviceMemoryManager's tally, which then reads the device as full.
                    b.closeBuffer();
                } catch (Throwable t) {
                    log.warn("ballast close failed: {}", t.toString());
                }
            }
        }
    }

    /**
     * Production-shape repro ([32 x 512], kompile embedding lane). The plan may shard
     * across both cards; runs that showed tens of GB of host-resident failover overflow
     * and a slow warmup did so while the 24 GB card had ~23 GB free, so the overflow is
     * memory the placement and failover did not see as available, not this plan's size.
     * The bug this guards against poisons the context with error 700 within the first
     * two failover events; a clean physical-memory-limit abort is a CAPACITY result,
     * not the bug.
     */
    @Test
    @Order(2)
    public void testBgeWarmupShape32x512() throws Exception {
        logDeviceMemory("clean-box: start");
        try (SameDiff sd = loadModelOrSkip()) {
            logDeviceMemory("clean-box: model loaded");
            logWeightDevices(sd, "clean-box");
            Map<String, INDArray> feed = buildFeed(sd, BATCH, SEQ);
            execTwice(sd, feed, "clean-box");
        }
        logDeviceMemory("clean-box: graph closed");
    }

    /**
     * Per-device driver free memory, memory-pool used/reserved bytes and process-wide device
     * counters, plus the native dbClose outcome counters: what each test boundary leaves resident.
     */
    private static void logDeviceMemory(String stage) {
        NativeOps ops = Nd4j.getNativeOps();
        StringBuilder line = new StringBuilder("[DEVICE_MEMORY ").append(stage).append(']');
        for (int d = 0; d < ops.getAvailableDevices(); d++) {
            try (LongPointer used = new LongPointer(1); LongPointer reserved = new LongPointer(1)) {
                ops.getMemoryPoolStats(d, used, reserved);
                line.append(String.format(" dev%d{free=%dMB poolUsed=%dMB poolReserved=%dMB counter=%dMB}", d,
                        ops.getDeviceFreeMemory(d) >> 20, used.get() >> 20, reserved.get() >> 20,
                        Nd4j.getEnvironment().getDeviceCounter(d) >> 20));
            }
        }
        try (LongPointer stats = new LongPointer(9)) {
            ops.dbCloseGetDiagnostics(stats);
            line.append(String.format(" dbClose{total=%d constant=%d alreadyClosed=%d notOwner=%d deleted=%d "
                            + "freed=%dMB}", stats.get(0), stats.get(2), stats.get(3), stats.get(5), stats.get(7),
                    stats.get(8) >> 20));
        }
        log.info(line.toString());
    }

    /** How many bytes of the graph's constants and variables live on each device. */
    private static void logWeightDevices(SameDiff sd, String label) {
        Map<Integer, Long> mb = new TreeMap<>();
        weightBytesByDevice(sd).forEach((device, bytes) -> mb.put(device, bytes >> 20));
        log.info("[{}] weight MB by device: {}", label, mb);
    }

    /** The device holding most of the graph's constant and variable bytes. */
    private static int weightDevice(SameDiff sd) {
        Map<Integer, Long> bytesByDevice = weightBytesByDevice(sd);
        assertTrue(!bytesByDevice.isEmpty(), "the model has no weights on any device");
        return Collections.max(bytesByDevice.entrySet(), Map.Entry.comparingByValue()).getKey();
    }

    private static Map<Integer, Long> weightBytesByDevice(SameDiff sd) {
        Map<Integer, Long> bytesByDevice = new TreeMap<>();
        for (SDVariable variable : sd.variables()) {
            if (variable.getVariableType() != VariableType.CONSTANT
                    && variable.getVariableType() != VariableType.VARIABLE) continue;
            INDArray arr = variable.getArr();
            if (arr == null || arr.isEmpty()) continue;
            Integer device = Nd4j.getAffinityManager().getDeviceForArray(arr);
            bytesByDevice.merge(device != null ? device : -1, arr.length() * arr.dataType().width(), Long::sum);
        }
        return bytesByDevice;
    }

    private SameDiff loadModelOrSkip() throws Exception {
        File model = new File(MODEL_DIR, MODEL_FILE);
        assumeTrue(model.isFile(), "bge model not present: " + model);
        log.info("Loading {} ({} MB)", model, model.length() / (1024 * 1024));
        // model.opt.sdz / model.sdz are ZIP archives (SDZSerializer), not single-file SDNB.
        return SDZSerializer.load(model, false);
    }

    private Map<String, INDArray> buildFeed(SameDiff sd, int batch, int seq) {
        Map<String, INDArray> feed = new LinkedHashMap<>();
        for (String in : sd.inputs()) {
            DataType dt = sd.getVariable(in).dataType();
            // Token-style inputs: ids get a small nonzero id, masks get ones —
            // all-zero masks degenerate attention and hide nothing.
            INDArray arr;
            String lower = in.toLowerCase();
            if (lower.contains("mask")) {
                arr = Nd4j.ones(dt, batch, seq);
            } else if (lower.contains("type")) {
                arr = Nd4j.zeros(dt, batch, seq);
            } else {
                arr = Nd4j.valueArrayOf(new long[]{batch, seq}, 101, dt); // [CLS]-ish id
            }
            feed.put(in, arr);
            log.info("feed '{}' dtype={} shape=[{}, {}]", in, dt, batch, seq);
        }
        return feed;
    }

    /** Exec twice: warmup/compile+capture, then the replay-path exec. */
    private void execTwice(SameDiff sd, Map<String, INDArray> feed, String label) {
        List<String> outputs = sd.outputs();
        for (int i = 0; i < 2; i++) {
            long t0 = System.currentTimeMillis();
            Map<String, INDArray> out = sd.output(feed, outputs);
            try {
                long ms = System.currentTimeMillis() - t0;
                if (i == 0) {
                    DynamicShapePlan plan = sd.getOrCreateSession().getDynamicShapePlanExecutor().getCurrentPlan();
                    log.info("[{}] placement after exec #0: {}", label,
                            plan != null ? plan.getDeviceAssignmentSummary() : "no plan");
                    logDeviceMemory(label + ": after exec #0");
                }
                INDArray first = out.values().iterator().next();
                double mean = first.meanNumber().doubleValue();
                log.info("[{}] exec #{} OK in {} ms — out shape={} mean={}", label, i, ms,
                        Arrays.toString(first.shape()), mean);
                assertTrue(Double.isFinite(mean), "[" + label + "] exec #" + i + " produced non-finite mean");
            } finally {
                out.values().forEach(INDArray::close);
            }
        }
    }
}
