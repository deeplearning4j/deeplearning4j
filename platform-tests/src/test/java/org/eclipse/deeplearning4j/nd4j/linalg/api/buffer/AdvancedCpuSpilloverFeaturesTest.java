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

package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.bytedeco.javacpp.Pointer;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KVCacheHostOffloader;
import org.eclipse.deeplearning4j.llm.generation.kvcache.PagedKVCache;
import org.eclipse.deeplearning4j.llm.generation.kvcache.PerLayerKVPolicy;
import org.eclipse.deeplearning4j.llm.generation.kvcache.PerLayerPagedKVCache;
import org.eclipse.deeplearning4j.llm.generation.kvcache.TieredKVCacheManager;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanCompiler;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.execution.ForwardExecutionDAG;
import org.nd4j.autodiff.samediff.execution.ForwardExecutionDAGBuilder;
import org.nd4j.autodiff.samediff.execution.SpilloverExecutionCostModel;
import org.nd4j.autodiff.samediff.execution.SpilloverExecutionPolicy;
import org.nd4j.autodiff.samediff.internal.memory.ArrayCacheMemoryMgr;
import org.nd4j.autodiff.samediff.serde.MmapWeightLoader;
import org.nd4j.autodiff.samediff.serde.SameDiffSerializer;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.buffer.HybridDataBuffer;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.DeviceAwareOpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.nativeblas.OpaqueDataBuffer;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * End-to-end verification of the three advanced multi-device spillover features across
 * CUDA+CPU, Vulkan+CPU, and CPU backends:
 * <ol>
 *   <li>Zero-copy {@code mmap} host-only weight backing ({@link MmapWeightLoader} and
 *       {@link SameDiffSerializer#loadWithMmapSpillover(File, long, long)})</li>
 *   <li>Cost-model-driven GPU layer streaming + async H2D weight prefetch vs. local CPU compute
 *       ({@link SpilloverExecutionCostModel} in {@code CpuSpilloverSubPlanRunner})</li>
 *   <li>True host-only paged KV-cache block swapping &amp; async prefetch
 *       ({@link KVCacheHostOffloader}, {@link PagedKVCache}, {@link PerLayerPagedKVCache},
 *       {@link TieredKVCacheManager})</li>
 * </ol>
 */
public class AdvancedCpuSpilloverFeaturesTest extends BaseNd4jTestWithBackends {

    @Override
    public char ordering() {
        return 'c';
    }

    private static boolean isPrimaryGpuBackend() {
        AffinityManager affinity = Nd4j.getAffinityManager();
        if (affinity == null || affinity.getNumberOfDevices() <= 0) {
            return false;
        }
        int dev = affinity.getDeviceForCurrentThread();
        return affinity.getDeviceType(dev).isGpu();
    }

    private static void requireGpuWithCpuSpillover() {
        assumeTrue(isPrimaryGpuBackend(), "Test requires a GPU primary backend (CUDA or Vulkan)");
        assumeTrue(DeviceAwareOpExecutioner.isCpuExecutionAvailable(),
                "Test requires secondary CPU execution backend (libnd4jcpu)");
    }

    private static Path writeRawFloatMatrix(float[] values) throws IOException {
        Path tmp = Files.createTempFile("nd4j-mmap-weight-", ".bin");
        ByteBuffer buf = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.nativeOrder());
        for (float v : values) {
            buf.putFloat(v);
        }
        buf.flip();
        try (FileChannel ch = FileChannel.open(tmp, StandardOpenOption.WRITE, StandardOpenOption.TRUNCATE_EXISTING)) {
            while (buf.hasRemaining()) {
                ch.write(buf);
            }
        }
        return tmp;
    }

    private static void assertClose(INDArray expected, INDArray actual, double tol, String label) {
        assertNotNull(actual, label + " must not be null");
        assertEquals(expected.rank(), actual.rank(), label + " rank mismatch");
        for (int d = 0; d < expected.rank(); d++) {
            assertEquals(expected.size(d), actual.size(d), label + " dim " + d + " mismatch");
        }
        double[] exp = expected.toDoubleVector();
        double[] act = actual.toDoubleVector();
        double maxDiff = 0.0;
        for (int i = 0; i < exp.length; i++) {
            double diff = Math.abs(exp[i] - act[i]);
            if (diff > maxDiff) {
                maxDiff = diff;
            }
        }
        assertTrue(maxDiff <= tol, label + " maxAbsDiff=" + maxDiff + " > tol=" + tol);
    }

    /**
     * Feature 1A: Zero-copy mmap weight backing allocates 0 GPU VRAM, preserves CPU ownership,
     * stays valid after the source FileChannel closes, executes directly in DSP CPU spillover
     * stages with exact parity, and closes cleanly without double-free.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMmapWeightZeroVramAndDspExecution(Nd4jBackend backend) throws IOException {
        int dim = 64;
        float[] rawW1 = new float[dim * dim];
        for (int i = 0; i < rawW1.length; i++) {
            rawW1[i] = ((i % 29) - 14) * 0.02f;
        }
        Path weightFile = writeRawFloatMatrix(rawW1);

        DeviceMemoryManager dmm = DeviceMemoryManager.getInstance();
        int activeDev = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        DeviceDescriptor gpuDesc = isPrimaryGpuBackend()
                ? Nd4j.getAffinityManager().getDeviceDescriptor(activeDev)
                : null;

        INDArray wMmap = null;
        INDArray w0 = null;
        INDArray w2 = null;
        INDArray x = null;
        INDArray refOut = null;
        try {
            long gpuBefore = gpuDesc != null ? dmm.getAllocatedMemory(gpuDesc) : 0L;
            wMmap = MmapWeightLoader.mapFile(weightFile, new long[]{dim, dim}, DataType.FLOAT, 'c', true);
            long gpuAfter = gpuDesc != null ? dmm.getAllocatedMemory(gpuDesc) : 0L;

            // Zero GPU VRAM allocated for mmap weight; allocationDevice & ownerDevice are CPU
            assertEquals(gpuBefore, gpuAfter, "mmap weight must allocate 0 bytes of GPU VRAM");
            OpaqueDataBuffer opaque = wMmap.data().opaqueBuffer();
            assertNotNull(opaque);
            assertEquals(DeviceType.CPU, opaque.allocationDevice().getDeviceType(),
                    "mmap OpaqueDataBuffer allocationDevice must be CPU");
            if (wMmap.data().isHybrid()) {
                HybridDataBuffer hybrid = wMmap.data().asHybrid();
                assertEquals(DeviceType.CPU, hybrid.getOwnerDevice().getDeviceType(),
                        "mmap HybridDataBuffer ownerDevice must be CPU");
            }

            // Direct host read parity
            float[] readBack = wMmap.toFloatVector();
            for (int i = 0; i < rawW1.length; i++) {
                assertEquals(rawW1[i], readBack[i], 0.0f, "mmap element " + i + " mismatch");
            }

            // Build 3-stage graph: x @ w0 (GPU) -> @ wMmap (CPU spillover) -> @ w2 (GPU)
            Nd4j.getRandom().setSeed(12345L);
            w0 = Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.1f);
            w2 = Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.1f);
            x = Nd4j.randn(DataType.FLOAT, 8, dim).muli(0.5f);

            // Compute pure reference
            INDArray w1Ref = Nd4j.create(rawW1, new long[]{dim, dim}, 'c');
            try {
                INDArray r0 = x.mmul(w0);
                INDArray r1 = r0.mmul(w1Ref);
                refOut = r1.mmul(w2);
                r0.close();
                r1.close();
            } finally {
                w1Ref.close();
            }

            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.placeHolder("x", DataType.FLOAT, -1, dim);
            SDVariable vW0 = sd.var("w0", w0);
            SDVariable vW1 = sd.var("w1_mmap", wMmap);
            SDVariable vW2 = sd.var("w2", w2);
            SDVariable h0 = sd.linalg().mmul("h0", xVar, vW0);
            SDVariable h1 = sd.linalg().mmul("h1", h0, vW1);
            SDVariable out = sd.linalg().mmul("out", h1, vW2);

            ForwardExecutionDAG dag = new ForwardExecutionDAGBuilder(sd).buildForwardDAG(Collections.singleton(out.name()));
            DynamicShapePlan plan = DynamicShapePlanCompiler.compile(sd, dag, Collections.singleton(out.name()));

            if (isPrimaryGpuBackend() && DeviceAwareOpExecutioner.isCpuExecutionAvailable()) {
                Map<Integer, Long> budgets = new LinkedHashMap<>();
                budgets.put(activeDev, 64L * 1024 * 1024);
                budgets.put(DynamicShapePlan.CPU_SPILLOVER_DEVICE_ID, 256L * 1024 * 1024);
                plan.assignDevices(budgets, false);
                assertTrue(plan.hasCpuSpilloverSlots(),
                        "DSP plan consuming mmap CPU weight must classify its consumer op to CPU_SPILLOVER_DEVICE_ID");
            }

            try (SpilloverExecutionCostModel.ConfigScope scope = SpilloverExecutionCostModel.scoped(
                    SpilloverExecutionCostModel.builder()
                            .policy(SpilloverExecutionPolicy.COMPUTE_ON_CPU)
                            .build());
                 ArrayCacheMemoryMgr mmgr = new ArrayCacheMemoryMgr();
                 DynamicShapePlanExecutor exec = new DynamicShapePlanExecutor(sd, mmgr)) {
                Map<String, INDArray> res = exec.execute(plan, Collections.singletonMap("x", x));
                INDArray actual = res.get(out.name());
                try {
                    assertClose(refOut, actual, 1e-3, "mmap DSP output");
                    if (isPrimaryGpuBackend() && DeviceAwareOpExecutioner.isCpuExecutionAvailable()) {
                        assertTrue(exec.getCpuSpilloverStageExecutionCount() >= 1,
                                "mmap stage must execute on CPU spillover backend");
                        assertEquals(DeviceType.CPU, wMmap.data().asHybrid().getOwnerDevice().getDeviceType(),
                                "mmap weight must remain CPU-owned after execution");
                    }
                } finally {
                    if (actual != null && !actual.wasClosed()) {
                        actual.close();
                    }
                }
            }
        } finally {
            if (refOut != null && !refOut.wasClosed()) refOut.close();
            if (x != null && !x.wasClosed()) x.close();
            if (w2 != null && !w2.wasClosed()) w2.close();
            if (w0 != null && !w0.wasClosed()) w0.close();
            if (wMmap != null && !wMmap.wasClosed()) wMmap.close();
            Files.deleteIfExists(weightFile);
        }
    }

    /**
     * Feature 1B: {@link SameDiffSerializer#loadWithMmapSpillover(File, long, long)} places weights
     * up to the GPU VRAM budget on GPU and maps overflow weights zero-copy from disk as CPU-owned
     * mmap tensors, producing exact numerical parity on reload + execution.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSameDiffSerializerMmapSpilloverUnderVramBudget(Nd4jBackend backend) throws IOException {
        // 512x512 float32 = 1 MiB each -> both exceed APPEND_THRESHOLD_BYTES (1 MiB) and are stored as raw appended blobs
        int dim = 512;
        long oneWeightBytes = (long) dim * dim * Float.BYTES; // 1,048,576 bytes
        Path modelPath = Files.createTempFile("nd4j-mmap-spillover-model-", ".sdnb");
        File modelFile = modelPath.toFile();

        Nd4j.getRandom().setSeed(777L);
        INDArray w1Arr = Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.05f);
        INDArray w2Arr = Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.05f);
        INDArray x = Nd4j.randn(DataType.FLOAT, 4, dim).muli(0.5f);
        INDArray expected = null;
        try {
            INDArray tmpH = x.mmul(w1Arr);
            expected = tmpH.mmul(w2Arr);
            tmpH.close();

            SameDiff orig = SameDiff.create();
            SDVariable px = orig.placeHolder("x", DataType.FLOAT, -1, dim);
            SDVariable pw1 = orig.var("w1", w1Arr);
            SDVariable pw2 = orig.var("w2", w2Arr);
            SDVariable h = orig.linalg().mmul("h", px, pw1);
            SDVariable y = orig.linalg().mmul("y", h, pw2);
            SameDiffSerializer.save(orig, modelFile, true, Collections.emptyMap());

            // Budget allows exactly 1 weight (1 MiB) on GPU; the second 1 MiB weight MUST spill to mmap on CPU!
            SameDiff loaded = SameDiffSerializer.loadWithMmapSpillover(modelFile, oneWeightBytes, oneWeightBytes / 2);
            INDArray lw1 = loaded.getVariable("w1").getArr();
            INDArray lw2 = loaded.getVariable("w2").getArr();
            assertNotNull(lw1);
            assertNotNull(lw2);

            if (isPrimaryGpuBackend()) {
                DeviceType d1 = lw1.data().asHybrid().getOwnerDevice().getDeviceType();
                DeviceType d2 = lw2.data().asHybrid().getOwnerDevice().getDeviceType();
                boolean oneGpuOneCpu = (d1.isGpu() && d2 == DeviceType.CPU) || (d2.isGpu() && d1 == DeviceType.CPU);
                assertTrue(oneGpuOneCpu,
                        "Expected 1 GPU weight + 1 CPU mmap overflow weight under 1 MiB budget, got w1=" + d1 + ", w2=" + d2);
            }

            // Execute reloaded model through DSP with CPU spillover and verify exact parity
            ForwardExecutionDAG dag = new ForwardExecutionDAGBuilder(loaded).buildForwardDAG(Collections.singleton(y.name()));
            DynamicShapePlan plan = DynamicShapePlanCompiler.compile(loaded, dag, Collections.singleton(y.name()));
            if (isPrimaryGpuBackend() && DeviceAwareOpExecutioner.isCpuExecutionAvailable()) {
                int activeDev = Nd4j.getAffinityManager().getDeviceForCurrentThread();
                Map<Integer, Long> budgets = new LinkedHashMap<>();
                budgets.put(activeDev, 64L * 1024 * 1024);
                budgets.put(DynamicShapePlan.CPU_SPILLOVER_DEVICE_ID, 256L * 1024 * 1024);
                plan.assignDevices(budgets, false);
                assertTrue(plan.hasCpuSpilloverSlots(), "Reloaded model must have CPU spillover slots for mmap weight");
            }

            try (ArrayCacheMemoryMgr mmgr = new ArrayCacheMemoryMgr();
                 DynamicShapePlanExecutor exec = new DynamicShapePlanExecutor(loaded, mmgr)) {
                Map<String, INDArray> outMap = exec.execute(plan, Collections.singletonMap("x", x));
                INDArray actual = outMap.get(y.name());
                try {
                    assertClose(expected, actual, 2e-3, "SameDiffSerializer mmap spillover output");
                } finally {
                    if (actual != null && !actual.wasClosed()) {
                        actual.close();
                    }
                }
            }
        } finally {
            if (expected != null && !expected.wasClosed()) expected.close();
            x.close();
            w1Arr.close();
            w2Arr.close();
            Files.deleteIfExists(modelPath);
        }
    }

    /**
     * Feature 2: Cost-model-driven GPU layer streaming + async H2D weight prefetch vs. local CPU compute.
     * Verifies that on GPU+CPU backends:
     * <ul>
     *   <li>Small-batch decode ({@code batch=1}) executes CPU-weight stage locally on {@code libnd4jcpu}.</li>
     *   <li>Large-batch prefill ({@code batch=512}) automatically switches to {@code STREAM_TO_GPU},
     *       prefetches CPU weights asynchronously overlapped with GPU stage 0, runs repeatedly across
     *       multiple invocations without lifecycle errors, leaves original CPU weights CPU-owned,
     *       and matches exact GPU reference output.</li>
     *   <li>Tight {@code gpuStagingBudgetBytes} forces fallback back to {@code COMPUTE_ON_CPU}.</li>
     * </ul>
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCostModelDecodeOnCpuVsPrefillStreamToGpuWithAsyncPrefetch(Nd4jBackend backend) {
        requireGpuWithCpuSpillover();

        int dim = 256;
        int activeDev = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        Nd4j.getRandom().setSeed(4242L);

        INDArray w0Gpu = Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.05f);
        INDArray w2Gpu = Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.05f);
        INDArray w1Ref = Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.05f);
        INDArray w1Cpu;
        try (OpaqueDataBuffer.CpuSpilloverScope ignored = OpaqueDataBuffer.enterCpuSpilloverAllocationScope()) {
            w1Cpu = Nd4j.createUninitialized(DataType.FLOAT, dim, dim);
            DataBuffer dstBuf = w1Cpu.data();
            w1Ref.data().asHybrid().ensureAvailableOn(DeviceDescriptor.cpu());
            long bytes = (long) dim * dim * Float.BYTES;
            Pointer.memcpy(
                    dstBuf.opaqueBuffer().primaryBuffer(),
                    w1Ref.data().opaqueBuffer().primaryBuffer(),
                    bytes);
            dstBuf.opaqueBuffer().backendOwner().nativeOps().dbTickHostWrite(dstBuf.opaqueBuffer());
            dstBuf.asHybrid().setOwnerDevice(DeviceDescriptor.cpu());
        }

        INDArray xDecode = Nd4j.randn(DataType.FLOAT, 1, dim).muli(0.5f);
        INDArray xPrefill = Nd4j.randn(DataType.FLOAT, 512, dim).muli(0.5f);
        INDArray refDecode = null;
        INDArray refPrefill = null;
        try {
            INDArray d0 = xDecode.mmul(w0Gpu);
            INDArray d1 = d0.mmul(w1Ref);
            refDecode = d1.mmul(w2Gpu);
            d0.close();
            d1.close();

            INDArray p0 = xPrefill.mmul(w0Gpu);
            INDArray p1 = p0.mmul(w1Ref);
            refPrefill = p1.mmul(w2Gpu);
            p0.close();
            p1.close();

            SameDiff sd = SameDiff.create();
            SDVariable px = sd.placeHolder("x", DataType.FLOAT, -1, dim);
            SDVariable vw0 = sd.var("w0_gpu", w0Gpu);
            SDVariable vw1 = sd.var("w1_cpu", w1Cpu);
            SDVariable vw2 = sd.var("w2_gpu", w2Gpu);
            SDVariable h0 = sd.linalg().mmul("h0", px, vw0);
            SDVariable h1 = sd.linalg().mmul("h1", h0, vw1);
            SDVariable y = sd.linalg().mmul("y", h1, vw2);

            ForwardExecutionDAG dag = new ForwardExecutionDAGBuilder(sd).buildForwardDAG(Collections.singleton(y.name()));
            DynamicShapePlan plan = DynamicShapePlanCompiler.compile(sd, dag, Collections.singleton(y.name()));
            Map<Integer, Long> budgets = new LinkedHashMap<>();
            budgets.put(activeDev, 128L * 1024 * 1024);
            budgets.put(DynamicShapePlan.CPU_SPILLOVER_DEVICE_ID, 256L * 1024 * 1024);
            plan.assignDevices(budgets, false);
            assertTrue(plan.hasCpuSpilloverSlots(), "Plan must assign w1_cpu stage to CPU_SPILLOVER_DEVICE_ID");

            // 1. AUTO cost model on decode (batch=1) -> must choose COMPUTE_ON_CPU
            SpilloverExecutionCostModel autoModel = SpilloverExecutionCostModel.builder()
                    .policy(SpilloverExecutionPolicy.AUTO)
                    .asyncPrefetchEnabled(true)
                    .build();

            try (SpilloverExecutionCostModel.ConfigScope scope = SpilloverExecutionCostModel.scoped(autoModel);
                 ArrayCacheMemoryMgr mmgr = new ArrayCacheMemoryMgr();
                 DynamicShapePlanExecutor exec = new DynamicShapePlanExecutor(sd, mmgr)) {

                Map<String, INDArray> decodeOut = exec.execute(plan, Collections.singletonMap("x", xDecode));
                INDArray yDecode = decodeOut.get(y.name());
                try {
                    assertClose(refDecode, yDecode, 1e-3, "decode AUTO output");
                    assertEquals(1L, exec.getCpuSpilloverStageExecutionCount(),
                            "Decode batch=1 must execute locally on CPU");
                    assertEquals(0L, exec.getStreamedGpuSpilloverStageExecutionCount(),
                            "Decode batch=1 must NOT stream to GPU");
                } finally {
                    if (yDecode != null && !yDecode.wasClosed()) yDecode.close();
                }

                // 2. Same AUTO cost model on prefill (batch=512) -> must choose STREAM_TO_GPU + async prefetch
                // Run twice to verify steady-state rebinding of temporary GPU staging buffers!
                for (int run = 1; run <= 2; run++) {
                    Map<String, INDArray> prefillOut = exec.execute(plan, Collections.singletonMap("x", xPrefill));
                    INDArray yPrefill = prefillOut.get(y.name());
                    try {
                        assertClose(refPrefill, yPrefill, 2e-3, "prefill AUTO streamed run " + run);
                    } finally {
                        if (yPrefill != null && !yPrefill.wasClosed()) yPrefill.close();
                    }
                }
                assertEquals(2L, exec.getStreamedGpuSpilloverStageExecutionCount(),
                        "Both prefill runs must stream CPU weight stage to GPU");
                assertEquals(2L, exec.getAsyncPrefetchHitCount(),
                        "Both prefill runs must hit async H2D weight prefetch overlapped with GPU stage 0");
                assertTrue(exec.getTotalStreamedWeightBytes() >= 2L * dim * dim * Float.BYTES,
                        "Streamed weight bytes counter must reflect both staged transfers");
                // Original CPU weight must NEVER be migrated or mutated
                assertEquals(DeviceType.CPU, w1Cpu.data().asHybrid().getOwnerDevice().getDeviceType(),
                        "Original CPU weight must remain CPU-owned after GPU streaming");
            }

            // 3. Staging budget too small for w1_cpu -> must cleanly fall back to COMPUTE_ON_CPU even on prefill
            SpilloverExecutionCostModel tightBudgetModel = SpilloverExecutionCostModel.builder()
                    .policy(SpilloverExecutionPolicy.AUTO)
                    .gpuStagingBudgetBytes(1024L)
                    .build();
            try (SpilloverExecutionCostModel.ConfigScope scope = SpilloverExecutionCostModel.scoped(tightBudgetModel);
                 ArrayCacheMemoryMgr mmgr = new ArrayCacheMemoryMgr();
                 DynamicShapePlanExecutor exec = new DynamicShapePlanExecutor(sd, mmgr)) {
                Map<String, INDArray> tightOut = exec.execute(plan, Collections.singletonMap("x", xPrefill));
                INDArray yTight = tightOut.get(y.name());
                try {
                    assertClose(refPrefill, yTight, 2e-3, "prefill tight staging budget CPU fallback");
                    assertEquals(1L, exec.getCpuSpilloverStageExecutionCount(),
                            "Weight exceeding gpuStagingBudgetBytes must stay on CPU");
                    assertEquals(0L, exec.getStreamedGpuSpilloverStageExecutionCount(),
                            "Must not stream when weight exceeds gpuStagingBudgetBytes");
                } finally {
                    if (yTight != null && !yTight.wasClosed()) yTight.close();
                }
            }
        } finally {
            if (refDecode != null && !refDecode.wasClosed()) refDecode.close();
            if (refPrefill != null && !refPrefill.wasClosed()) refPrefill.close();
            xDecode.close();
            xPrefill.close();
            w0Gpu.close();
            w1Ref.close();
            w1Cpu.close();
            w2Gpu.close();
        }
    }

    /**
     * Feature 3A: True host-only KV-cache offloading (0 GPU VRAM, CPU-owned host buffers) and
     * vLLM-style {@code swapOutSequence} / {@code prefetchSwappedSequenceAsync} / {@code swapInSequence}
     * under full GPU block pool exhaustion, verifying exact bit-for-bit K/V preservation across
     * physical block reuse.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPagedKVCacheHostOnlyOffloadAndSequenceSwapUnderFullPool(Nd4jBackend backend) {
        int blockSize = 4;
        int numKvHeads = 2;
        int headDim = 8;
        int maxSeqLen = 16; // 4 blocks per sequence
        // maxBatchSize=2, poolSizeFactor=0.5 -> total 4 blocks = capacity for ONLY 1 full 16-token sequence!
        DeviceMemoryManager dmm = DeviceMemoryManager.getInstance();
        int activeDev = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        DeviceDescriptor gpuDesc = isPrimaryGpuBackend()
                ? Nd4j.getAffinityManager().getDeviceDescriptor(activeDev)
                : null;

        try (PagedKVCache cache = new PagedKVCache(2, maxSeqLen, numKvHeads, headDim, blockSize, DataType.FLOAT, 0.5)) {
            assertEquals(4, cache.getNumBlocks(), "Pool must have exactly 4 blocks");

            long gpuBeforeOffloader = gpuDesc != null ? dmm.getAllocatedMemory(gpuDesc) : 0L;
            try (KVCacheHostOffloader offloader = new KVCacheHostOffloader(
                    blockSize, numKvHeads, headDim, DataType.FLOAT, 16, 4)) {
                long gpuAfterOffloader = gpuDesc != null ? dmm.getAllocatedMemory(gpuDesc) : 0L;
                assertEquals(gpuBeforeOffloader, gpuAfterOffloader,
                        "KVCacheHostOffloader pre-allocated host buffers must consume 0 bytes of GPU VRAM");

                Nd4j.getRandom().setSeed(9001L);
                INDArray seq0K = Nd4j.randn(DataType.FLOAT, 1, 16, numKvHeads, headDim);
                INDArray seq0V = Nd4j.randn(DataType.FLOAT, 1, 16, numKvHeads, headDim);
                INDArray seq1K = Nd4j.randn(DataType.FLOAT, 1, 16, numKvHeads, headDim).addi(5.0f);
                INDArray seq1V = Nd4j.randn(DataType.FLOAT, 1, 16, numKvHeads, headDim).subi(5.0f);

                try {
                    // Fill GPU pool completely with Sequence 0 (uses all 4 blocks)
                    cache.append(0, seq0K, seq0V);
                    assertEquals(0, cache.getNumFreeBlocks(), "Sequence 0 must exhaust all 4 GPU blocks");

                    long gpuBeforeSwapOut = gpuDesc != null ? dmm.getAllocatedMemory(gpuDesc) : 0L;
                    // Swap Sequence 0 out to CPU RAM -> frees all 4 GPU blocks!
                    int freed = cache.swapOutSequence(0, offloader);
                    assertEquals(4, freed, "swapOutSequence must free all 4 blocks of seq 0");
                    assertEquals(4, cache.getNumFreeBlocks(), "All 4 GPU blocks must return to free pool");
                    assertTrue(cache.isSequenceSwappedOut(0));
                    assertEquals(16, cache.getSwappedSequenceLength(0));
                    assertEquals(4, offloader.getHostBlockCount());

                    // Evicting KV blocks to host must not grow persistent GPU VRAM (bounce buffers are closed)
                    long gpuAfterSwapOut = gpuDesc != null ? dmm.getAllocatedMemory(gpuDesc) : 0L;
                    assertTrue(gpuAfterSwapOut <= gpuBeforeSwapOut,
                            "Evicting KV blocks to host must not grow persistent GPU VRAM (before="
                                    + gpuBeforeSwapOut + ", after=" + gpuAfterSwapOut + ")");

                    // Run Sequence 1 into the EXACT same 4 physical GPU blocks (overwriting GPU pool completely!)
                    cache.append(1, seq1K, seq1V);
                    assertEquals(0, cache.getNumFreeBlocks(), "Sequence 1 must now occupy all 4 GPU blocks");
                    INDArray seq1GatheredK = cache.gatherKeys(1);
                    INDArray seq1GatheredV = cache.gatherValues(1);
                    try {
                        assertClose(seq1K.reshape(16, numKvHeads, headDim), seq1GatheredK, 0.0, "seq1 keys");
                        assertClose(seq1V.reshape(16, numKvHeads, headDim), seq1GatheredV, 0.0, "seq1 values");
                    } finally {
                        seq1GatheredK.close();
                        seq1GatheredV.close();
                    }

                    // Finish Sequence 1, asynchronously prefetch Sequence 0's host blocks, then swap Sequence 0 back in
                    cache.freeSequence(1);
                    assertEquals(4, cache.getNumFreeBlocks());

                    int prefetched = cache.prefetchSwappedSequenceAsync(0, offloader).join();
                    assertEquals(4, prefetched, "prefetchSwappedSequenceAsync must prefetch all 4 blocks");
                    assertTrue(offloader.getAsyncPrefetchCount() >= 4,
                            "Offloader must record async prefetch count");

                    int restored = cache.swapInSequence(0, offloader);
                    assertEquals(4, restored, "swapInSequence must allocate & restore all 4 blocks");
                    assertFalse(cache.isSequenceSwappedOut(0));
                    assertEquals(16, cache.getSequenceLength(0));
                    assertEquals(0, offloader.getHostBlockCount(), "Host blocks must be released after swap-in");

                    // Verify bit-for-bit restoration of Sequence 0's original K and V tensors!
                    INDArray seq0RestoredK = cache.gatherKeys(0);
                    INDArray seq0RestoredV = cache.gatherValues(0);
                    try {
                        assertClose(seq0K.reshape(16, numKvHeads, headDim), seq0RestoredK, 0.0, "seq0 restored keys");
                        assertClose(seq0V.reshape(16, numKvHeads, headDim), seq0RestoredV, 0.0, "seq0 restored values");
                    } finally {
                        seq0RestoredK.close();
                        seq0RestoredV.close();
                    }
                } finally {
                    seq0K.close();
                    seq0V.close();
                    seq1K.close();
                    seq1V.close();
                }
            }
        }
    }

    /**
     * Feature 3B: Multi-layer {@link PerLayerPagedKVCache} sequence swap-out/prefetch/swap-in and
     * 2-tier {@link TieredKVCacheManager} (GPU &lt;-&gt; Host RAM without disk tier) physical block
     * freeing and page-table remapping.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPerLayerSwapAndTwoTierKVCacheManager(Nd4jBackend backend) {
        int numLayers = 3;
        int blockSize = 4;
        int numKvHeads = 2;
        int headDim = 8;

        PerLayerKVPolicy policy = PerLayerKVPolicy.uniform(numLayers, 16, blockSize, DataType.FLOAT);
        try (PerLayerPagedKVCache multiLayer = new PerLayerPagedKVCache(
                policy, 2, numKvHeads, headDim, blockSize);
             KVCacheHostOffloader sharedOffloader = new KVCacheHostOffloader(
                     blockSize, numKvHeads, headDim, DataType.FLOAT, 64, 0)) {

            Nd4j.getRandom().setSeed(31415L);
            INDArray[] origK = new INDArray[numLayers];
            INDArray[] origV = new INDArray[numLayers];
            try {
                for (int l = 0; l < numLayers; l++) {
                    origK[l] = Nd4j.randn(DataType.FLOAT, 1, 12, numKvHeads, headDim).addi(l * 10.0f);
                    origV[l] = Nd4j.randn(DataType.FLOAT, 1, 12, numKvHeads, headDim).subi(l * 10.0f);
                    multiLayer.append(l, 0, origK[l], origV[l]);
                }

                int totalFreeBeforeSwap = multiLayer.getTotalFreeBlocks();
                int freed = multiLayer.swapOutSequence(0, sharedOffloader);
                assertEquals(numLayers * 3, freed, "3 layers x 3 blocks (12 tokens / blockSize 4) must be freed");
                assertEquals(totalFreeBeforeSwap + freed, multiLayer.getTotalFreeBlocks());
                assertTrue(multiLayer.isSequenceSwappedOut(0));

                int prefetched = multiLayer.prefetchSwappedSequenceAsync(0, sharedOffloader).join();
                assertEquals(freed, prefetched);

                int restored = multiLayer.swapInSequence(0, sharedOffloader);
                assertEquals(freed, restored);
                assertFalse(multiLayer.isSequenceSwappedOut(0));

                for (int l = 0; l < numLayers; l++) {
                    INDArray gk = multiLayer.getLayerCache(l).gatherKeys(0);
                    INDArray gv = multiLayer.getLayerCache(l).gatherValues(0);
                    try {
                        assertClose(origK[l].reshape(12, numKvHeads, headDim), gk, 0.0, "layer " + l + " keys");
                        assertClose(origV[l].reshape(12, numKvHeads, headDim), gv, 0.0, "layer " + l + " values");
                    } finally {
                        gk.close();
                        gv.close();
                    }
                }
            } finally {
                for (int l = 0; l < numLayers; l++) {
                    if (origK[l] != null) origK[l].close();
                    if (origV[l] != null) origV[l].close();
                }
            }
        }

        // Verify 2-tier TieredKVCacheManager (diskOffloader == null) evicts, frees GPU block, and remaps on restore
        try (PagedKVCache gpuCache = new PagedKVCache(2, 16, numKvHeads, headDim, blockSize, DataType.FLOAT, 1.0);
             KVCacheHostOffloader hostOffloader = new KVCacheHostOffloader(
                     blockSize, numKvHeads, headDim, DataType.FLOAT, 16, 0)) {
            TieredKVCacheManager manager = new TieredKVCacheManager(gpuCache, hostOffloader);
            INDArray k = Nd4j.randn(DataType.FLOAT, 1, 8, numKvHeads, headDim);
            INDArray v = Nd4j.randn(DataType.FLOAT, 1, 8, numKvHeads, headDim);
            try {
                gpuCache.append(0, k, v);
                INDArray ptBefore = gpuCache.getPageTableArray(0);
                int physBlock0 = ptBefore.getInt(0);
                ptBefore.close();

                manager.touchGpuBlock(physBlock0, 0);
                int freeBeforeEvict = gpuCache.getNumFreeBlocks();

                manager.evictFromGpu(physBlock0);
                assertEquals(freeBeforeEvict + 1, gpuCache.getNumFreeBlocks(),
                        "evictFromGpu must actually free the physical GPU block back to PagedKVCache");
                assertTrue(hostOffloader.hasBlock(physBlock0));
                assertNotNull(manager.getStats());

                // Verify 2-tier checkPressure and evictFromHost do not throw NPE without diskOffloader
                manager.evictFromHost(physBlock0);
                assertTrue(hostOffloader.hasBlock(physBlock0), "No-op evictFromHost in 2-tier mode keeps block in host");

                manager.restoreBlock(physBlock0).join();
                assertEquals(freeBeforeEvict, gpuCache.getNumFreeBlocks(),
                        "restoreBlock must allocate a fresh GPU block and remap the page table");
                assertFalse(hostOffloader.hasBlock(physBlock0));

                INDArray rk = gpuCache.gatherKeys(0);
                INDArray rv = gpuCache.gatherValues(0);
                try {
                    assertClose(k.reshape(8, numKvHeads, headDim), rk, 0.0, "2-tier restored keys");
                    assertClose(v.reshape(8, numKvHeads, headDim), rv, 0.0, "2-tier restored values");
                } finally {
                    rk.close();
                    rv.close();
                }
            } finally {
                k.close();
                v.close();
            }
        }
    }
}
