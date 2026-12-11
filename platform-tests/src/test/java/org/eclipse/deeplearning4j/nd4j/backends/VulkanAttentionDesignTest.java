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
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * The Vulkan attention family rebuilt on the CUDA fusedGQADecodeKernel / flash design
 * (VulkanOpLowerings.cpp emitAttentionKernel / emitOnlineSoftmaxRow / emitAttentionBackwardUnit):
 * one workgroup per (batch, query row, query head), K/V tiles of the workgroup width with an
 * online softmax, loops bounded by the written cache prefix or the causal limit, INT8 KV caches
 * with row-inline or separate FLOAT32 scales, any cache_position dtype, and the attention
 * emitters sliding_window_attention, kv_cache_update, flash_attention_bp,
 * grouped_query_attention_bp, dot_product_attention_bp and quantized_matmul.
 *
 * <p>Every case is a one-op SameDiff graph compiled into a DSP plan that captures on step 0 and
 * replays with new data on every later step, with no slot-by-slot or fallback execution. The
 * references are pure Java in double precision, written from the op definitions
 * (llm_ops.cpp, dot_product_attention.cpp, dot_product_attention_v2.cpp) and the CUDA kernels
 * (helpers/cuda/FlashAttentionHelper.cu). The Vulkan profile runs this JVM on the Vulkan backend
 * only, so the references reproduce the CPU/CUDA results the ops define. Inputs are k/64 with
 * |k| <= 32, exact in f32, f16 and bf16, so the references see the stored operands exactly.
 *
 * <p>Decode contract (CUDA fusedGQADecodeKernel): with a valid device-resident cache_position
 * {@code p} and an S-row window, attention reads cache rows {@code [0, min(p + S, cap))} (causal:
 * {@code [0, min(p + q + 1, p + S))}); rows past the written prefix are never attended. The tests
 * fill those rows with a poison value so any over-read shows in the output.
 *
 * <p>Run from platform-tests (needs a Vulkan device and HAVE_MLIR=1):
 * <pre>
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn -Ptest-vulkan -Dnd4j.dsp.graphExecutionMode=VULKAN -Dtest=VulkanAttentionDesignTest test
 * </pre>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan attention kernels on the CUDA flash/GQA-decode design against pure-Java references")
public class VulkanAttentionDesignTest {

    private static final String VULKAN_BINDINGS_CLASS = "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan";
    private static final String OUTPUT = "out";
    /**
     * Step 0 captures and auto-seals (freezes shapes); steps 1..3 are post-freeze executions.
     * The DSP lifecycle (PlanLifecycle in DspGraphTypes.h; advancePlanPhase in
     * NativeDynamicShapePlan.cpp) records pointer stability only from the 2nd post-freeze
     * execution on and seals at 2 stable observations, so the plan reaches REPLAYING (asserted
     * by assertFullyReplaying) at step 3 — the minimum is 4 steps.
     */
    private static final int STEPS = 4;
    /** Cache rows past the written prefix: large enough to dominate the softmax if attended. */
    private static final double POISON = 0.5;
    private static final int POISON_CODE = 120;

    private static NativeOps nativeOps;
    private static int selectedDeviceId;
    private static String selectedDeviceName;

    private final List<String> failures = new ArrayList<>();
    private int cases;

    @BeforeAll
    static void setupVulkan() {
        assertNotNull(Nd4j.getBackend(), "The Vulkan test profile did not initialize an ND4J backend");
        NativeOps activeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertNotNull(activeOps, "The Vulkan test profile did not initialize NativeOps");
        assertEquals(VULKAN_BINDINGS_CLASS, activeOps.getClass().getName(),
                "VulkanAttentionDesignTest must run through the Vulkan backend (-Ptest-vulkan)");
        nativeOps = MultiBackendNativeOpsHolder.getInstance().getOpsForDeviceType(DeviceType.VULKAN_GPU);
        assertSame(activeOps, nativeOps,
                "NativeOpsHolder and the multi-backend registry must share one Vulkan binding");

        VulkanTestDevices.Selection selection = VulkanTestDevices.select(nativeOps);
        assertNotNull(selection, "VulkanAttentionDesignTest requires an enumerated Vulkan device");
        selectedDeviceId = selection.deviceId();
        selectedDeviceName = selection.deviceName();
        selection.activate();
        assertEquals("VULKAN", System.getProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE),
                "Run with -Dnd4j.dsp.graphExecutionMode=VULKAN");
        log.info("VulkanAttentionDesignTest selected device[{}]='{}'", selectedDeviceId, selectedDeviceName);
    }

    @BeforeEach
    void resetCases() {
        failures.clear();
        cases = 0;
    }

    // ── dot_product_attention_v2 decode (fusedGQADecodeKernel) ──────────────

    @Test
    @DisplayName("GQA decode over 1, 17, 256 and 1000 written rows of a 2048-row cache (f32/f16/bf16, LONG/INT position)")
    void decodeGqaAcrossWrittenLengths() {
        for (int written : new int[]{1, 17, 256, 1000}) {
            run(new FloatCacheDecode("decode f32 written=" + written + " of 2048", DataType.FLOAT,
                    written == 17 ? DataType.INT32 : DataType.INT64, 2, 2048, 8, 2, 64, 1, false, written).build());
        }
        run(new FloatCacheDecode("decode f16 written=256 of 2048", DataType.HALF, DataType.INT32,
                2, 2048, 8, 2, 64, 1, false, 256).build());
        run(new FloatCacheDecode("decode bf16 written=1000 of 2048", DataType.BFLOAT16, DataType.INT64,
                1, 2048, 8, 2, 64, 1, false, 1000).build());
        // seqQ > 1 (multi-token verification) with the causal bound anchored at cache_position.
        run(new FloatCacheDecode("decode f32 seqQ=3 causal written=17", DataType.FLOAT, DataType.INT32,
                2, 2048, 8, 2, 64, 3, true, 17).build());
        run(new FloatCacheDecode("decode f16 seqQ=4 non-causal written=40 headDim=128", DataType.HALF,
                DataType.INT64, 1, 256, 4, 1, 128, 4, false, 40).build());
        report();
    }

    @Test
    @DisplayName("INT8 KV caches with row-inline and separate FLOAT32 scales, INT32/LONG cache_position")
    void int8KvCacheWithScales() {
        runInt8Quantised(() -> new Int8CacheDecode("int8 inline scales f16 INT32 position", DataType.HALF,
                DataType.INT32, true, 2, 64, 8, 2, 32, 17).build());
        runInt8Quantised(() -> new Int8CacheDecode("int8 separate scales f32 LONG position", DataType.FLOAT,
                DataType.INT64, false, 2, 64, 8, 2, 32, 17).build());
        runInt8Quantised(() -> new Int8CacheDecode("int8 inline scales bf16 LONG position headDim=128",
                DataType.BFLOAT16, DataType.INT64, true, 1, 300, 8, 4, 128, 1).build());
        report();
    }

    // ── dot_product_attention_v2 without caches ─────────────────────────────

    @Test
    @DisplayName("Causal prefill, rank 4 GQA and rank 3, with probabilities (f32/f16/bf16)")
    void causalPrefill() {
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
            run(prefill("prefill rank4 GQA causal " + type, type, 4, 2, 19, 19, 4, 2, 32, true, false));
        }
        run(prefill("prefill rank3 causal f32", DataType.FLOAT, 3, 2, 23, 23, 1, 1, 48, true, false));
        run(prefill("prefill rank4 causal Sq<S right-aligned f32", DataType.FLOAT, 4, 1, 5, 13, 4, 2, 32, true,
                false));
        report();
    }

    @Test
    @DisplayName("Additive bias (v2) and key mask with weights (dot_product_attention)")
    void biasAndMask() {
        run(prefill("prefill rank4 bias[1,1,Sq,S] f32", DataType.FLOAT, 4, 2, 5, 12, 4, 4, 16, false, true));
        run(prefill("prefill rank4 GQA bias f16", DataType.HALF, 4, 1, 6, 9, 4, 2, 32, false, true));
        run(prefill("prefill rank3 bias bf16", DataType.BFLOAT16, 3, 2, 7, 7, 1, 1, 32, false, true));
        run(dotProductAttention("dpa rank4 mask+weights normalized f32", DataType.FLOAT, 4, 2, 3, 16, 12, 7, 11,
                true, true));
        run(dotProductAttention("dpa rank3 mask+weights f16", DataType.HALF, 3, 2, 1, 32, 32, 9, 13, false, true));
        run(dotProductAttention("dpa rank4 no mask bf16", DataType.BFLOAT16, 4, 1, 2, 16, 8, 5, 6, true, false));
        report();
    }

    // ── flash family forward, sliding_window_attention ──────────────────────

    @Test
    @DisplayName("flash_attention / grouped_query_attention / sliding_window_attention forward")
    void flashFamilyForward() {
        run(flashForward("flash_attention GQA causal f32", "flash_attention", DataType.FLOAT, 2, 9, 9, 4, 2, 32,
                true, 0.2));
        run(flashForward("flash_attention GQA non-causal Sq<Sk f16", "flash_attention", DataType.HALF, 1, 5, 11,
                8, 2, 64, false, 0.0));
        run(flashForward("grouped_query_attention causal bf16", "grouped_query_attention", DataType.BFLOAT16, 1, 7,
                7, 6, 2, 16, true, 0.25));
        // sliding_window_attention: FlashAttentionHelper::forward with isCausal = true. windowSize
        // (iArg 0) is carried in Config but neither the CPU nor the CUDA helper reads it, so the
        // defined result is full causal attention.
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF}) {
            run(flashForward("sliding_window_attention window=4 " + type, "sliding_window_attention", type, 2, 12,
                    12, 4, 2, 32, true, 0.0));
        }
        report();
    }

    // ── kv_cache_update ─────────────────────────────────────────────────────

    @Test
    @DisplayName("kv_cache_update writes the new rows at startPos and copies every other row (f32/f16/bf16)")
    void kvCacheUpdate() {
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
            run(kvCacheUpdate("kv_cache_update " + type, type, 2, 64, 4, 16, 3, 17));
        }
        run(kvCacheUpdate("kv_cache_update f32 single row at 0", DataType.FLOAT, 1, 33, 2, 8, 1, 0));
        run(kvCacheUpdate("kv_cache_update f16 last rows", DataType.HALF, 1, 40, 2, 64, 5, 35));
        report();
    }

    // ── attention backward ──────────────────────────────────────────────────

    @Test
    @DisplayName("flash_attention_bp and grouped_query_attention_bp against the analytic softmax backward")
    void flashBackward() {
        run(flashBackward("flash_attention_bp rank4 GQA causal f32", "flash_attention_bp", DataType.FLOAT, 4, 1, 7,
                7, 4, 2, 16, 16, true, 0.25, STEPS));
        run(flashBackward("flash_attention_bp rank3 non-causal Dv!=D f32", "flash_attention_bp", DataType.FLOAT, 3, 2,
                5, 9, 1, 1, 16, 8, false, 0.0, STEPS));
        run(flashBackward("flash_attention_bp rank4 causal f16", "flash_attention_bp", DataType.HALF, 4, 1, 6, 6, 2,
                2, 32, 32, true, 0.0, STEPS));
        run(flashBackward("grouped_query_attention_bp rank4 G=3 causal f32", "grouped_query_attention_bp",
                DataType.FLOAT, 4, 2, 6, 6, 6, 2, 16, 16, true, 0.125, STEPS));
        // More query rows than one row chunk holds on any device's shared-memory budget: dK/dV
        // accumulate across row chunks through the output.
        run(flashBackward("flash_attention_bp rank3 multi-chunk rows=3000 f32", "flash_attention_bp",
                DataType.FLOAT, 3, 1, 3000, 1024, 1, 1, 64, 64, false, 0.0, STEPS));
        report();
    }

    @Test
    @DisplayName("dot_product_attention_bp with and without the key mask")
    void dotProductAttentionBackward() {
        run(dotProductAttentionBackward("dpa_bp rank3 mask normalized f32", DataType.FLOAT, 3, 2, 1, 16, 8, 5, 7,
                true, true));
        run(dotProductAttentionBackward("dpa_bp rank4 no mask f32", DataType.FLOAT, 4, 1, 2, 8, 4, 6, 9, false,
                false));
        run(dotProductAttentionBackward("dpa_bp rank4 mask f16", DataType.HALF, 4, 1, 2, 16, 16, 4, 6, true, true));
        report();
    }

    // ── quantized_matmul ────────────────────────────────────────────────────

    @Test
    @DisplayName("quantized_matmul with INT8 weights on the block GEMV/GEMM schedules")
    void quantizedMatmul() {
        run(quantizedMatmul("quantized_matmul f32 x int8 prefill", DataType.FLOAT, DataType.INT8, 5, 64, 33));
        run(quantizedMatmul("quantized_matmul f16 x int8 decode GEMV", DataType.HALF, DataType.INT8, 1, 256, 96));
        run(quantizedMatmul("quantized_matmul f32 x int32", DataType.FLOAT, DataType.INT32, 3, 17, 70));
        report();
    }

    // ── performance ─────────────────────────────────────────────────────────

    /**
     * Decode latency of the rebuilt GQA decode: 32 query heads over 8 KV heads, headDim 64 and
     * 128, a 1024-row cache with every row written (cache_position 1023). Prints microseconds per
     * replayed op (graph output call, capture excluded); there is no floor.
     */
    @Test
    @DisplayName("Decode latency: 32 heads / 8 KV heads, headDim 64/128, cache 1024 (prints us/op)")
    void decodeLatency() {
        final int warmup = 10;
        final int iterations = 100;
        List<String> lines = new ArrayList<>();
        for (int headDim : new int[]{64, 128}) {
            Case c = new FloatCacheDecode("perf f16 cache headDim=" + headDim, DataType.HALF, DataType.INT64,
                    1, 1024, 32, 8, headDim, 1, false, 1024).build();
            assertEquals(1, nativeOps.setDevice(selectedDeviceId), c.label + ": setDevice must succeed");
            DspDiagnostics.clear();
            try (DspDiagnostics.Scope fallbackEvents = DspDiagnostics.scope(DspDiagnostics.FALLBACK);
                 Graph graph = Graph.build(c)) {
                c.feed.apply(0);
                for (int i = 0; i < warmup; i++) {
                    graph.run();
                }
                long start = System.nanoTime();
                for (int i = 0; i < iterations; i++) {
                    graph.run();
                }
                double microsPerOp = (System.nanoTime() - start) / 1000.0 / iterations;
                DspPlanAssertions.assertFullyReplaying(graph.sameDiff, c.label);
                DspPlanAssertions.assertNoSlotBySlotFallback(graph.sameDiff, c.label);
                DspPlanAssertions.assertNoFallbacks(graph.sameDiff, c.label);
                String line = String.format(Locale.ROOT, "%s on '%s': %.1f us/op over %d replays", c.label,
                        selectedDeviceName, microsPerOp, iterations);
                lines.add(line);
                log.info("VulkanAttentionDesignTest {}", line);
            }
        }
        System.out.println("VulkanAttentionDesignTest decode latency:\n  " + String.join("\n  ", lines));
    }

    // ── case builders ───────────────────────────────────────────────────────

    /**
     * dot_product_attention_v2 decode over float caches. Rows [0, written - 1) hold history,
     * rows from written - 1 on hold {@link #POISON}; step s writes the window at
     * cache_position written - 1 + s * seqQ.
     */
    private static final class FloatCacheDecode {
        final String label;
        final DataType type;
        final DataType positionType;
        final int batch, capacity, heads, kvHeads, headDim, seqQ, written;
        final boolean causal;
        final double scale;
        final double[] keys, values;

        FloatCacheDecode(String label, DataType type, DataType positionType, int batch, int capacity, int heads,
                         int kvHeads, int headDim, int seqQ, boolean causal, int written) {
            this.label = label;
            this.type = type;
            this.positionType = positionType;
            this.batch = batch;
            this.capacity = capacity;
            this.heads = heads;
            this.kvHeads = kvHeads;
            this.headDim = headDim;
            this.seqQ = seqQ;
            this.causal = causal;
            this.written = written;
            this.scale = 1.0 / Math.sqrt(headDim);
            int n = batch * capacity * kvHeads * headDim;
            this.keys = new double[n];
            this.values = new double[n];
            double[] historyK = grid(901, n);
            double[] historyV = grid(902, n);
            for (int i = 0; i < n; i++) {
                int row = (i / (kvHeads * headDim)) % capacity;
                boolean history = row < written - 1;
                keys[i] = history ? historyK[i] : POISON;
                values[i] = history ? historyV[i] : POISON;
            }
        }

        int position(int step) {
            return Math.min(written - 1 + step * seqQ, capacity - seqQ);
        }

        Case build() {
            long[] cacheShape = {batch, capacity, kvHeads, headDim};
            long[] queryShape = {batch, seqQ, heads, headDim};
            long[] windowShape = {batch, seqQ, kvHeads, headDim};
            INDArray q = Nd4j.zeros(type, queryShape);
            INDArray kw = Nd4j.zeros(type, windowShape);
            INDArray vw = Nd4j.zeros(type, windowShape);
            INDArray keyCache = array(keys, cacheShape, type);
            INDArray valueCache = array(values, cacheShape, type);
            INDArray position = Nd4j.scalar(positionType, 0);
            Case c = new Case(label, "dot_product_attention_v2", type);
            c.operands.add(Operand.fed("q", q));
            c.operands.add(Operand.fed("v", vw));
            c.operands.add(Operand.fed("k", kw));
            c.operands.add(Operand.empty("qMask", type));
            c.operands.add(Operand.empty("vMask", type));
            c.operands.add(Operand.fed("keyCache", keyCache));
            c.operands.add(Operand.fed("valueCache", valueCache));
            c.operands.add(Operand.fed("position", position));
            c.operands.add(Operand.empty("bias", type));
            c.tArgs = new double[]{scale, 0.0};
            c.bArgs = new boolean[]{causal, false, true};
            c.outputTypes = new DataType[]{type, type, type};
            c.checkedOutputs = 1;
            final double[][] step = new double[3][];
            c.feed = s -> {
                step[0] = grid(10 * s + 1, (int) length(queryShape));
                step[1] = grid(10 * s + 2, (int) length(windowShape));
                step[2] = grid(10 * s + 3, (int) length(windowShape));
                q.assign(array(step[0], queryShape, type));
                kw.assign(array(step[1], windowShape, type));
                vw.assign(array(step[2], windowShape, type));
                position.assign(position(s));
                int pos = position(s);
                for (int b = 0; b < batch; b++)
                    for (int r = 0; r < seqQ; r++)
                        for (int h = 0; h < kvHeads; h++)
                            for (int d = 0; d < headDim; d++) {
                                int dst = idx4(b, pos + r, h, d, capacity, kvHeads, headDim);
                                int src = idx4(b, r, h, d, seqQ, kvHeads, headDim);
                                keys[dst] = step[1][src];
                                values[dst] = step[2][src];
                            }
            };
            c.check = (s, outputs) -> {
                int pos = position(s);
                int writtenEnd = Math.min(pos + seqQ, capacity);
                double[][] expected = attention(batch, seqQ, heads, kvHeads, headDim, headDim, capacity, scale,
                        (b, r, h, d) -> step[0][idx4(b, r, h, d, seqQ, heads, headDim)],
                        (b, k, h, d) -> keys[idx4(b, k, h, d, capacity, kvHeads, headDim)],
                        (b, k, h, d) -> values[idx4(b, k, h, d, capacity, kvHeads, headDim)],
                        null, (b, r) -> causal ? Math.min(pos + r + 1, writtenEnd) : writtenEnd);
                assertClose(expected[0], read(outputs[0]), Tolerance.of(type), label + " output at step " + s);
                assertClose(keys, read(keyCache), Tolerance.EXACT, label + " key cache at step " + s);
                assertClose(values, read(valueCache), Tolerance.EXACT, label + " value cache at step " + s);
            };
            return c;
        }
    }

    /**
     * dot_product_attention_v2 decode over INT8 caches (kvInPlaceWriteQuantisedBSHD +
     * fusedGQADecodeQuantised): the window row is quantised to round-half-even(clamp(v / s, ±127))
     * with s = absMax / 127 (1 for an all-zero row), stored with its FLOAT32 scale (row-inline
     * little-endian bytes after headDim, or the separate [B, cap, Hkv] scale caches), and attention
     * reads rows [0, p] dequantised.
     */
    private static final class Int8CacheDecode {
        final String label;
        final DataType type;
        final DataType positionType;
        final boolean inline;
        final int batch, capacity, heads, kvHeads, headDim, written;
        final double scale;
        final int[][] codes = new int[2][];
        final float[][] scales = new float[2][];

        Int8CacheDecode(String label, DataType type, DataType positionType, boolean inline, int batch, int capacity,
                        int heads, int kvHeads, int headDim, int written) {
            this.label = label;
            this.type = type;
            this.positionType = positionType;
            this.inline = inline;
            this.batch = batch;
            this.capacity = capacity;
            this.heads = heads;
            this.kvHeads = kvHeads;
            this.headDim = headDim;
            this.written = written;
            this.scale = 1.0 / Math.sqrt(headDim);
            int rows = batch * capacity * kvHeads;
            for (int which = 0; which < 2; which++) {
                codes[which] = new int[rows * headDim];
                scales[which] = new float[rows];
                double[] history = grid(911 + which, rows * headDim);
                for (int row = 0; row < rows; row++) {
                    int cacheRow = (row / kvHeads) % capacity;
                    if (cacheRow < written - 1) {
                        quantiseInto(history, row * headDim, which, row);
                    } else {
                        Arrays.fill(codes[which], row * headDim, (row + 1) * headDim, POISON_CODE);
                        scales[which][row] = 1.0f;
                    }
                }
            }
        }

        int position(int step) {
            return Math.min(written - 1 + step, capacity - 1);
        }

        void quantiseInto(double[] source, int offset, int which, int row) {
            float absMax = 0f;
            for (int d = 0; d < headDim; d++) absMax = Math.max(absMax, Math.abs((float) source[offset + d]));
            float rowScale = absMax == 0f ? 1f : absMax / 127f;
            float inverse = 1f / rowScale;
            for (int d = 0; d < headDim; d++) {
                float scaled = Math.max(-127f, Math.min(127f, (float) source[offset + d] * inverse));
                codes[which][row * headDim + d] = (int) Math.rint(scaled);
            }
            scales[which][row] = rowScale;
        }

        double[] cacheContents(int which) {
            int width = inline ? headDim + 4 : headDim;
            int rows = batch * capacity * kvHeads;
            double[] out = new double[rows * width];
            for (int row = 0; row < rows; row++) {
                for (int d = 0; d < headDim; d++) out[row * width + d] = codes[which][row * headDim + d];
                if (inline) {
                    int bits = Float.floatToIntBits(scales[which][row]);
                    for (int j = 0; j < 4; j++) out[row * width + headDim + j] = (byte) (bits >>> (8 * j));
                }
            }
            return out;
        }

        double dequantised(int which, int b, int k, int h, int d) {
            int row = (b * capacity + k) * kvHeads + h;
            return codes[which][row * headDim + d] * (double) scales[which][row];
        }

        Case build() {
            int width = inline ? headDim + 4 : headDim;
            long[] cacheShape = {batch, capacity, kvHeads, width};
            long[] scaleShape = {batch, capacity, kvHeads};
            long[] queryShape = {batch, 1, heads, headDim};
            long[] windowShape = {batch, 1, kvHeads, headDim};
            INDArray q = Nd4j.zeros(type, queryShape);
            INDArray kw = Nd4j.zeros(type, windowShape);
            INDArray vw = Nd4j.zeros(type, windowShape);
            INDArray keyCache = array(cacheContents(0), cacheShape, DataType.INT8);
            INDArray valueCache = array(cacheContents(1), cacheShape, DataType.INT8);
            INDArray position = Nd4j.scalar(positionType, 0);
            Case c = new Case(label, "dot_product_attention_v2", type);
            c.operands.add(Operand.fed("q", q));
            c.operands.add(Operand.fed("v", vw));
            c.operands.add(Operand.fed("k", kw));
            c.operands.add(Operand.empty("qMask", type));
            c.operands.add(Operand.empty("vMask", type));
            c.operands.add(Operand.fed("keyCache", keyCache));
            c.operands.add(Operand.fed("valueCache", valueCache));
            c.operands.add(Operand.fed("position", position));
            c.operands.add(Operand.empty("bias", type));
            final INDArray keyScales;
            final INDArray valueScales;
            if (!inline) {
                keyScales = array(toDouble(scales[0]), scaleShape, DataType.FLOAT);
                valueScales = array(toDouble(scales[1]), scaleShape, DataType.FLOAT);
                c.operands.add(Operand.fed("keyScales", keyScales));
                c.operands.add(Operand.fed("valueScales", valueScales));
            } else {
                keyScales = null;
                valueScales = null;
            }
            c.tArgs = new double[]{scale, 0.0};
            c.bArgs = new boolean[]{false, false, true};
            c.outputTypes = new DataType[]{type, type, type};
            c.checkedOutputs = 1;
            final double[][] step = new double[3][];
            c.feed = s -> {
                step[0] = grid(20 * s + 1, (int) length(queryShape));
                step[1] = grid(20 * s + 2, (int) length(windowShape));
                step[2] = grid(20 * s + 3, (int) length(windowShape));
                q.assign(array(step[0], queryShape, type));
                kw.assign(array(step[1], windowShape, type));
                vw.assign(array(step[2], windowShape, type));
                int pos = position(s);
                position.assign(pos);
                for (int b = 0; b < batch; b++)
                    for (int h = 0; h < kvHeads; h++) {
                        int row = (b * capacity + pos) * kvHeads + h;
                        int src = (b * kvHeads + h) * headDim;
                        quantiseInto(step[1], src, 0, row);
                        quantiseInto(step[2], src, 1, row);
                    }
            };
            c.check = (s, outputs) -> {
                int pos = position(s);
                double[][] expected = attention(batch, 1, heads, kvHeads, headDim, headDim, capacity, scale,
                        (b, r, h, d) -> step[0][idx4(b, r, h, d, 1, heads, headDim)],
                        (b, k, h, d) -> dequantised(0, b, k, h, d),
                        (b, k, h, d) -> dequantised(1, b, k, h, d),
                        null, (b, r) -> pos + 1);
                // One INT8 code may differ by 1 where v / s lands within an ULP of a half-way
                // point (Vulkan's division is not correctly rounded): allow one code step.
                assertClose(expected[0], read(outputs[0]), Tolerance.of(type).plus(1.5e-2, 0.0),
                        label + " output at step " + s);
                for (int which = 0; which < 2; which++) {
                    double[] actual = read(which == 0 ? keyCache : valueCache);
                    double[] wanted = cacheContents(which);
                    for (int b = 0; b < batch; b++)
                        for (int h = 0; h < kvHeads; h++) {
                            int row = (b * capacity + pos) * kvHeads + h;
                            for (int d = 0; d < headDim; d++) {
                                int at = row * width + d;
                                assertTrue(Math.abs(actual[at] - wanted[at]) <= 1.0,
                                        label + " step " + s + " cache " + which + " row " + row + " code " + d
                                                + ": expected " + wanted[at] + " actual " + actual[at]);
                            }
                            float stored;
                            if (inline) {
                                int bits = 0;
                                for (int j = 0; j < 4; j++) bits |= (((int) actual[row * width + headDim + j]) & 0xFF) << (8 * j);
                                stored = Float.intBitsToFloat(bits);
                            } else {
                                stored = (float) read(which == 0 ? keyScales : valueScales)[row];
                            }
                            float want = scales[which][row];
                            assertTrue(Math.abs(stored - want) <= 1e-5f * Math.abs(want),
                                    label + " step " + s + " cache " + which + " row " + row + " scale: expected "
                                            + want + " actual " + stored);
                        }
                }
            };
            return c;
        }
    }

    /**
     * dot_product_attention_v2 without caches (FlashAttentionHelper::forward over the windows):
     * causal rows end at q + max(S - Sq, 0) + 1; with {@code withBias} an additive [1, 1, Sq, S]
     * (rank 3: [1, Sq, S]) bias at input 8. Checks the output and the probabilities output.
     */
    private Case prefill(String label, DataType type, int rank, int batch, int seqQ, int seqKv, int heads,
                         int kvHeads, int headDim, boolean causal, boolean withBias) {
        long[] queryShape = rank == 4 ? new long[]{batch, seqQ, heads, headDim} : new long[]{batch, seqQ, headDim};
        long[] kvShape = rank == 4 ? new long[]{batch, seqKv, kvHeads, headDim} : new long[]{batch, seqKv, headDim};
        long[] biasShape = rank == 4 ? new long[]{1, 1, seqQ, seqKv} : new long[]{1, seqQ, seqKv};
        double scale = 1.0 / Math.sqrt(headDim);
        INDArray q = Nd4j.zeros(type, queryShape);
        INDArray k = Nd4j.zeros(type, kvShape);
        INDArray v = Nd4j.zeros(type, kvShape);
        INDArray bias = withBias ? Nd4j.zeros(DataType.FLOAT, biasShape) : null;
        Case c = new Case(label, "dot_product_attention_v2", type);
        c.operands.add(Operand.fed("q", q));
        c.operands.add(Operand.fed("v", v));
        c.operands.add(Operand.fed("k", k));
        c.operands.add(Operand.empty("qMask", type));
        c.operands.add(Operand.empty("vMask", type));
        if (withBias) {
            c.operands.add(Operand.empty("keyCache", type));
            c.operands.add(Operand.empty("valueCache", type));
            c.operands.add(Operand.empty("position", DataType.INT64));
            c.operands.add(Operand.fed("bias", bias));
        }
        c.tArgs = new double[]{scale, 0.0};
        c.bArgs = new boolean[]{causal, false, true};
        c.outputTypes = new DataType[]{type, type, type};
        c.checkedOutputs = 2;
        final double[][] step = new double[4][];
        c.feed = s -> {
            step[0] = grid(30 * s + 1, (int) length(queryShape));
            step[1] = grid(30 * s + 2, (int) length(kvShape));
            step[2] = grid(30 * s + 3, (int) length(kvShape));
            q.assign(array(step[0], queryShape, type));
            k.assign(array(step[1], kvShape, type));
            v.assign(array(step[2], kvShape, type));
            if (withBias) {
                step[3] = scaled(grid(30 * s + 4, (int) length(biasShape)), 4.0);
                bias.assign(array(step[3], biasShape, DataType.FLOAT));
            }
        };
        final int h = rank == 4 ? heads : 1;
        final int hkv = rank == 4 ? kvHeads : 1;
        final int offset = Math.max(seqKv - seqQ, 0);
        c.check = (s, outputs) -> {
            double[][] expected = attention(batch, seqQ, h, hkv, headDim, headDim, seqKv, scale,
                    (b, r, hh, d) -> step[0][idx4(b, r, hh, d, seqQ, h, headDim)],
                    (b, kk, hh, d) -> step[1][idx4(b, kk, hh, d, seqKv, hkv, headDim)],
                    (b, kk, hh, d) -> step[2][idx4(b, kk, hh, d, seqKv, hkv, headDim)],
                    withBias ? (b, hh, r, kk) -> step[3][r * seqKv + kk] : null,
                    (b, r) -> causal ? Math.min(r + offset + 1, seqKv) : seqKv);
            assertClose(expected[0], read(outputs[0]), Tolerance.of(type), label + " output at step " + s);
            assertClose(expected[1], read(outputs[1]), Tolerance.of(type), label + " probabilities at step " + s);
        };
        return c;
    }

    /**
     * dot_product_attention: q [B, (H,) F, Tq], k [B, (H,) F, Tk], v [B, (H,) Fv, Tk], optional
     * mask [B, Tk] (0 = skip, pushed to -FLT_MAX), iArgs {normalization, withWeights}; outputs
     * [B, (H,) Fv, Tq] and the weights [B, (H,) Tk, Tq].
     */
    private Case dotProductAttention(String label, DataType type, int rank, int batch, int heads, int features,
                                     int valueFeatures, int tq, int tk, boolean normalize, boolean withMask) {
        final int h = rank == 4 ? heads : 1;
        long[] qShape = shape(rank, batch, h, features, tq);
        long[] kShape = shape(rank, batch, h, features, tk);
        long[] vShape = shape(rank, batch, h, valueFeatures, tk);
        INDArray q = Nd4j.zeros(type, qShape);
        INDArray k = Nd4j.zeros(type, kShape);
        INDArray v = Nd4j.zeros(type, vShape);
        double[] maskValues = keyMask(batch, tk);
        Case c = new Case(label, "dot_product_attention", type);
        c.operands.add(Operand.fed("q", q));
        c.operands.add(Operand.fed("k", k));
        c.operands.add(Operand.fed("v", v));
        if (withMask) c.operands.add(Operand.fed("mask", array(maskValues, new long[]{batch, tk}, type)));
        c.iArgs = new long[]{normalize ? 1 : 0, 1};
        c.outputTypes = new DataType[]{type, type};
        c.checkedOutputs = 2;
        final double[][] step = new double[3][];
        c.feed = s -> {
            step[0] = grid(40 * s + 1, (int) length(qShape));
            step[1] = grid(40 * s + 2, (int) length(kShape));
            step[2] = grid(40 * s + 3, (int) length(vShape));
            q.assign(array(step[0], qShape, type));
            k.assign(array(step[1], kShape, type));
            v.assign(array(step[2], vShape, type));
        };
        c.check = (s, outputs) -> {
            double[][] expected = dpaForward(batch, h, features, valueFeatures, tq, tk, normalize,
                    withMask ? maskValues : null, step[0], step[1], step[2]);
            assertClose(expected[0], read(outputs[0]), Tolerance.of(type), label + " output at step " + s);
            assertClose(expected[1], read(outputs[1]), Tolerance.of(type), label + " weights at step " + s);
        };
        return c;
    }

    /**
     * flash_attention / grouped_query_attention / sliding_window_attention: BSHD q/k/v, tArg scale
     * (0 = 1/sqrt(D)), bArg isCausal (sliding: always causal, iArgs {window, H, Hkv}).
     */
    private Case flashForward(String label, String opName, DataType type, int batch, int seqQ, int seqKv,
                              int heads, int kvHeads, int headDim, boolean causal, double scaleArg) {
        long[] queryShape = {batch, seqQ, heads, headDim};
        long[] kvShape = {batch, seqKv, kvHeads, headDim};
        double scale = scaleArg != 0.0 ? scaleArg : 1.0 / Math.sqrt(headDim);
        INDArray q = Nd4j.zeros(type, queryShape);
        INDArray k = Nd4j.zeros(type, kvShape);
        INDArray v = Nd4j.zeros(type, kvShape);
        Case c = new Case(label, opName, type);
        c.operands.add(Operand.fed("q", q));
        c.operands.add(Operand.fed("k", k));
        c.operands.add(Operand.fed("v", v));
        boolean sliding = "sliding_window_attention".equals(opName);
        c.tArgs = new double[]{scaleArg};
        if (sliding) {
            c.iArgs = new long[]{4, heads, kvHeads};
        } else {
            c.iArgs = new long[]{heads, kvHeads};
            c.bArgs = new boolean[]{causal};
        }
        c.outputTypes = new DataType[]{type};
        c.checkedOutputs = 1;
        final double[][] step = new double[3][];
        c.feed = s -> {
            step[0] = grid(50 * s + 1, (int) length(queryShape));
            step[1] = grid(50 * s + 2, (int) length(kvShape));
            step[2] = grid(50 * s + 3, (int) length(kvShape));
            q.assign(array(step[0], queryShape, type));
            k.assign(array(step[1], kvShape, type));
            v.assign(array(step[2], kvShape, type));
        };
        final int offset = Math.max(seqKv - seqQ, 0);
        final boolean isCausal = sliding || causal;
        final int windowSize = sliding ? 4 : 0;
        c.check = (s, outputs) -> {
            double[][] expected = attention(batch, seqQ, heads, kvHeads, headDim, headDim, seqKv, scale,
                    (b, r, h, d) -> step[0][idx4(b, r, h, d, seqQ, heads, headDim)],
                    (b, kk, h, d) -> step[1][idx4(b, kk, h, d, seqKv, kvHeads, headDim)],
                    (b, kk, h, d) -> step[2][idx4(b, kk, h, d, seqKv, kvHeads, headDim)],
                    null,
                    (b, r) -> windowSize > 0 ? Math.max(0, r + offset + 1 - windowSize) : 0,
                    (b, r) -> isCausal ? Math.min(r + offset + 1, seqKv) : seqKv);
            assertClose(expected[0], read(outputs[0]), Tolerance.of(type), label + " output at step " + s);
        };
        return c;
    }

    /** kv_cache_update: outputs = caches with new[b, s, h, :] at row startPos + s (iArg 0). */
    private Case kvCacheUpdate(String label, DataType type, int batch, int capacity, int kvHeads, int headDim,
                               int newSteps, int startPos) {
        long[] cacheShape = {batch, capacity, kvHeads, headDim};
        long[] newShape = {batch, newSteps, kvHeads, headDim};
        INDArray keyCache = Nd4j.zeros(type, cacheShape);
        INDArray valueCache = Nd4j.zeros(type, cacheShape);
        INDArray newKeys = Nd4j.zeros(type, newShape);
        INDArray newValues = Nd4j.zeros(type, newShape);
        Case c = new Case(label, "kv_cache_update", type);
        c.operands.add(Operand.fed("keyCache", keyCache));
        c.operands.add(Operand.fed("valueCache", valueCache));
        c.operands.add(Operand.fed("newKeys", newKeys));
        c.operands.add(Operand.fed("newValues", newValues));
        c.iArgs = new long[]{startPos};
        c.outputTypes = new DataType[]{type, type};
        c.checkedOutputs = 2;
        final double[][] step = new double[4][];
        c.feed = s -> {
            step[0] = grid(60 * s + 1, (int) length(cacheShape));
            step[1] = grid(60 * s + 2, (int) length(cacheShape));
            step[2] = grid(60 * s + 3, (int) length(newShape));
            step[3] = grid(60 * s + 4, (int) length(newShape));
            keyCache.assign(array(step[0], cacheShape, type));
            valueCache.assign(array(step[1], cacheShape, type));
            newKeys.assign(array(step[2], newShape, type));
            newValues.assign(array(step[3], newShape, type));
        };
        c.check = (s, outputs) -> {
            for (int which = 0; which < 2; which++) {
                double[] expected = step[which].clone();
                for (int b = 0; b < batch; b++)
                    for (int r = 0; r < newSteps; r++)
                        for (int h = 0; h < kvHeads; h++)
                            for (int d = 0; d < headDim; d++)
                                expected[idx4(b, startPos + r, h, d, capacity, kvHeads, headDim)] =
                                        step[2 + which][idx4(b, r, h, d, newSteps, kvHeads, headDim)];
                assertClose(expected, read(outputs[which]), Tolerance.EXACT,
                        label + " output cache " + which + " at step " + s);
            }
        };
        return c;
    }

    /**
     * flash_attention_bp / grouped_query_attention_bp (FlashAttentionHelper::backward): inputs
     * (q, k, v, dO), tArg scale (0 = 1/sqrt(D)), bArg isCausal; outputs dQ, dK, dV.
     */
    private Case flashBackward(String label, String opName, DataType type, int rank, int batch, int seqQ,
                               int seqKv, int heads, int kvHeads, int headDim, int valueDim, boolean causal,
                               double scaleArg, int steps) {
        final int h = rank == 4 ? heads : 1;
        final int hkv = rank == 4 ? kvHeads : 1;
        long[] qShape = rank == 4 ? new long[]{batch, seqQ, h, headDim} : new long[]{batch, seqQ, headDim};
        long[] kShape = rank == 4 ? new long[]{batch, seqKv, hkv, headDim} : new long[]{batch, seqKv, headDim};
        long[] vShape = rank == 4 ? new long[]{batch, seqKv, hkv, valueDim} : new long[]{batch, seqKv, valueDim};
        long[] oShape = rank == 4 ? new long[]{batch, seqQ, h, valueDim} : new long[]{batch, seqQ, valueDim};
        double scale = scaleArg != 0.0 ? scaleArg : 1.0 / Math.sqrt(headDim);
        INDArray q = Nd4j.zeros(type, qShape);
        INDArray k = Nd4j.zeros(type, kShape);
        INDArray v = Nd4j.zeros(type, vShape);
        INDArray dO = Nd4j.zeros(type, oShape);
        Case c = new Case(label, opName, type);
        c.steps = steps;
        c.operands.add(Operand.fed("q", q));
        c.operands.add(Operand.fed("k", k));
        c.operands.add(Operand.fed("v", v));
        c.operands.add(Operand.fed("dO", dO));
        c.tArgs = new double[]{scaleArg};
        c.bArgs = new boolean[]{causal};
        c.iArgs = new long[]{h, hkv};
        c.outputTypes = new DataType[]{type, type, type};
        c.checkedOutputs = 3;
        c.tolerance = type == DataType.FLOAT ? new Tolerance(1.0e-3, 1.0e-3) : new Tolerance(2.0e-2, 2.0e-2);
        final double[][] step = new double[4][];
        c.feed = s -> {
            step[0] = grid(70 * s + 1, (int) length(qShape));
            step[1] = grid(70 * s + 2, (int) length(kShape));
            step[2] = grid(70 * s + 3, (int) length(vShape));
            step[3] = grid(70 * s + 4, (int) length(oShape));
            q.assign(array(step[0], qShape, type));
            k.assign(array(step[1], kShape, type));
            v.assign(array(step[2], vShape, type));
            dO.assign(array(step[3], oShape, type));
        };
        c.check = (s, outputs) -> {
            double[][] expected = attentionBackward(batch, seqQ, seqKv, h, hkv, headDim, valueDim, scale, causal,
                    step[0], step[1], step[2], step[3]);
            String[] names = {"dQ", "dK", "dV"};
            for (int o = 0; o < 3; o++) {
                assertClose(expected[o], read(outputs[o]), c.tolerance, label + " " + names[o] + " at step " + s);
            }
        };
        return c;
    }

    /** dot_product_attention_bp: inputs (q, k, v, eps[, mask]), iArg normalization; outputs dQ, dK, dV. */
    private Case dotProductAttentionBackward(String label, DataType type, int rank, int batch, int heads,
                                             int features, int valueFeatures, int tq, int tk, boolean normalize,
                                             boolean withMask) {
        final int h = rank == 4 ? heads : 1;
        long[] qShape = shape(rank, batch, h, features, tq);
        long[] kShape = shape(rank, batch, h, features, tk);
        long[] vShape = shape(rank, batch, h, valueFeatures, tk);
        long[] eShape = shape(rank, batch, h, valueFeatures, tq);
        INDArray q = Nd4j.zeros(type, qShape);
        INDArray k = Nd4j.zeros(type, kShape);
        INDArray v = Nd4j.zeros(type, vShape);
        INDArray eps = Nd4j.zeros(type, eShape);
        double[] maskValues = keyMask(batch, tk);
        Case c = new Case(label, "dot_product_attention_bp", type);
        c.operands.add(Operand.fed("q", q));
        c.operands.add(Operand.fed("k", k));
        c.operands.add(Operand.fed("v", v));
        c.operands.add(Operand.fed("eps", eps));
        if (withMask) c.operands.add(Operand.fed("mask", array(maskValues, new long[]{batch, tk}, type)));
        c.iArgs = new long[]{normalize ? 1 : 0};
        c.outputTypes = new DataType[]{type, type, type};
        c.checkedOutputs = 3;
        c.tolerance = type == DataType.FLOAT ? new Tolerance(1.0e-3, 1.0e-3) : new Tolerance(2.0e-2, 2.0e-2);
        final double[][] step = new double[4][];
        c.feed = s -> {
            step[0] = grid(80 * s + 1, (int) length(qShape));
            step[1] = grid(80 * s + 2, (int) length(kShape));
            step[2] = grid(80 * s + 3, (int) length(vShape));
            step[3] = grid(80 * s + 4, (int) length(eShape));
            q.assign(array(step[0], qShape, type));
            k.assign(array(step[1], kShape, type));
            v.assign(array(step[2], vShape, type));
            eps.assign(array(step[3], eShape, type));
        };
        c.check = (s, outputs) -> {
            double[][] expected = dpaBackward(batch, h, features, valueFeatures, tq, tk, normalize,
                    withMask ? maskValues : null, step[0], step[1], step[2], step[3]);
            String[] names = {"dQ", "dK", "dV"};
            for (int o = 0; o < 3; o++) {
                assertClose(expected[o], read(outputs[o]), c.tolerance, label + " " + names[o] + " at step " + s);
            }
        };
        return c;
    }

    /** quantized_matmul: MmulHelper::mmul(a, b, c) over [M, K] x [K, N] with integer weights b. */
    private Case quantizedMatmul(String label, DataType aType, DataType bType, int m, int k, int n) {
        long[] aShape = {m, k};
        long[] bShape = {k, n};
        INDArray a = Nd4j.zeros(aType, aShape);
        INDArray b = Nd4j.zeros(bType, bShape);
        Case c = new Case(label, "quantized_matmul", aType);
        c.operands.add(Operand.fed("a", a));
        c.operands.add(Operand.fed("b", b));
        c.outputTypes = new DataType[]{aType};
        c.checkedOutputs = 1;
        c.tolerance = aType == DataType.FLOAT ? new Tolerance(1.0e-4, 1.0e-5) : new Tolerance(1.0e-2, 2.0e-3);
        final double[][] step = new double[2][];
        c.feed = s -> {
            step[0] = grid(90 * s + 1, m * k);
            step[1] = scaled(grid(90 * s + 2, k * n), 64.0 * 3.0);
            a.assign(array(step[0], aShape, aType));
            b.assign(array(step[1], bShape, bType));
        };
        c.check = (s, outputs) -> {
            double[] expected = new double[m * n];
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++) {
                    double sum = 0;
                    for (int kk = 0; kk < k; kk++) sum += step[0][i * k + kk] * step[1][kk * n + j];
                    expected[i * n + j] = sum;
                }
            assertClose(expected, read(outputs[0]), c.tolerance, label + " output at step " + s);
        };
        return c;
    }

    // ── references ──────────────────────────────────────────────────────────

    private interface Tensor4 {
        double at(int b, int s, int h, int d);
    }

    private interface KeyBound {
        int end(int b, int queryRow);
    }

    private interface BiasFn {
        double at(int b, int h, int queryRow, int key);
    }

    /**
     * Softmax attention over BSHD operands, GQA head h reading KV head h / (H / Hkv), keys
     * [0, bound(b, q)). Returns {out [B][Sq][H][Dv], probabilities [B][H][Sq][kvLen]} (zero
     * probability for keys past the bound).
     */
    private static double[][] attention(int batch, int seqQ, int heads, int kvHeads, int headDim, int valueDim,
                                        int kvLen, double scale, Tensor4 query, Tensor4 key, Tensor4 value,
                                        BiasFn bias, KeyBound bound) {
        return attention(batch, seqQ, heads, kvHeads, headDim, valueDim, kvLen, scale, query, key, value,
                bias, (b, r) -> 0, bound);
    }

    private static double[][] attention(int batch, int seqQ, int heads, int kvHeads, int headDim, int valueDim,
                                        int kvLen, double scale, Tensor4 query, Tensor4 key, Tensor4 value,
                                        BiasFn bias, KeyBound startBound, KeyBound bound) {
        int group = heads / kvHeads;
        double[] out = new double[batch * seqQ * heads * valueDim];
        double[] probabilities = new double[batch * heads * seqQ * kvLen];
        for (int b = 0; b < batch; b++)
            for (int r = 0; r < seqQ; r++)
                for (int h = 0; h < heads; h++) {
                    int kvh = h / group;
                    int start = Math.max(0, startBound.end(b, r));
                    int end = bound.end(b, r);
                    double[] scores = new double[end];
                    double max = Double.NEGATIVE_INFINITY;
                    for (int k = start; k < end; k++) {
                        double dot = 0;
                        for (int d = 0; d < headDim; d++) dot += query.at(b, r, h, d) * key.at(b, k, kvh, d);
                        scores[k] = dot * scale + (bias == null ? 0.0 : bias.at(b, h, r, k));
                        max = Math.max(max, scores[k]);
                    }
                    double sum = 0;
                    for (int k = start; k < end; k++) {
                        scores[k] = Math.exp(scores[k] - max);
                        sum += scores[k];
                    }
                    for (int k = start; k < end; k++) {
                        double p = scores[k] / sum;
                        probabilities[((b * heads + h) * seqQ + r) * kvLen + k] = p;
                        for (int d = 0; d < valueDim; d++) {
                            out[((b * seqQ + r) * heads + h) * valueDim + d] += p * value.at(b, k, kvh, d);
                        }
                    }
                }
        return new double[][]{out, probabilities};
    }

    /**
     * Softmax attention backward over BSHD (rank 3: H = Hkv = 1): dV = P^T dO,
     * dS = P (dO V^T - rowsum(dO o O)), dQ = scale dS K, dK = scale dS^T Q, with GQA dK/dV summed
     * over the heads of each KV group and the causal limit q + max(Sk - Sq, 0) + 1.
     */
    private static double[][] attentionBackward(int batch, int seqQ, int seqKv, int heads, int kvHeads, int headDim,
                                                int valueDim, double scale, boolean causal, double[] q, double[] k,
                                                double[] v, double[] dO) {
        int group = heads / kvHeads;
        int offset = Math.max(seqKv - seqQ, 0);
        double[] dq = new double[q.length];
        double[] dk = new double[k.length];
        double[] dv = new double[v.length];
        for (int b = 0; b < batch; b++)
            for (int h = 0; h < heads; h++)
                for (int r = 0; r < seqQ; r++) {
                    int kvh = h / group;
                    int end = causal ? Math.min(r + offset + 1, seqKv) : seqKv;
                    double[] p = new double[end];
                    double[] dp = new double[end];
                    double max = Double.NEGATIVE_INFINITY;
                    for (int key = 0; key < end; key++) {
                        double dot = 0;
                        for (int d = 0; d < headDim; d++) {
                            dot += q[idx4(b, r, h, d, seqQ, heads, headDim)]
                                    * k[idx4(b, key, kvh, d, seqKv, kvHeads, headDim)];
                        }
                        p[key] = dot * scale;
                        max = Math.max(max, p[key]);
                        double g = 0;
                        for (int d = 0; d < valueDim; d++) {
                            g += dO[idx4(b, r, h, d, seqQ, heads, valueDim)]
                                    * v[idx4(b, key, kvh, d, seqKv, kvHeads, valueDim)];
                        }
                        dp[key] = g;
                    }
                    double sum = 0;
                    for (int key = 0; key < end; key++) {
                        p[key] = Math.exp(p[key] - max);
                        sum += p[key];
                    }
                    double delta = 0;
                    for (int key = 0; key < end; key++) {
                        p[key] /= sum;
                        delta += p[key] * dp[key];
                    }
                    for (int key = 0; key < end; key++) {
                        double ds = p[key] * (dp[key] - delta) * scale;
                        for (int d = 0; d < valueDim; d++) {
                            dv[idx4(b, key, kvh, d, seqKv, kvHeads, valueDim)] +=
                                    p[key] * dO[idx4(b, r, h, d, seqQ, heads, valueDim)];
                        }
                        for (int d = 0; d < headDim; d++) {
                            dq[idx4(b, r, h, d, seqQ, heads, headDim)] +=
                                    ds * k[idx4(b, key, kvh, d, seqKv, kvHeads, headDim)];
                            dk[idx4(b, key, kvh, d, seqKv, kvHeads, headDim)] +=
                                    ds * q[idx4(b, r, h, d, seqQ, heads, headDim)];
                        }
                    }
                }
        return new double[][]{dq, dk, dv};
    }

    /** dot_product_attention over [B][H][F][T] (rank 3: H = 1): {out [B][H][Fv][Tq], weights [B][H][Tk][Tq]}. */
    private static double[][] dpaForward(int batch, int heads, int features, int valueFeatures, int tq, int tk,
                                         boolean normalize, double[] mask, double[] q, double[] k, double[] v) {
        double[] out = new double[batch * heads * valueFeatures * tq];
        double[] weights = new double[batch * heads * tk * tq];
        for (int b = 0; b < batch; b++)
            for (int h = 0; h < heads; h++)
                for (int r = 0; r < tq; r++) {
                    double[] w = dpaWeights(b, h, r, heads, features, tq, tk, normalize, mask, q, k);
                    for (int key = 0; key < tk; key++) {
                        weights[idx4(b, h, key, r, heads, tk, tq)] = w[key];
                        for (int f = 0; f < valueFeatures; f++) {
                            out[idx4(b, h, f, r, heads, valueFeatures, tq)] +=
                                    w[key] * v[idx4(b, h, f, key, heads, valueFeatures, tk)];
                        }
                    }
                }
        return new double[][]{out, weights};
    }

    private static double[] dpaWeights(int b, int h, int r, int heads, int features, int tq, int tk,
                                       boolean normalize, double[] mask, double[] q, double[] k) {
        double[] w = new double[tk];
        double max = Double.NEGATIVE_INFINITY;
        for (int key = 0; key < tk; key++) {
            if (mask != null && mask[b * tk + key] == 0.0) {
                w[key] = Double.NEGATIVE_INFINITY;
                continue;
            }
            double dot = 0;
            for (int f = 0; f < features; f++) {
                dot += q[idx4(b, h, f, r, heads, features, tq)] * k[idx4(b, h, f, key, heads, features, tk)];
            }
            w[key] = normalize ? dot / Math.sqrt(features) : dot;
            max = Math.max(max, w[key]);
        }
        double sum = 0;
        for (int key = 0; key < tk; key++) {
            w[key] = w[key] == Double.NEGATIVE_INFINITY ? 0.0 : Math.exp(w[key] - max);
            sum += w[key];
        }
        for (int key = 0; key < tk; key++) w[key] /= sum;
        return w;
    }

    /** dot_product_attention_bp over [B][H][F][T]: {dQ, dK, dV}. */
    private static double[][] dpaBackward(int batch, int heads, int features, int valueFeatures, int tq, int tk,
                                          boolean normalize, double[] mask, double[] q, double[] k, double[] v,
                                          double[] eps) {
        double[] dq = new double[q.length];
        double[] dk = new double[k.length];
        double[] dv = new double[v.length];
        double factor = normalize ? 1.0 / Math.sqrt(features) : 1.0;
        for (int b = 0; b < batch; b++)
            for (int h = 0; h < heads; h++)
                for (int r = 0; r < tq; r++) {
                    double[] w = dpaWeights(b, h, r, heads, features, tq, tk, normalize, mask, q, k);
                    double[] dp = new double[tk];
                    double delta = 0;
                    for (int key = 0; key < tk; key++) {
                        for (int f = 0; f < valueFeatures; f++) {
                            double e = eps[idx4(b, h, f, r, heads, valueFeatures, tq)];
                            dp[key] += v[idx4(b, h, f, key, heads, valueFeatures, tk)] * e;
                            dv[idx4(b, h, f, key, heads, valueFeatures, tk)] += w[key] * e;
                        }
                        delta += w[key] * dp[key];
                    }
                    for (int key = 0; key < tk; key++) {
                        double ds = w[key] * (dp[key] - delta) * factor;
                        for (int f = 0; f < features; f++) {
                            dq[idx4(b, h, f, r, heads, features, tq)] += ds * k[idx4(b, h, f, key, heads, features, tk)];
                            dk[idx4(b, h, f, key, heads, features, tk)] += ds * q[idx4(b, h, f, r, heads, features, tq)];
                        }
                    }
                }
        return new double[][]{dq, dk, dv};
    }

    // ── runner ──────────────────────────────────────────────────────────────

    private interface StepFeed {
        void apply(int step);
    }

    private interface StepCheck {
        void check(int step, INDArray[] outputs);
    }

    /** A graph operand: a fed placeholder bound to {@code array}, or an empty constant of {@code type}. */
    private static final class Operand {
        final String name;
        final DataType type;
        final INDArray array;

        private Operand(String name, DataType type, INDArray array) {
            this.name = name;
            this.type = type;
            this.array = array;
        }

        static Operand fed(String name, INDArray array) {
            return new Operand(name, array.dataType(), array);
        }

        static Operand empty(String name, DataType type) {
            return new Operand(name, type, null);
        }
    }

    private static final class Case {
        final String label;
        final String opName;
        final List<Operand> operands = new ArrayList<>();
        long[] iArgs = new long[0];
        double[] tArgs = new double[0];
        boolean[] bArgs = new boolean[0];
        DataType[] outputTypes;
        int checkedOutputs;
        int steps = STEPS;
        Tolerance tolerance;
        /** Mutates the fed arrays in place (assign keeps them bound to the plan) for one step. */
        StepFeed feed = s -> { };
        StepCheck check;

        Case(String label, String opName, DataType type) {
            this.label = label;
            this.opName = opName;
            this.tolerance = Tolerance.of(type);
        }
    }

    private static final class Graph implements AutoCloseable {
        final SameDiff sameDiff;
        final String[] outputNames;
        final Map<String, INDArray> feeds;

        private Graph(SameDiff sameDiff, String[] outputNames, Map<String, INDArray> feeds) {
            this.sameDiff = sameDiff;
            this.outputNames = outputNames;
            this.feeds = feeds;
        }

        static Graph build(Case c) {
            SameDiff sameDiff = SameDiff.create();
            Map<String, INDArray> feeds = new LinkedHashMap<>();
            SDVariable[] variables = new SDVariable[c.operands.size()];
            for (int i = 0; i < variables.length; i++) {
                Operand operand = c.operands.get(i);
                if (operand.array == null) {
                    variables[i] = sameDiff.constant(operand.name, Nd4j.empty(operand.type));
                } else {
                    variables[i] = sameDiff.placeHolder(operand.name, operand.type, operand.array.shape());
                    feeds.put(operand.name, operand.array);
                }
            }
            NamedOp op = new NamedOp(c.opName, c.outputTypes, sameDiff, variables);
            if (c.iArgs.length != 0) op.addIArgument(c.iArgs);
            if (c.tArgs.length != 0) op.addTArgument(c.tArgs);
            if (c.bArgs.length != 0) op.addBArgument(c.bArgs);
            SDVariable[] outputs = op.outputVariables();
            assertEquals(c.outputTypes.length, outputs.length, c.label + ": graph output count");
            String[] outputNames = new String[outputs.length];
            for (int o = 0; o < outputs.length; o++) {
                outputNames[o] = OUTPUT + o;
                sameDiff.updateVariableNameAndReference(outputs[o], outputNames[o]);
            }
            sameDiff.getSessions().clear();
            sameDiff.setDspAutoCompileEnabled(true);
            sameDiff.setDspNativeAutoCompileEnabled(true);
            sameDiff.setDspFallbackToAutoIfTritonUnavailable(false);
            sameDiff.compileDynamicShapePlan(outputNames).assignDevices(Collections.singletonMap(
                    Nd4j.getAffinityManager().getDeviceForCurrentThread(), 1L));
            return new Graph(sameDiff, outputNames, feeds);
        }

        INDArray[] run() {
            Map<String, INDArray> results = sameDiff.output(feeds, outputNames);
            INDArray[] out = new INDArray[outputNames.length];
            for (int o = 0; o < out.length; o++) out[o] = results.get(outputNames[o]);
            return out;
        }

        @Override
        public void close() {
            sameDiff.close();
        }
    }

    private void run(Case c) {
        cases++;
        try {
            runChecked(c);
            log.info("{}: PASS", c.label);
        } catch (Throwable t) {
            String message = t.getMessage() == null ? t.getClass().getSimpleName() : t.getMessage();
            failures.add(c.label + ": " + (t instanceof AssertionError ? "" : t.getClass().getSimpleName() + ": ")
                    + message);
            log.warn("{}: FAIL", c.label, t);
        }
    }

    /**
     * ADR-0159 / ADR-0184: compiled lanes decline INT8 KV caches and route them to native
     * quantised attention under AUTO. Verify both halves: strict VULKAN mode fails closed
     * with an explicit INT8 KV diagnostic (never silently mislowering INT8 bytes as float),
     * and AUTO mode executes all steps with exact cache quantisation and attention parity.
     */
    private void runInt8Quantised(Supplier<Case> factory) {
        cases++;
        Case strictCase = factory.get();
        try {
            assertEquals(1, nativeOps.setDevice(selectedDeviceId), strictCase.label + ": setDevice must succeed");
            // 1. Strict VULKAN mode must fail closed on INT8 KV caches.
            boolean rejected = false;
            String rejectMessage = "";
            try (Graph graph = Graph.build(strictCase)) {
                strictCase.feed.apply(0);
                graph.run();
            } catch (Throwable expected) {
                rejected = true;
                rejectMessage = expected.getMessage() == null ? expected.toString() : expected.getMessage();
            }
            assertTrue(rejected, strictCase.label + ": strict VULKAN mode must reject INT8 KV caches");
            final String observedRejectMessage = rejectMessage;
            assertTrue(observedRejectMessage.contains("INT8 KV") || observedRejectMessage.contains("INT8"),
                    () -> strictCase.label + ": unexpected strict VULKAN rejection message: " + observedRejectMessage);

            // 2. AUTO mode executes quantised KV-cache attention via native with full parity.
            Case autoCase = factory.get();
            String savedMode = System.getProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE);
            System.clearProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE);
            try (Graph graph = Graph.build(autoCase)) {
                for (int step = 0; step < autoCase.steps; step++) {
                    autoCase.feed.apply(step);
                    INDArray[] outputs = graph.run();
                    for (int o = 0; o < autoCase.checkedOutputs; o++) {
                        assertNotNull(outputs[o], autoCase.label + ": no output[" + o + "] at step " + step);
                        assertEquals(autoCase.outputTypes[o], outputs[o].dataType(),
                                autoCase.label + ": output[" + o + "] dtype at step " + step);
                    }
                    autoCase.check.check(step, outputs);
                }
            } finally {
                if (savedMode != null) {
                    System.setProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE, savedMode);
                }
            }
            log.info("{}: PASS", strictCase.label);
        } catch (Throwable t) {
            String message = t.getMessage() == null ? t.getClass().getSimpleName() : t.getMessage();
            failures.add(strictCase.label + ": " + (t instanceof AssertionError ? "" : t.getClass().getSimpleName() + ": ")
                    + message);
            log.warn("{}: FAIL", strictCase.label, t);
        }
    }

    private void report() {
        if (!failures.isEmpty()) {
            fail(failures.size() + " of " + cases + " cases failed:\n" + String.join("\n", failures));
        }
    }

    private void runChecked(Case c) {
        final String label = c.label;
        assertEquals(1, nativeOps.setDevice(selectedDeviceId), label + ": setDevice must succeed");
        DspDiagnostics.clear();
        // GRAPH_REPLAY for the vulkan_backend capture/replay JSON summary (device_name,
        // num_dispatches, replay_count: libnd4j/include/graph/impl/DspDiagnostics.cpp:677-699);
        // FALLBACK so assertNoFallbacks below observes rather than vacuously passes — the
        // native ring only records a category's events while that category is enabled.
        String diagnosticJson;
        try (DspDiagnostics.Scope replayEvents = DspDiagnostics.scope(
                     DspDiagnostics.GRAPH_REPLAY | DspDiagnostics.FALLBACK);
             Graph graph = Graph.build(c)) {
            for (int step = 0; step < c.steps; step++) {
                c.feed.apply(step);
                INDArray[] outputs = graph.run();
                for (int o = 0; o < c.checkedOutputs; o++) {
                    assertNotNull(outputs[o], label + ": no output[" + o + "] at step " + step);
                    assertEquals(c.outputTypes[o], outputs[o].dataType(),
                            label + ": output[" + o + "] dtype at step " + step);
                }
                c.check.check(step, outputs);
            }
            DspPlanAssertions.assertOpPresentInPlan(graph.sameDiff, c.opName, label);
            DspPlanAssertions.assertFullyReplaying(graph.sameDiff, label);
            assertTrue(DspPlanAssertions.getTotalGraphReplays(graph.sameDiff) > 0,
                    label + ": no graph replay was recorded");
            DspPlanAssertions.assertAllSegmentsCompiledWith(graph.sameDiff, "Vulkan", label);
            DspPlanAssertions.assertNoSlotBySlotFallback(graph.sameDiff, label);
            DspPlanAssertions.assertNoFallbacks(graph.sameDiff, label);
            diagnosticJson = nativeOps.dspDiagGetJsonReport();
        }

        assertNotNull(diagnosticJson, label + ": Vulkan diagnostic report is null");
        assertTrue(diagnosticJson.contains("vulkan_backend CAPTURE_DONE"),
                () -> label + ": no real Vulkan capture event:\n" + diagnosticJson);
        assertTrue(diagnosticJson.contains("vulkan_backend REPLAY_DONE"),
                () -> label + ": no real Vulkan replay event:\n" + diagnosticJson);
        assertTrue(jsonLongMetric(diagnosticJson, "num_dispatches") >= 1,
                () -> label + ": the op recorded no compute dispatch:\n" + diagnosticJson);
        assertTrue(jsonLongMetric(diagnosticJson, "replay_count") > 0,
                () -> label + ": replay_count must be positive:\n" + diagnosticJson);
        assertEquals(selectedDeviceName, jsonStringMetric(diagnosticJson, "device_name"),
                label + ": replay ran on a different Vulkan device");
        if (Boolean.getBoolean("nd4j.vulkan.test.requireHardware")) {
            String lower = selectedDeviceName.toLowerCase(Locale.ROOT);
            assertFalse(lower.contains("lavapipe") || lower.contains("llvmpipe"),
                    label + ": strict hardware mode selected a software device");
        }
    }

    private static final class Tolerance {
        static final Tolerance EXACT = new Tolerance(0.0, 0.0);
        final double abs;
        final double rel;

        Tolerance(double abs, double rel) {
            this.abs = abs;
            this.rel = rel;
        }

        Tolerance plus(double extraAbs, double extraRel) {
            return new Tolerance(abs + extraAbs, rel + extraRel);
        }

        static Tolerance of(DataType type) {
            switch (type) {
                case HALF:
                    return new Tolerance(4.0e-3, 2.0e-3);
                case BFLOAT16:
                    return new Tolerance(3.0e-2, 1.6e-2);
                case FLOAT:
                    return new Tolerance(2.0e-4, 2.0e-4);
                default:
                    return EXACT;
            }
        }
    }

    private static void assertClose(double[] expected, double[] actual, Tolerance tolerance, String context) {
        assertNotNull(actual, context + ": actual output is null");
        assertEquals(expected.length, actual.length, context + ": output length");
        for (int i = 0; i < expected.length; i++) {
            double difference = Math.abs(expected[i] - actual[i]);
            double allowed = tolerance.abs + tolerance.rel * Math.abs(expected[i]);
            if (!(difference <= allowed)) {
                fail(context + ": element[" + i + "] expected=" + expected[i] + " actual=" + actual[i]
                        + " difference=" + difference + " allowed=" + allowed);
            }
        }
    }

    private static long jsonLongMetric(String json, String key) {
        Matcher matcher = Pattern.compile("\"" + Pattern.quote(key) + "\"\\s*:\\s*([0-9]+)").matcher(json);
        assertTrue(matcher.find(), () -> "Missing Vulkan diagnostic metric '" + key + "':\n" + json);
        return Long.parseLong(matcher.group(1));
    }

    private static String jsonStringMetric(String json, String key) {
        Matcher matcher = Pattern.compile("\"" + Pattern.quote(key) + "\"\\s*:\\s*\"([^\"]+)\"").matcher(json);
        assertTrue(matcher.find(), () -> "Missing Vulkan diagnostic metric '" + key + "':\n" + json);
        return matcher.group(1);
    }

    /**
     * Graph facade for a registered native op by name with fixed output dtypes. Shape inference
     * and execution come from the registered descriptor.
     */
    private static final class NamedOp extends DynamicCustomOp {
        private final DataType[] outputTypes;

        private NamedOp(String opName, DataType[] outputTypes, SameDiff sameDiff, SDVariable... inputs) {
            super(opName);
            this.outputTypes = outputTypes;
            setSameDiff(sameDiff);
            setInstanceId();
            sameDiff.addArgsFor(inputs, this);
        }

        @Override
        public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
            return Arrays.asList(outputTypes);
        }

        @Override
        public int getNumOutputs() {
            return outputTypes.length;
        }
    }

    // ── values and layouts ──────────────────────────────────────────────────

    /** Deterministic values k/64, |k| <= 32: exact in f32, f16 and bf16. */
    private static double[] grid(int seed, int n) {
        double[] out = new double[n];
        long base = seed * 104729L;
        for (int i = 0; i < n; i++) {
            long mix = i * 1103L + base + (i >>> 5) * 13L + (i % 7) * 389L;
            out[i] = (Math.floorMod(mix, 65L) - 32L) / 64.0;
        }
        return out;
    }

    private static double[] scaled(double[] values, double factor) {
        double[] out = new double[values.length];
        for (int i = 0; i < values.length; i++) out[i] = Math.rint(values[i] * factor * 64.0) / 64.0;
        return out;
    }

    private static double[] toDouble(float[] values) {
        double[] out = new double[values.length];
        for (int i = 0; i < values.length; i++) out[i] = values[i];
        return out;
    }

    /** Key mask [B, Tk]: every fourth key skipped, key 0 always kept. */
    private static double[] keyMask(int batch, int tk) {
        double[] mask = new double[batch * tk];
        for (int b = 0; b < batch; b++)
            for (int k = 0; k < tk; k++) mask[b * tk + k] = (k + b) % 4 == 3 && k != 0 ? 0.0 : 1.0;
        return mask;
    }

    private static INDArray array(double[] values, long[] shape, DataType type) {
        float[] data = new float[values.length];
        for (int i = 0; i < data.length; i++) data[i] = (float) values[i];
        INDArray result = Nd4j.create(data, shape, type);
        assertEquals(type, result.dataType(), "generated operand dtype");
        assertArrayEquals(shape, result.shape(), "generated operand shape");
        return result;
    }

    private static double[] read(INDArray array) {
        float[] values = array.dup('c').toFloatVector();
        double[] out = new double[values.length];
        for (int i = 0; i < values.length; i++) out[i] = values[i];
        return out;
    }

    private static long[] shape(int rank, int batch, int heads, int rows, int cols) {
        return rank == 4 ? new long[]{batch, heads, rows, cols} : new long[]{batch, rows, cols};
    }

    private static int idx4(int a, int b, int c, int d, int bExtent, int cExtent, int dExtent) {
        return ((a * bExtent + b) * cExtent + c) * dExtent + d;
    }

    private static long length(long[] shape) {
        long n = 1;
        for (long d : shape) n *= d;
        return n;
    }
}
