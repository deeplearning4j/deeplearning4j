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

package org.eclipse.deeplearning4j.llm.generation;

import org.eclipse.deeplearning4j.llm.generation.kvcache.KvCacheStrategy;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.execution.NativeExpertStreamStore;
import org.nd4j.ggml.architecture.ArchitectureConfig;
import org.nd4j.ggml.architecture.RoutedMoeFfn;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.convert.GGMLToSameDiffConverter;
import org.nd4j.ggml.format.GGMLDataType;
import org.nd4j.ggml.format.GGUFReader;
import org.nd4j.ggml.format.GGUFWriter;
import org.nd4j.ggml.quantization.Q4_0Quantizer;
import org.nd4j.autodiff.samediff.serde.ModelSizeInfo;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MoeStreamFfn;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * End-to-end tests for native NVMe SSD / tiered Mixture-of-Experts weight offloading
 * ({@link NativeExpertStreamStore}, {@link MoeStreamFfn}, {@link RoutedMoeFfn}, and
 * {@link GenerationRuntimeBudget} wide-prefill budgeting) on both CPU and CUDA backends.
 */
class SsdExpertStreamOffloadTest {

    private static final int D_IN = 64;
    private static final int H_EXP = 32;
    private static final int NUM_EXPERTS = 12;
    private static final int TOP_K = 2;
    private static final double TOL = 1e-4;

    private static float[] deterministicFloats(int seed, int count) {
        float[] out = new float[count];
        for (int i = 0; i < count; i++) {
            out[i] = (float) (0.25 * Math.sin(0.37 * i + 1.13 * seed + 0.19 * Math.cos(0.71 * i * seed)));
        }
        return out;
    }

    private static byte[] floatArrayToLittleEndianBytes(float[] data) {
        ByteBuffer bb = ByteBuffer.allocate(data.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : data) bb.putFloat(v);
        return bb.array();
    }

    private static void writeShardWithPadding(Path file, int prefixPadBytes, byte[] payload) throws IOException {
        byte[] full = new byte[prefixPadBytes + payload.length];
        System.arraycopy(payload, 0, full, prefixPadBytes, payload.length);
        Files.write(file, full);
    }

    private static Stream<Arguments> tierAndIoConfigs() {
        return Stream.of(
                Arguments.of("3tier_uring_separate", NativeExpertStreamStore.TierMode.DISCRETE_3TIER, true, false),
                Arguments.of("2tier_uring_separate", NativeExpertStreamStore.TierMode.UNIFIED_2TIER, true, false),
                Arguments.of("3tier_pread_fused", NativeExpertStreamStore.TierMode.DISCRETE_3TIER, false, true),
                Arguments.of("auto_uring_fused", NativeExpertStreamStore.TierMode.AUTO, true, true)
        );
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("tierAndIoConfigs")
    @DisplayName("Dense SwiGLU SSD streaming matches resident MoeIndexedFfn across decode, overlap, and multi-wave prefill")
    void testDenseSwiGluParity_3TierAnd2Tier(String name,
                                             NativeExpertStreamStore.TierMode tierMode,
                                             boolean useIoUring,
                                             boolean fusedGateUp,
                                             @TempDir Path tempDir) throws Exception {
        // Intentionally non-4096-aligned offsets to verify O_DIRECT bounce-buffer alignment slicing.
        final int gateOff = 137;
        final int upOff = 509;
        final int downOff = 1031;

        float[] gateData = fusedGateUp ? null : deterministicFloats(11, NUM_EXPERTS * H_EXP * D_IN);
        float[] upData = deterministicFloats(22, NUM_EXPERTS * (fusedGateUp ? 2 * H_EXP : H_EXP) * D_IN);
        float[] downData = deterministicFloats(33, NUM_EXPERTS * D_IN * H_EXP);

        Path gateFile = tempDir.resolve("gate.bin");
        Path upFile = tempDir.resolve("up.bin");
        Path downFile = tempDir.resolve("down.bin");
        if (!fusedGateUp) {
            writeShardWithPadding(gateFile, gateOff, floatArrayToLittleEndianBytes(gateData));
        }
        writeShardWithPadding(upFile, upOff, floatArrayToLittleEndianBytes(upData));
        writeShardWithPadding(downFile, downOff, floatArrayToLittleEndianBytes(downData));

        long gatePieceBytes = fusedGateUp ? 0L : (long) H_EXP * D_IN * 4L;
        long upPieceBytes = (long) (fusedGateUp ? 2 * H_EXP : H_EXP) * D_IN * 4L;
        long downPieceBytes = (long) D_IN * H_EXP * 4L;
        long expertTotalBytes = gatePieceBytes + upPieceBytes + downPieceBytes;

        // Tier-0 holds only 4 of 12 experts; Tier-1 host warm cache holds 8 of 12 experts.
        NativeExpertStreamStore.Config cfg = NativeExpertStreamStore.Config.builder()
                .tierMode(tierMode)
                .deviceCacheBytes(expertTotalBytes * 4L)
                .hostCacheBytes(expertTotalBytes * 8L)
                .useIoUring(useIoUring)
                .useODirect(true)
                .build();

        try (NativeExpertStreamStore store = NativeExpertStreamStore.create(cfg);
             INDArray wGate = fusedGateUp ? null : Nd4j.createFromArray(gateData).reshape(NUM_EXPERTS, H_EXP, D_IN);
             INDArray wUp = Nd4j.createFromArray(upData).reshape(NUM_EXPERTS, fusedGateUp ? 2 * H_EXP : H_EXP, D_IN);
             INDArray wDown = Nd4j.createFromArray(downData).reshape(NUM_EXPERTS, D_IN, H_EXP)) {

            NativeExpertStreamStore.LayerSpec.LayerSpecBuilder lb = NativeExpertStreamStore.LayerSpec.builder()
                    .layerIdx(0)
                    .numExperts(NUM_EXPERTS)
                    .topK(TOP_K)
                    .dIn(D_IN)
                    .hExp(H_EXP)
                    .fusedGateUp(fusedGateUp)
                    .up(NativeExpertStreamStore.PieceSpec.builder()
                            .shardPath(upFile.toAbsolutePath().toString())
                            .baseOffsetBytes(upOff)
                            .expertStrideBytes(upPieceBytes)
                            .pieceBytes(upPieceBytes)
                            .rows(fusedGateUp ? 2L * H_EXP : H_EXP)
                            .rowBytes(D_IN * 4L)
                            .quantType(-1)
                            .dataType(DataType.FLOAT)
                            .build())
                    .down(NativeExpertStreamStore.PieceSpec.builder()
                            .shardPath(downFile.toAbsolutePath().toString())
                            .baseOffsetBytes(downOff)
                            .expertStrideBytes(downPieceBytes)
                            .pieceBytes(downPieceBytes)
                            .rows(D_IN)
                            .rowBytes(H_EXP * 4L)
                            .quantType(-1)
                            .dataType(DataType.FLOAT)
                            .build());
            if (!fusedGateUp) {
                lb.gate(NativeExpertStreamStore.PieceSpec.builder()
                        .shardPath(gateFile.toAbsolutePath().toString())
                        .baseOffsetBytes(gateOff)
                        .expertStrideBytes(gatePieceBytes)
                        .pieceBytes(gatePieceBytes)
                        .rows(H_EXP)
                        .rowBytes(D_IN * 4L)
                        .quantType(-1)
                        .dataType(DataType.FLOAT)
                        .build());
            }
            store.registerLayer(lb.build());
            store.finalizeLayout();

            // Step 1: cold decode (experts 0, 1) -> 2 misses
            verifyStepParity(store, wGate, wUp, wDown, fusedGateUp,
                    new int[][]{{0, 1}}, new float[][]{{0.6f, 0.4f}}, 101);
            // Step 2: mixed hit/miss overlap (expert 0 hit + expert 2 miss) -> triggers overlap wave
            verifyStepParity(store, wGate, wUp, wDown, fusedGateUp,
                    new int[][]{{0, 2}, {1, 3}}, new float[][]{{0.55f, 0.45f}, {0.3f, 0.7f}}, 102);
            // Step 3: pure Tier-0 hit (experts 0, 1, 2, 3 all resident)
            verifyStepParity(store, wGate, wUp, wDown, fusedGateUp,
                    new int[][]{{2, 3}, {0, 1}}, new float[][]{{0.5f, 0.5f}, {0.8f, 0.2f}}, 103);
            // Step 4: evict into Tier-1 (load 4,5,6,7), then reload 0,1 (Tier-1 host hits on discrete GPU!)
            verifyStepParity(store, wGate, wUp, wDown, fusedGateUp,
                    new int[][]{{4, 5}, {6, 7}}, new float[][]{{0.5f, 0.5f}, {0.6f, 0.4f}}, 104);
            verifyStepParity(store, wGate, wUp, wDown, fusedGateUp,
                    new int[][]{{0, 1}}, new float[][]{{0.65f, 0.35f}}, 105);
            // Step 5: wide prefill touching ALL 12 experts with 4-slot Tier-0 -> exercises multi-wave split!
            int[][] allIdx = new int[12][2];
            float[][] allWgt = new float[12][2];
            for (int t = 0; t < 12; t++) {
                allIdx[t][0] = t;
                allIdx[t][1] = (t + 5) % NUM_EXPERTS;
                allWgt[t][0] = 0.6f;
                allWgt[t][1] = 0.4f;
            }
            verifyStepParity(store, wGate, wUp, wDown, fusedGateUp, allIdx, allWgt, 106);

            NativeExpertStreamStore.Stats stats = store.getStats();
            assertEquals(4, stats.getTotalDeviceSlots());
            assertTrue(stats.getTier0Hits() > 0, "Expected Tier-0 hits: " + stats);
            assertTrue(stats.getOverlapWaves() > 0, "Expected hit/miss overlap waves: " + stats);
            assertTrue(stats.getMultiWaveSplits() > 0, "Expected multi-wave split on 12-expert prefill: " + stats);
            if (!useIoUring) {
                assertTrue(stats.getIoBackendCode() == 5 || stats.getIoBackendCode() == 6
                                || stats.getIoBackendCode() == 3 || stats.getIoBackendCode() == 4,
                        "Expected parallel pread or Win32 IOCP when io_uring is disabled: " + stats);
            }
            if (Nd4j.getBackendDeviceType().isGpu()
                    && stats.getEffectiveTierMode() == NativeExpertStreamStore.TierMode.DISCRETE_3TIER) {
                assertTrue(stats.getTier1HostHits() > 0, "Expected Tier-1 pinned host hits on discrete GPU: " + stats);
            }
        }
    }

    @Test
    @DisplayName("GGML-packed Q4_0 SSD streaming matches resident GGML-packed MoeIndexedFfn")
    void testGgmlQuantizedQ4_0Parity(@TempDir Path tempDir) throws Exception {
        final int q4Code = GGMLDataType.GGML_TYPE_Q4_0.toMoeGgmlQuantType();
        final int blocksPerIn = D_IN / 32;
        final int blocksPerH = H_EXP / 32;
        final long gateRowBytes = blocksPerIn * 18L;
        final long upRowBytes = blocksPerIn * 18L;
        final long downRowBytes = blocksPerH * 18L;

        Q4_0Quantizer quantizer = new Q4_0Quantizer();
        byte[] gatePacked = quantizer.quantize(deterministicFloats(41, NUM_EXPERTS * H_EXP * D_IN));
        byte[] upPacked = quantizer.quantize(deterministicFloats(42, NUM_EXPERTS * H_EXP * D_IN));
        byte[] downPacked = quantizer.quantize(deterministicFloats(43, NUM_EXPERTS * D_IN * H_EXP));

        Path shard = tempDir.resolve("q4_0_experts.gguf");
        long gateOff = 256L;
        long upOff = gateOff + gatePacked.length + 77L;
        long downOff = upOff + upPacked.length + 113L;
        byte[] combined = new byte[(int) (downOff + downPacked.length)];
        System.arraycopy(gatePacked, 0, combined, (int) gateOff, gatePacked.length);
        System.arraycopy(upPacked, 0, combined, (int) upOff, upPacked.length);
        System.arraycopy(downPacked, 0, combined, (int) downOff, downPacked.length);
        Files.write(shard, combined);

        long gatePieceBytes = (long) H_EXP * gateRowBytes;
        long upPieceBytes = (long) H_EXP * upRowBytes;
        long downPieceBytes = (long) D_IN * downRowBytes;
        long expertTotalBytes = gatePieceBytes + upPieceBytes + downPieceBytes;

        NativeExpertStreamStore.Config cfg = NativeExpertStreamStore.Config.builder()
                .tierMode(NativeExpertStreamStore.TierMode.AUTO)
                .deviceCacheBytes(expertTotalBytes * 3L)
                .hostCacheBytes(expertTotalBytes * 6L)
                .useIoUring(true)
                .useODirect(true)
                .build();

        try (NativeExpertStreamStore store = NativeExpertStreamStore.create(cfg);
             INDArray wGate = Nd4j.createFromArray(gatePacked).castTo(DataType.UINT8).reshape(NUM_EXPERTS, H_EXP, gateRowBytes);
             INDArray wUp = Nd4j.createFromArray(upPacked).castTo(DataType.UINT8).reshape(NUM_EXPERTS, H_EXP, upRowBytes);
             INDArray wDown = Nd4j.createFromArray(downPacked).castTo(DataType.UINT8).reshape(NUM_EXPERTS, D_IN, downRowBytes)) {

            store.registerLayer(NativeExpertStreamStore.LayerSpec.builder()
                    .layerIdx(0)
                    .numExperts(NUM_EXPERTS)
                    .topK(TOP_K)
                    .dIn(D_IN)
                    .hExp(H_EXP)
                    .fusedGateUp(false)
                    .gate(NativeExpertStreamStore.PieceSpec.builder()
                            .shardPath(shard.toAbsolutePath().toString())
                            .baseOffsetBytes(gateOff)
                            .expertStrideBytes(gatePieceBytes)
                            .pieceBytes(gatePieceBytes)
                            .rows(H_EXP)
                            .rowBytes(gateRowBytes)
                            .quantType(q4Code)
                            .dataType(DataType.UINT8)
                            .build())
                    .up(NativeExpertStreamStore.PieceSpec.builder()
                            .shardPath(shard.toAbsolutePath().toString())
                            .baseOffsetBytes(upOff)
                            .expertStrideBytes(upPieceBytes)
                            .pieceBytes(upPieceBytes)
                            .rows(H_EXP)
                            .rowBytes(upRowBytes)
                            .quantType(q4Code)
                            .dataType(DataType.UINT8)
                            .build())
                    .down(NativeExpertStreamStore.PieceSpec.builder()
                            .shardPath(shard.toAbsolutePath().toString())
                            .baseOffsetBytes(downOff)
                            .expertStrideBytes(downPieceBytes)
                            .pieceBytes(downPieceBytes)
                            .rows(D_IN)
                            .rowBytes(downRowBytes)
                            .quantType(q4Code)
                            .dataType(DataType.UINT8)
                            .build())
                    .build());
            store.finalizeLayout();

            int[][] idxArr = new int[][]{{0, 5}, {2, 9}, {5, 11}, {0, 2}};
            float[][] wgtArr = new float[][]{{0.7f, 0.3f}, {0.4f, 0.6f}, {0.5f, 0.5f}, {0.6f, 0.4f}};
            try (INDArray x = Nd4j.createFromArray(deterministicFloats(77, idxArr.length * D_IN)).reshape(1, idxArr.length, D_IN);
                 INDArray topkIdx = Nd4j.createFromArray(idxArr).castTo(DataType.INT64).reshape(1, idxArr.length, TOP_K);
                 INDArray topkWgt = Nd4j.createFromArray(wgtArr).reshape(1, idxArr.length, TOP_K)) {

                INDArray refOut = Nd4j.exec(new MoeIndexedFfn(x, wGate, wUp, wDown, topkIdx, topkWgt,
                        false, q4Code, q4Code, q4Code))[0];
                INDArray streamOut = Nd4j.exec(new MoeStreamFfn(x, topkIdx, topkWgt,
                        store.getStoreId(), 0, MoeStreamFfn.ACT_SWIGLU, 0.0f, false, false))[0];
                try {
                    double maxDiff = Transforms.abs(refOut.sub(streamOut)).maxNumber().doubleValue();
                    assertTrue(maxDiff < TOL, "Q4_0 SSD stream mismatch: maxDiff=" + maxDiff);
                } finally {
                    refOut.close();
                    streamOut.close();
                }
            }
        }
    }

    @ParameterizedTest(name = "dual_mirror_uring={0}")
    @org.junit.jupiter.params.provider.ValueSource(booleans = {true, false})
    @DisplayName("Dual-NVMe mirror ring splits whole-expert misses and preserves exact output")
    void testDualNvmeMirrorRingParity(boolean useIoUring, @TempDir Path tempDir) throws Exception {
        Path primaryDir = Files.createDirectory(tempDir.resolve("nvme0"));
        Path mirrorDir = Files.createDirectory(tempDir.resolve("nvme1"));

        float[] upData = deterministicFloats(51, NUM_EXPERTS * 2 * H_EXP * D_IN);
        float[] downData = deterministicFloats(52, NUM_EXPERTS * D_IN * H_EXP);
        byte[] upBytes = floatArrayToLittleEndianBytes(upData);
        byte[] downBytes = floatArrayToLittleEndianBytes(downData);

        Path priUp = primaryDir.resolve("up.bin");
        Path priDown = primaryDir.resolve("down.bin");
        Files.write(priUp, upBytes);
        Files.write(priDown, downBytes);
        Files.write(mirrorDir.resolve("up.bin"), upBytes);
        Files.write(mirrorDir.resolve("down.bin"), downBytes);

        long upPiece = (long) (2 * H_EXP) * D_IN * 4L;
        long downPiece = (long) D_IN * H_EXP * 4L;
        long expertTotal = upPiece + downPiece;

        NativeExpertStreamStore.Config cfg = NativeExpertStreamStore.Config.builder()
                .tierMode(NativeExpertStreamStore.TierMode.AUTO)
                .deviceCacheBytes(expertTotal * NUM_EXPERTS)
                .hostCacheBytes(expertTotal * NUM_EXPERTS)
                .useIoUring(useIoUring)
                .useODirect(true)
                .mirrorDir(mirrorDir)
                .mirrorHeadPpm(4500)
                .mirrorMinExperts(2)
                .build();

        try (NativeExpertStreamStore store = NativeExpertStreamStore.create(cfg);
             INDArray wUp = Nd4j.createFromArray(upData).reshape(NUM_EXPERTS, 2 * H_EXP, D_IN);
             INDArray wDown = Nd4j.createFromArray(downData).reshape(NUM_EXPERTS, D_IN, H_EXP)) {

            store.registerLayer(NativeExpertStreamStore.LayerSpec.builder()
                    .layerIdx(0).numExperts(NUM_EXPERTS).topK(TOP_K).dIn(D_IN).hExp(H_EXP).fusedGateUp(true)
                    .up(NativeExpertStreamStore.PieceSpec.builder()
                            .shardPath(priUp.toAbsolutePath().toString())
                            .baseOffsetBytes(0).expertStrideBytes(upPiece).pieceBytes(upPiece)
                            .rows(2L * H_EXP).rowBytes(D_IN * 4L).quantType(-1).dataType(DataType.FLOAT).build())
                    .down(NativeExpertStreamStore.PieceSpec.builder()
                            .shardPath(priDown.toAbsolutePath().toString())
                            .baseOffsetBytes(0).expertStrideBytes(downPiece).pieceBytes(downPiece)
                            .rows(D_IN).rowBytes(H_EXP * 4L).quantType(-1).dataType(DataType.FLOAT).build())
                    .build());
            store.finalizeLayout();

            int[][] idx = new int[][]{{0, 1}, {2, 3}, {4, 5}, {6, 7}, {8, 9}, {10, 11}};
            float[][] wgt = new float[][]{{0.5f, 0.5f}, {0.5f, 0.5f}, {0.5f, 0.5f}, {0.5f, 0.5f}, {0.5f, 0.5f}, {0.5f, 0.5f}};
            verifyStepParity(store, null, wUp, wDown, true, idx, wgt, 201);

            NativeExpertStreamStore.Stats st = store.getStats();
            assertTrue(st.getMirrorRingReads() > 0, "Expected dual-ring mirror reads > 0: " + st);
        }
    }

    @Test
    @DisplayName("Histogram seeding, live auto-EMA persistence, and dynamic memory-floor release/restore")
    void testHistogramSeedingAutoEmaAndPressureReleaseRestore(@TempDir Path tempDir) throws Exception {
        Path histPath = tempDir.resolve("test.expert-histogram");
        float[] upData = deterministicFloats(61, NUM_EXPERTS * 2 * H_EXP * D_IN);
        float[] downData = deterministicFloats(62, NUM_EXPERTS * D_IN * H_EXP);
        Path upFile = tempDir.resolve("up.bin");
        Path downFile = tempDir.resolve("down.bin");
        Files.write(upFile, floatArrayToLittleEndianBytes(upData));
        Files.write(downFile, floatArrayToLittleEndianBytes(downData));

        long upPiece = (long) (2 * H_EXP) * D_IN * 4L;
        long downPiece = (long) D_IN * H_EXP * 4L;
        long expertTotal = upPiece + downPiece;

        // Run 1: autoHistogram records hot experts {3, 7} and saves on close
        NativeExpertStreamStore.Config cfg1 = NativeExpertStreamStore.Config.builder()
                .tierMode(NativeExpertStreamStore.TierMode.AUTO)
                .deviceCacheBytes(expertTotal * 4L)
                .hostCacheBytes(expertTotal * 6L)
                .histogramPath(histPath)
                .autoHistogram(true)
                .autoHistogramFlushTokens(100)
                .build();

        try (NativeExpertStreamStore store1 = NativeExpertStreamStore.create(cfg1);
             INDArray wUp = Nd4j.createFromArray(upData).reshape(NUM_EXPERTS, 2 * H_EXP, D_IN);
             INDArray wDown = Nd4j.createFromArray(downData).reshape(NUM_EXPERTS, D_IN, H_EXP)) {

            registerFusedLayer(store1, upFile, downFile, upPiece, downPiece);
            store1.finalizeLayout();

            for (int step = 0; step < 5; step++) {
                verifyStepParity(store1, null, wUp, wDown, true,
                        new int[][]{{3, 7}}, new float[][]{{0.6f, 0.4f}}, 300 + step);
            }
            assertTrue(store1.saveHistogram(histPath));

            // Dynamic pressure release & restore
            long released = store1.releaseBytes(expertTotal * 2L);
            assertTrue(released >= expertTotal, "Expected released bytes >= 1 expert, got " + released);
            assertTrue(store1.getStats().getActiveDeviceSlots() < store1.getStats().getTotalDeviceSlots());
            // Still executes accurately under reduced capacity
            verifyStepParity(store1, null, wUp, wDown, true,
                    new int[][]{{0, 1}, {2, 3}}, new float[][]{{0.5f, 0.5f}, {0.5f, 0.5f}}, 350);
            store1.restoreCapacity();
            assertEquals(store1.getStats().getTotalDeviceSlots(), store1.getStats().getActiveDeviceSlots());
        }

        assertTrue(Files.exists(histPath), "Expected auto-histogram file to exist");
        String histText = Files.readString(histPath);
        assertTrue(histText.contains("DL4J_EXPERT_HISTOGRAM_V1"), "Missing histogram header");

        // Run 2: fresh store seeded from histPath gets 100% Tier-0 hits on {3, 7} immediately!
        NativeExpertStreamStore.Config cfg2 = NativeExpertStreamStore.Config.builder()
                .tierMode(NativeExpertStreamStore.TierMode.AUTO)
                .deviceCacheBytes(expertTotal * 4L)
                .hostCacheBytes(expertTotal * 6L)
                .histogramPath(histPath)
                .build();

        try (NativeExpertStreamStore store2 = NativeExpertStreamStore.create(cfg2);
             INDArray wUp = Nd4j.createFromArray(upData).reshape(NUM_EXPERTS, 2 * H_EXP, D_IN);
             INDArray wDown = Nd4j.createFromArray(downData).reshape(NUM_EXPERTS, D_IN, H_EXP)) {

            registerFusedLayer(store2, upFile, downFile, upPiece, downPiece);
            store2.finalizeLayout();

            verifyStepParity(store2, null, wUp, wDown, true,
                    new int[][]{{3, 7}}, new float[][]{{0.6f, 0.4f}}, 399);
            NativeExpertStreamStore.Stats st2 = store2.getStats();
            assertEquals(2L, st2.getTier0Hits(), "Seeded experts {3, 7} should hit Tier-0 on first call: " + st2);
            assertEquals(0L, st2.getTier2SsdMisses(), "Seeded experts should cause zero demand SSD misses: " + st2);
        }
    }

    @Test
    @DisplayName("Opt-in bounded CAR substitutes near-tie resident experts on decode only and stays 100% exact on prefill")
    void testBoundedCarDecodeOnlyAndExactPrefill(@TempDir Path tempDir) throws Exception {
        float[] upData = deterministicFloats(71, NUM_EXPERTS * 2 * H_EXP * D_IN);
        float[] downData = deterministicFloats(72, NUM_EXPERTS * D_IN * H_EXP);
        Path upFile = tempDir.resolve("up.bin");
        Path downFile = tempDir.resolve("down.bin");
        Files.write(upFile, floatArrayToLittleEndianBytes(upData));
        Files.write(downFile, floatArrayToLittleEndianBytes(downData));

        long upPiece = (long) (2 * H_EXP) * D_IN * 4L;
        long downPiece = (long) D_IN * H_EXP * 4L;
        long expertTotal = upPiece + downPiece;

        NativeExpertStreamStore.Config cfg = NativeExpertStreamStore.Config.builder()
                .tierMode(NativeExpertStreamStore.TierMode.AUTO)
                .deviceCacheBytes(expertTotal * 2L)
                .hostCacheBytes(expertTotal * 4L)
                .carEnabled(true)
                .carTau0(0.08f)
                .carTau(0.42f)
                .carMaxTokens(4)
                .build();

        try (NativeExpertStreamStore store = NativeExpertStreamStore.create(cfg);
             INDArray wUp = Nd4j.createFromArray(upData).reshape(NUM_EXPERTS, 2 * H_EXP, D_IN);
             INDArray wDown = Nd4j.createFromArray(downData).reshape(NUM_EXPERTS, D_IN, H_EXP)) {

            registerFusedLayer(store, upFile, downFile, upPiece, downPiece);
            store.finalizeLayout();

            // Warm Tier-0 with experts {0, 1}
            verifyStepParity(store, null, wUp, wDown, true,
                    new int[][]{{0, 1}}, new float[][]{{0.6f, 0.4f}}, 401);

            // Decode (1 token <= carMaxTokens=4): router picks miss {2, 3} with near-tie probs to resident {0, 1}
            float[] probs = new float[NUM_EXPERTS];
            probs[2] = 0.51f; // rank 0 miss
            probs[0] = 0.49f; // resident within 3.9% < tau0=0.08 -> substitute!
            probs[3] = 0.30f; // rank 1 miss
            probs[1] = 0.24f; // resident within 20% < tau=0.42 -> substitute!
            long missesBefore = store.getStats().getTier2SsdMisses();

            try (INDArray x = Nd4j.createFromArray(deterministicFloats(402, D_IN)).reshape(1, 1, D_IN);
                 INDArray topkIdx = Nd4j.createFromArray(new long[]{2, 3}).reshape(1, 1, TOP_K);
                 INDArray topkWgt = Nd4j.createFromArray(new float[]{0.51f, 0.30f}).reshape(1, 1, TOP_K);
                 INDArray probsArr = Nd4j.createFromArray(probs).reshape(1, 1, NUM_EXPERTS)) {

                INDArray out = Nd4j.exec(new MoeStreamFfn(x, topkIdx, topkWgt, probsArr,
                        store.getStoreId(), 0, MoeStreamFfn.ACT_SWIGLU, 0.0f, false, true))[0];
                out.close();
            }
            NativeExpertStreamStore.Stats afterDecode = store.getStats();
            assertEquals(2L, afterDecode.getCarSubstitutions(), "Expected 2 CAR substitutions on near-tie decode");
            assertEquals(missesBefore, afterDecode.getTier2SsdMisses(), "CAR should avoid SSD misses on near-tie decode");

            // Prefill (8 tokens > carMaxTokens=4): CAR MUST NOT fire; output must match exact MoeIndexedFfn!
            long carSubsBeforePrefill = afterDecode.getCarSubstitutions();
            int prefillToks = 8;
            float[] prefillProbs = new float[prefillToks * NUM_EXPERTS];
            int[][] prefillIdx = new int[prefillToks][TOP_K];
            float[][] prefillWgt = new float[prefillToks][TOP_K];
            for (int t = 0; t < prefillToks; t++) {
                System.arraycopy(probs, 0, prefillProbs, t * NUM_EXPERTS, NUM_EXPERTS);
                prefillIdx[t][0] = 2;
                prefillIdx[t][1] = 3;
                prefillWgt[t][0] = 0.51f;
                prefillWgt[t][1] = 0.30f;
            }
            try (INDArray x = Nd4j.createFromArray(deterministicFloats(403, prefillToks * D_IN)).reshape(1, prefillToks, D_IN);
                 INDArray topkIdx = Nd4j.createFromArray(prefillIdx).castTo(DataType.INT64).reshape(1, prefillToks, TOP_K);
                 INDArray topkWgt = Nd4j.createFromArray(prefillWgt).reshape(1, prefillToks, TOP_K);
                 INDArray probsArr = Nd4j.createFromArray(prefillProbs).reshape(1, prefillToks, NUM_EXPERTS)) {

                INDArray refOut = Nd4j.exec(MoeIndexedFfn.ggmlPacked(x, wUp, wDown, topkIdx, topkWgt,
                        MoeIndexedFfn.ACT_SWIGLU, 0.0f, false, -1, -1))[0];
                INDArray streamOut = Nd4j.exec(new MoeStreamFfn(x, topkIdx, topkWgt, probsArr,
                        store.getStoreId(), 0, MoeStreamFfn.ACT_SWIGLU, 0.0f, false, true))[0];
                try {
                    double maxDiff = Transforms.abs(refOut.sub(streamOut)).maxNumber().doubleValue();
                    assertTrue(maxDiff < TOL, "Prefill must remain 100% exact when numTokens > carMaxTokens: maxDiff=" + maxDiff);
                } finally {
                    refOut.close();
                    streamOut.close();
                }
            }
            assertEquals(carSubsBeforePrefill, store.getStats().getCarSubstitutions(),
                    "CAR must not trigger on prefill batches exceeding carMaxTokens");
        }
    }

    @Test
    @DisplayName("RoutedMoeFfn graph with NativeExpertStreamStore matches resident graph + GenerationRuntimeBudget wide prefill")
    void testEndToEndSameDiffRoutedMoeFfnAndWidePrefillBudget(@TempDir Path tempDir) throws Exception {
        float[] routerData = deterministicFloats(81, NUM_EXPERTS * D_IN);
        float[] upData = deterministicFloats(82, NUM_EXPERTS * 2 * H_EXP * D_IN);
        float[] downData = deterministicFloats(83, NUM_EXPERTS * D_IN * H_EXP);
        Path upFile = tempDir.resolve("up.bin");
        Path downFile = tempDir.resolve("down.bin");
        Files.write(upFile, floatArrayToLittleEndianBytes(upData));
        Files.write(downFile, floatArrayToLittleEndianBytes(downData));

        long upPiece = (long) (2 * H_EXP) * D_IN * 4L;
        long downPiece = (long) D_IN * H_EXP * 4L;
        long expertTotal = upPiece + downPiece;

        ArchitectureConfig archCfg = ArchitectureConfig.builder()
                .hiddenSize(D_IN)
                .intermediateSize(H_EXP)
                .numExperts(NUM_EXPERTS)
                .numExpertsPerToken(TOP_K)
                .expertGatingFunc(ArchitectureConfig.EXPERT_GATING_SOFTMAX)
                .expertWeightsNorm(true)
                .build();

        NativeExpertStreamStore.Config storeCfg = NativeExpertStreamStore.Config.builder()
                .tierMode(NativeExpertStreamStore.TierMode.AUTO)
                .deviceCacheBytes(expertTotal * 4L)
                .hostCacheBytes(expertTotal * 8L)
                .build();

        try (NativeExpertStreamStore store = NativeExpertStreamStore.create(storeCfg);
             INDArray routerW = Nd4j.createFromArray(routerData).reshape(NUM_EXPERTS, D_IN);
             INDArray wUp = Nd4j.createFromArray(upData).reshape(NUM_EXPERTS, 2 * H_EXP, D_IN);
             INDArray wDown = Nd4j.createFromArray(downData).reshape(NUM_EXPERTS, D_IN, H_EXP);
             INDArray input = Nd4j.createFromArray(deterministicFloats(84, 6 * D_IN)).reshape(1, 6, D_IN)) {

            registerFusedLayer(store, upFile, downFile, upPiece, downPiece);
            store.finalizeLayout();

            // Resident reference graph
            Map<String, INDArray> resWeights = new HashMap<>();
            resWeights.put("blk.0.ffn_gate_inp.weight", routerW.dup());
            resWeights.put("blk.0.ffn_gate_up_exps.weight", wUp.dup());
            resWeights.put("blk.0.ffn_down_exps.weight", wDown.dup());

            // SSD-offloaded graph (NO expert weight tensors in SameDiff!)
            Map<String, INDArray> ssdWeights = new HashMap<>();
            ssdWeights.put("blk.0.ffn_gate_inp.weight", routerW.dup());
            ssdWeights.put(RoutedMoeFfn.EXPERT_STREAM_STORE_ID_KEY, Nd4j.scalar(store.getStoreId()));

            try (SameDiff resSd = SameDiff.create();
                 SameDiff ssdSd = SameDiff.create()) {
                SDVariable resIn = resSd.placeHolder("x", DataType.FLOAT, -1, -1, D_IN);
                SDVariable resOutVar = RoutedMoeFfn.build(resSd, resIn, 0, archCfg, resWeights, DataType.FLOAT);

                SDVariable ssdIn = ssdSd.placeHolder("x", DataType.FLOAT, -1, -1, D_IN);
                SDVariable ssdOutVar = RoutedMoeFfn.build(ssdSd, ssdIn, 0, archCfg, ssdWeights, DataType.FLOAT);

                // Verify SSD graph contains MoeStreamFfn and ZERO resident expert weight variables
                assertFalse(ssdSd.hasVariable("model.layers.0.mlp.gate_up_exps.weight"));
                assertFalse(ssdSd.hasVariable("model.layers.0.mlp.down_exps.weight"));

                INDArray resOut = resSd.output(Collections.singletonMap("x", input), resOutVar.name()).get(resOutVar.name());
                INDArray ssdOut = ssdSd.output(Collections.singletonMap("x", input), ssdOutVar.name()).get(ssdOutVar.name());
                try {
                    double maxDiff = Transforms.abs(resOut.sub(ssdOut)).maxNumber().doubleValue();
                    assertTrue(maxDiff < TOL, "End-to-end RoutedMoeFfn SSD graph mismatch: maxDiff=" + maxDiff);
                } finally {
                    resOut.close();
                    ssdOut.close();
                }
            }
        }

        // Verify GenerationRuntimeBudget unlocks wide prefill (4096..8192) when SSD expert offload is active
        GenerationPipeline.ModelMetadata meta = GenerationPipeline.ModelMetadata.of(
                        1, 2, 0, Boolean.TRUE, "{{prompt}}",
                        Collections.singleton(2), Collections.singleton(1))
                .withGeometry(131072, 32, 32, 4096, 8, 128, 80L << 30, 2);
        GenerationRuntimeBudget.RuntimeEnvelope standardEnv = GenerationRuntimeBudget.plan(
                meta, KvCacheStrategy.STATIC, 0, 0,
                32L << 30, false, 0, 0, 0, true, false, 8192);
        GenerationRuntimeBudget.RuntimeEnvelope wideEnv = GenerationRuntimeBudget.plan(
                meta, KvCacheStrategy.STATIC, 0, 0,
                32L << 30, false, 0, 0, 0, true, true, 8192);

        assertTrue(standardEnv.getPrefillChunkSize() <= 2048,
                "Standard budget should cap auto chunk <= 2048, got " + standardEnv.getPrefillChunkSize());
        assertTrue(wideEnv.getPrefillChunkSize() >= 4096,
                "SSD offload wide-prefill budget should unlock chunk >= 4096 when memory allows, got " + wideEnv.getPrefillChunkSize());
    }

    @Test
    @DisplayName("GGMLToSameDiffConverter lazily offloads 3D MoE tensors directly from GGUF file without loading them into RAM")
    void testGgufConverterLazySsdExpertOffloadEndToEnd(@TempDir Path tempDir) throws Exception {
        float[] routerData = deterministicFloats(91, NUM_EXPERTS * D_IN);
        float[] upData = deterministicFloats(92, NUM_EXPERTS * 2 * H_EXP * D_IN);
        float[] downData = deterministicFloats(93, NUM_EXPERTS * D_IN * H_EXP);

        Path ggufPath = tempDir.resolve("mini_moe.gguf");
        try (GGUFWriter writer = new GGUFWriter(ggufPath.toFile(), 3)) {
            writer.addMetadata("general.architecture", "deepseek2");
            writer.addMetadataInt("deepseek2.expert_count", NUM_EXPERTS);
            writer.addMetadataInt("deepseek2.expert_used_count", TOP_K);
            // GGUF shapes are column-major (innermost dim first): [K, N, E] -> ND4J [E, N, K]
            writer.registerTensor("blk.0.ffn_gate_inp.weight", new long[]{D_IN, NUM_EXPERTS}, GGMLDataType.GGML_TYPE_F32);
            writer.registerTensor("blk.0.ffn_gate_up_exps.weight", new long[]{D_IN, 2L * H_EXP, NUM_EXPERTS}, GGMLDataType.GGML_TYPE_F32);
            writer.registerTensor("blk.0.ffn_down_exps.weight", new long[]{H_EXP, D_IN, NUM_EXPERTS}, GGMLDataType.GGML_TYPE_F32);
            writer.writeHeader();
            writer.writeTensorData("blk.0.ffn_gate_inp.weight", floatArrayToLittleEndianBytes(routerData));
            writer.writeTensorData("blk.0.ffn_gate_up_exps.weight", floatArrayToLittleEndianBytes(upData));
            writer.writeTensorData("blk.0.ffn_down_exps.weight", floatArrayToLittleEndianBytes(downData));
            writer.finalizeFile();
        }

        long upPiece = (long) (2 * H_EXP) * D_IN * 4L;
        long downPiece = (long) D_IN * H_EXP * 4L;
        long expertTotal = upPiece + downPiece;

        NativeExpertStreamStore.Config offloadCfg = NativeExpertStreamStore.Config.builder()
                .tierMode(NativeExpertStreamStore.TierMode.AUTO)
                .deviceCacheBytes(expertTotal * 3L)
                .hostCacheBytes(expertTotal * 6L)
                .useIoUring(true)
                .useODirect(true)
                .build();

        ConversionOptions opts = ConversionOptions.builder()
                .quantizationMode(ConversionOptions.QuantizationMode.DEQUANTIZE_TO_FLOAT32)
                .targetDataType(DataType.FLOAT)
                .ssdExpertOffloadConfig(offloadCfg)
                .build();

        GGMLToSameDiffConverter converter = new GGMLToSameDiffConverter(opts);
        ModelSizeInfo sizeInfo = converter.estimateModelSize(ggufPath.toFile());
        long fullColdBytes = expertTotal * NUM_EXPERTS;
        assertTrue(sizeInfo.getTotalBytes() < fullColdBytes,
                "estimateModelSize should price bounded cache instead of full cold experts: "
                        + sizeInfo.getTotalBytes() + " vs cold=" + fullColdBytes);

        Map<String, INDArray> loadedWeights;
        try (GGUFReader reader = new GGUFReader(ggufPath.toFile())) {
            loadedWeights = converter.loadWeightsFromGGUF(reader, reader.getTensorInfos(), null);
        }

        // Verify routed 3D expert tensors were NOT materialized into the weights map!
        assertTrue(loadedWeights.containsKey("blk.0.ffn_gate_inp.weight"));
        assertFalse(loadedWeights.containsKey("blk.0.ffn_gate_up_exps.weight"),
                "Offloaded gate_up experts must NOT be eagerly loaded into RAM/VRAM");
        assertFalse(loadedWeights.containsKey("blk.0.ffn_down_exps.weight"),
                "Offloaded down experts must NOT be eagerly loaded into RAM/VRAM");
        assertTrue(loadedWeights.containsKey(RoutedMoeFfn.EXPERT_STREAM_STORE_ID_KEY));
        assertNotNull(converter.getLastExpertStreamStore());

        ArchitectureConfig archCfg = ArchitectureConfig.builder()
                .hiddenSize(D_IN)
                .intermediateSize(H_EXP)
                .numExperts(NUM_EXPERTS)
                .numExpertsPerToken(TOP_K)
                .expertGatingFunc(ArchitectureConfig.EXPERT_GATING_SOFTMAX)
                .expertWeightsNorm(true)
                .build();

        try (NativeExpertStreamStore store = converter.getLastExpertStreamStore();
             INDArray routerW = Nd4j.createFromArray(routerData).reshape(NUM_EXPERTS, D_IN);
             INDArray wUp = Nd4j.createFromArray(upData).reshape(NUM_EXPERTS, 2 * H_EXP, D_IN);
             INDArray wDown = Nd4j.createFromArray(downData).reshape(NUM_EXPERTS, D_IN, H_EXP);
             INDArray input = Nd4j.createFromArray(deterministicFloats(94, 5 * D_IN)).reshape(1, 5, D_IN)) {

            Map<String, INDArray> refWeights = new HashMap<>();
            refWeights.put("blk.0.ffn_gate_inp.weight", routerW.dup());
            refWeights.put("blk.0.ffn_gate_up_exps.weight", wUp.dup());
            refWeights.put("blk.0.ffn_down_exps.weight", wDown.dup());

            try (SameDiff refSd = SameDiff.create();
                 SameDiff ssdSd = SameDiff.create()) {
                SDVariable refIn = refSd.placeHolder("x", DataType.FLOAT, -1, -1, D_IN);
                SDVariable refOutVar = RoutedMoeFfn.build(refSd, refIn, 0, archCfg, refWeights, DataType.FLOAT);

                SDVariable ssdIn = ssdSd.placeHolder("x", DataType.FLOAT, -1, -1, D_IN);
                SDVariable ssdOutVar = RoutedMoeFfn.build(ssdSd, ssdIn, 0, archCfg, loadedWeights, DataType.FLOAT);

                INDArray refOut = refSd.output(Collections.singletonMap("x", input), refOutVar.name()).get(refOutVar.name());
                INDArray ssdOut = ssdSd.output(Collections.singletonMap("x", input), ssdOutVar.name()).get(ssdOutVar.name());
                try {
                    double maxDiff = Transforms.abs(refOut.sub(ssdOut)).maxNumber().doubleValue();
                    assertTrue(maxDiff < TOL, "GGUF lazy SSD offload mismatch: maxDiff=" + maxDiff);
                } finally {
                    refOut.close();
                    ssdOut.close();
                }
            }
        } finally {
            for (INDArray arr : loadedWeights.values()) {
                if (arr != null && !arr.wasClosed()) arr.close();
            }
        }
    }

    @Test
    @DisplayName("Multi-shard split GGUF (-00001-of-00002) lazy SSD offload & auto-offload property parity")
    void testSplitMultiShardGgufAutoSsdOffload(@TempDir Path tempDir) throws Exception {
        float[] routerData = deterministicFloats(191, NUM_EXPERTS * D_IN);
        float[] upData = deterministicFloats(192, NUM_EXPERTS * 2 * H_EXP * D_IN);
        float[] downData = deterministicFloats(193, NUM_EXPERTS * D_IN * H_EXP);

        Path shard1 = tempDir.resolve("moe-Q4-00001-of-00002.gguf");
        Path shard2 = tempDir.resolve("moe-Q4-00002-of-00002.gguf");

        try (GGUFWriter w1 = new GGUFWriter(shard1.toFile(), 3)) {
            w1.addMetadata("general.architecture", "qwen3moe");
            w1.addMetadataInt("split.no", 0);
            w1.addMetadataInt("split.count", 2);
            w1.addMetadataInt("qwen3moe.expert_count", NUM_EXPERTS);
            w1.addMetadataInt("qwen3moe.expert_used_count", TOP_K);
            w1.registerTensor("blk.0.ffn_gate_inp.weight", new long[]{D_IN, NUM_EXPERTS}, GGMLDataType.GGML_TYPE_F32);
            w1.registerTensor("blk.0.ffn_gate_up_exps.weight", new long[]{D_IN, 2L * H_EXP, NUM_EXPERTS}, GGMLDataType.GGML_TYPE_F32);
            w1.writeHeader();
            w1.writeTensorData("blk.0.ffn_gate_inp.weight", floatArrayToLittleEndianBytes(routerData));
            w1.writeTensorData("blk.0.ffn_gate_up_exps.weight", floatArrayToLittleEndianBytes(upData));
            w1.finalizeFile();
        }
        try (GGUFWriter w2 = new GGUFWriter(shard2.toFile(), 3)) {
            w2.addMetadataInt("split.no", 1);
            w2.addMetadataInt("split.count", 2);
            w2.registerTensor("blk.0.ffn_down_exps.weight", new long[]{H_EXP, D_IN, NUM_EXPERTS}, GGMLDataType.GGML_TYPE_F32);
            w2.writeHeader();
            w2.writeTensorData("blk.0.ffn_down_exps.weight", floatArrayToLittleEndianBytes(downData));
            w2.finalizeFile();
        }

        long expertTotal = ((long) (2 * H_EXP) * D_IN + (long) D_IN * H_EXP) * 4L;
        String prevMode = System.getProperty("nd4j.ggml.ssdExpertOffload");
        String prevCache = System.getProperty("nd4j.ggml.ssdExpertCacheBytes");
        System.setProperty("nd4j.ggml.ssdExpertOffload", "true");
        System.setProperty("nd4j.ggml.ssdExpertCacheBytes", String.valueOf(expertTotal * 4L));
        Map<String, INDArray> loadedWeights = Collections.emptyMap();
        GGMLToSameDiffConverter converter = new GGMLToSameDiffConverter(ConversionOptions.forInference());
        try {
            // Confirm auto-offload activates on estimateModelSize & spans both split shards
            ModelSizeInfo est = converter.estimateModelSize(shard1.toFile());
            long fullColdBytes = expertTotal * NUM_EXPERTS;
            assertTrue(est.getTotalBytes() < fullColdBytes,
                    "Expected auto-offload estimateModelSize < full cold experts: "
                            + est.getTotalBytes() + " vs cold=" + fullColdBytes);

            try (GGUFReader reader = new GGUFReader(shard1.toFile())) {
                loadedWeights = converter.loadWeightsFromGGUF(reader, reader.getTensorInfos(), null);
            }
            assertFalse(loadedWeights.containsKey("blk.0.ffn_gate_up_exps.weight"));
            assertFalse(loadedWeights.containsKey("blk.0.ffn_down_exps.weight"));
            assertTrue(loadedWeights.containsKey(RoutedMoeFfn.EXPERT_STREAM_STORE_ID_KEY));
            assertNotNull(converter.getLastExpertStreamStore());

            ArchitectureConfig archCfg = ArchitectureConfig.builder()
                    .hiddenSize(D_IN)
                    .numExperts(NUM_EXPERTS)
                    .numExpertsPerToken(TOP_K)
                    .expertGatingFunc(ArchitectureConfig.EXPERT_GATING_SOFTMAX)
                    .expertWeightsNorm(true)
                    .build();

            try (NativeExpertStreamStore store = converter.getLastExpertStreamStore();
                 INDArray routerW = Nd4j.createFromArray(routerData).reshape(NUM_EXPERTS, D_IN);
                 INDArray wUp = Nd4j.createFromArray(upData).reshape(NUM_EXPERTS, 2 * H_EXP, D_IN);
                 INDArray wDown = Nd4j.createFromArray(downData).reshape(NUM_EXPERTS, D_IN, H_EXP);
                 INDArray input = Nd4j.createFromArray(deterministicFloats(194, 4 * D_IN)).reshape(1, 4, D_IN)) {

                Map<String, INDArray> refWeights = new HashMap<>();
                refWeights.put("blk.0.ffn_gate_inp.weight", routerW.dup());
                refWeights.put("blk.0.ffn_gate_up_exps.weight", wUp.dup());
                refWeights.put("blk.0.ffn_down_exps.weight", wDown.dup());

                try (SameDiff refSd = SameDiff.create();
                     SameDiff ssdSd = SameDiff.create()) {
                    SDVariable refIn = refSd.placeHolder("x", DataType.FLOAT, -1, -1, D_IN);
                    SDVariable refOutVar = RoutedMoeFfn.build(refSd, refIn, 0, archCfg, refWeights, DataType.FLOAT);

                    SDVariable ssdIn = ssdSd.placeHolder("x", DataType.FLOAT, -1, -1, D_IN);
                    SDVariable ssdOutVar = RoutedMoeFfn.build(ssdSd, ssdIn, 0, archCfg, loadedWeights, DataType.FLOAT);

                    INDArray refOut = refSd.output(Collections.singletonMap("x", input), refOutVar.name()).get(refOutVar.name());
                    INDArray ssdOut = ssdSd.output(Collections.singletonMap("x", input), ssdOutVar.name()).get(ssdOutVar.name());
                    try {
                        double maxDiff = Transforms.abs(refOut.sub(ssdOut)).maxNumber().doubleValue();
                        assertTrue(maxDiff < TOL, "Split GGUF auto-SSD offload mismatch: maxDiff=" + maxDiff);
                    } finally {
                        refOut.close();
                        ssdOut.close();
                    }
                }
            }
        } finally {
            if (prevMode == null) System.clearProperty("nd4j.ggml.ssdExpertOffload");
            else System.setProperty("nd4j.ggml.ssdExpertOffload", prevMode);
            if (prevCache == null) System.clearProperty("nd4j.ggml.ssdExpertCacheBytes");
            else System.setProperty("nd4j.ggml.ssdExpertCacheBytes", prevCache);
            for (INDArray arr : loadedWeights.values()) {
                if (arr != null && !arr.wasClosed()) arr.close();
            }
        }
    }

    @Test
    @DisplayName("DSP auto-compile and CUDA graph replay keep moe_stream_ffn as live-host gap with exact parity")
    void testDspAutoCompileAndReplayWithMoeStreamFfn(@TempDir Path tempDir) throws Exception {
        float[] routerData = deterministicFloats(211, NUM_EXPERTS * D_IN);
        float[] upData = deterministicFloats(212, NUM_EXPERTS * 2 * H_EXP * D_IN);
        float[] downData = deterministicFloats(213, NUM_EXPERTS * D_IN * H_EXP);
        float[] preScaleData = deterministicFloats(214, D_IN);
        float[] postBiasData = deterministicFloats(215, D_IN);

        Path upFile = tempDir.resolve("dsp-up.bin");
        Path downFile = tempDir.resolve("dsp-down.bin");
        Files.write(upFile, floatArrayToLittleEndianBytes(upData));
        Files.write(downFile, floatArrayToLittleEndianBytes(downData));

        long upPiece = (long) (2 * H_EXP) * D_IN * 4L;
        long downPiece = (long) D_IN * H_EXP * 4L;
        long expertTotal = upPiece + downPiece;

        NativeExpertStreamStore.Config cfg = NativeExpertStreamStore.Config.builder()
                .tierMode(NativeExpertStreamStore.TierMode.AUTO)
                .deviceCacheBytes(expertTotal * 4L)
                .hostCacheBytes(expertTotal * 8L)
                .useIoUring(true)
                .useODirect(true)
                .build();

        ArchitectureConfig archCfg = ArchitectureConfig.builder()
                .hiddenSize(D_IN)
                .intermediateSize(H_EXP)
                .numExperts(NUM_EXPERTS)
                .numExpertsPerToken(TOP_K)
                .expertGatingFunc(ArchitectureConfig.EXPERT_GATING_SOFTMAX)
                .expertWeightsNorm(true)
                .build();

        try (NativeExpertStreamStore store = NativeExpertStreamStore.create(cfg);
             INDArray routerW = Nd4j.createFromArray(routerData).reshape(NUM_EXPERTS, D_IN);
             INDArray wUp = Nd4j.createFromArray(upData).reshape(NUM_EXPERTS, 2 * H_EXP, D_IN);
             INDArray wDown = Nd4j.createFromArray(downData).reshape(NUM_EXPERTS, D_IN, H_EXP);
             INDArray preScale = Nd4j.createFromArray(preScaleData).reshape(1, 1, D_IN);
             INDArray postBias = Nd4j.createFromArray(postBiasData).reshape(1, 1, D_IN)) {
            registerFusedLayer(store, upFile, downFile, upPiece, downPiece);

            Map<String, INDArray> refWeights = new HashMap<>();
            refWeights.put("blk.0.ffn_gate_inp.weight", routerW.dup());
            refWeights.put("blk.0.ffn_gate_up_exps.weight", wUp.dup());
            refWeights.put("blk.0.ffn_down_exps.weight", wDown.dup());

            Map<String, INDArray> ssdWeights = new HashMap<>();
            ssdWeights.put("blk.0.ffn_gate_inp.weight", routerW.dup());
            ssdWeights.put(RoutedMoeFfn.EXPERT_STREAM_STORE_ID_KEY, Nd4j.scalar(store.getStoreId()));

            try (SameDiff refSd = SameDiff.create();
                 SameDiff ssdSd = SameDiff.create()) {
                // Keep DSP enabled in default AUTO mode so surrounding ops enter shape-freeze
                // and CUDA graph capture/replay while moe_stream_ffn stays a live-host gap.
                ssdSd.setDspAutoCompileEnabled(true);

                SDVariable refX = refSd.placeHolder("x", DataType.FLOAT, -1, -1, D_IN);
                SDVariable refPre = refX.mul(refSd.constant("pre_scale", preScale.dup()));
                SDVariable refMoe = RoutedMoeFfn.build(refSd, refPre, 0, archCfg, refWeights, DataType.FLOAT);
                SDVariable refOutVar = refX.add(refMoe).add(refSd.constant("post_bias", postBias.dup()));

                SDVariable ssdX = ssdSd.placeHolder("x", DataType.FLOAT, -1, -1, D_IN);
                SDVariable ssdPre = ssdX.mul(ssdSd.constant("pre_scale", preScale.dup()));
                SDVariable ssdMoe = RoutedMoeFfn.build(ssdSd, ssdPre, 0, archCfg, ssdWeights, DataType.FLOAT);
                SDVariable ssdOutVar = ssdX.add(ssdMoe).add(ssdSd.constant("post_bias", postBias.dup()));

                for (int step = 0; step < 10; step++) {
                    try (INDArray input = Nd4j.createFromArray(deterministicFloats(300 + step * 17, D_IN))
                            .reshape(1, 1, D_IN)) {
                        INDArray refOut = refSd.output(Collections.singletonMap("x", input), refOutVar.name())
                                .get(refOutVar.name());
                        INDArray ssdOut = ssdSd.output(Collections.singletonMap("x", input), ssdOutVar.name())
                                .get(ssdOutVar.name());
                        try {
                            double maxDiff = Transforms.abs(refOut.sub(ssdOut)).maxNumber().doubleValue();
                            assertTrue(maxDiff < TOL,
                                    "DSP replay mismatch with moe_stream_ffn at step " + step + ": maxDiff=" + maxDiff);
                        } finally {
                            refOut.close();
                            ssdOut.close();
                        }
                    }
                }

                DynamicShapePlanExecutor executor = ssdSd.getOrCreateSession().getDynamicShapePlanExecutor();
                assertNotNull(executor, "Expected DSP executor to be initialized");
                assertNotNull(executor.getCurrentPlan(), "Expected DSP plan to compile for moe_stream_ffn graph");
            }
        }
    }

    @Test
    @DisplayName("Quantized blk.N.nextn.embed_tokens.weight stays 2D dense embedding under RUNTIME_QUANTIZED_INT4")
    void testNextnEmbedTokensDequantizedUnderRuntimeQuantizedInt4(@TempDir Path tempDir) throws Exception {
        final int vocab = 16;
        final int hidden = 64; // multiple of Q4_0 block size 32
        float[] embData = deterministicFloats(401, vocab * hidden);
        float[] projData = deterministicFloats(402, hidden * hidden);
        Q4_0Quantizer quantizer = new Q4_0Quantizer();
        byte[] embQ4 = quantizer.quantize(embData);
        byte[] projQ4 = quantizer.quantize(projData);

        Path ggufPath = tempDir.resolve("glm45-nextn-embed-q4.gguf");
        try (GGUFWriter writer = new GGUFWriter(ggufPath.toFile(), 3)) {
            writer.addMetadata("general.architecture", "glm4moe");
            writer.registerTensor("token_embd.weight", new long[]{hidden, vocab}, GGMLDataType.GGML_TYPE_Q4_0);
            writer.registerTensor("output.weight", new long[]{hidden, vocab}, GGMLDataType.GGML_TYPE_Q4_0);
            writer.registerTensor("blk.92.nextn.embed_tokens.weight", new long[]{hidden, vocab}, GGMLDataType.GGML_TYPE_Q4_0);
            writer.registerTensor("blk.92.nextn.eh_proj.weight", new long[]{hidden, hidden}, GGMLDataType.GGML_TYPE_Q4_0);
            writer.writeHeader();
            writer.writeTensorData("token_embd.weight", embQ4);
            writer.writeTensorData("output.weight", embQ4);
            writer.writeTensorData("blk.92.nextn.embed_tokens.weight", embQ4);
            writer.writeTensorData("blk.92.nextn.eh_proj.weight", projQ4);
            writer.finalizeFile();
        }

        ConversionOptions opts = ConversionOptions.builder()
                .forTraining(false)
                .quantizationMode(ConversionOptions.QuantizationMode.RUNTIME_QUANTIZED_INT4)
                .embeddingDataType(DataType.BFLOAT16)
                .build();
        GGMLToSameDiffConverter converter = new GGMLToSameDiffConverter(opts);
        Map<String, INDArray> loaded;
        try (GGUFReader reader = new GGUFReader(ggufPath.toFile())) {
            loaded = converter.loadWeightsFromGGUF(reader, reader.getTensorInfos(), null);
        }
        try {
            INDArray nextnEmb = loaded.get("blk.92.nextn.embed_tokens.weight");
            assertNotNull(nextnEmb, "Expected blk.92.nextn.embed_tokens.weight to be loaded");
            assertFalse(loaded.containsKey("blk.92.nextn.embed_tokens.weight.__q__"),
                    "nextn.embed_tokens.weight is gathered as an embedding table and must NOT be packed as 1D linear");
            assertArrayEquals(new long[]{vocab, hidden}, nextnEmb.shape(),
                    "nextn.embed_tokens.weight must stay 2D [vocab, hidden]");
            assertEquals(DataType.BFLOAT16, nextnEmb.dataType(),
                    "nextn.embed_tokens.weight should honor compact embeddingDataType");
            assertTrue(loaded.containsKey("blk.92.nextn.eh_proj.weight.__q__"),
                    "Linear projection blk.92.nextn.eh_proj.weight should still remain packed for ggml_qmatmul");
            assertTrue(loaded.containsKey("output.weight.__q__"),
                    "output.weight should still remain packed for ggml_qmatmul");
        } finally {
            for (INDArray arr : loaded.values()) {
                if (arr != null && !arr.wasClosed()) arr.close();
            }
        }
    }

    @Test
    @DisplayName("setActiveTokenLimit skips trailing padded prefill rows with exact parity and zero pad SSD misses")
    void testActiveTokenLimitSkipsPaddedTokensWithExactParity(@TempDir Path tempDir) throws Exception {
        float[] upData = deterministicFloats(501, NUM_EXPERTS * 2 * H_EXP * D_IN);
        float[] downData = deterministicFloats(502, NUM_EXPERTS * D_IN * H_EXP);
        Path upFile = tempDir.resolve("pad_up.bin");
        Path downFile = tempDir.resolve("pad_down.bin");
        writeShardWithPadding(upFile, 0, floatArrayToLittleEndianBytes(upData));
        writeShardWithPadding(downFile, 0, floatArrayToLittleEndianBytes(downData));

        long upPiece = (long) (2 * H_EXP) * D_IN * 4L;
        long downPiece = (long) D_IN * H_EXP * 4L;
        long expertTotal = upPiece + downPiece;

        NativeExpertStreamStore.Config cfg = NativeExpertStreamStore.Config.builder()
                .tierMode(NativeExpertStreamStore.TierMode.AUTO)
                .deviceCacheBytes(expertTotal * 4L)
                .hostCacheBytes(0L)
                .useIoUring(true)
                .useODirect(false)
                .build();

        final int paddedSeqLen = 16;
        final int activeSeqLen = 3;
        int[][] idxArr = new int[paddedSeqLen][TOP_K];
        float[][] wgtArr = new float[paddedSeqLen][TOP_K];
        for (int t = 0; t < paddedSeqLen; t++) {
            if (t < activeSeqLen) {
                idxArr[t][0] = 0;
                idxArr[t][1] = 1;
            } else {
                // Pad rows route exclusively to cold experts {2..7}
                idxArr[t][0] = 2 + ((t * 2) % 6);
                idxArr[t][1] = 2 + ((t * 2 + 1) % 6);
            }
            wgtArr[t][0] = 0.6f;
            wgtArr[t][1] = 0.4f;
        }

        try (NativeExpertStreamStore store = NativeExpertStreamStore.create(cfg);
             INDArray wUp = Nd4j.createFromArray(upData).reshape(NUM_EXPERTS, 2 * H_EXP, D_IN);
             INDArray wDown = Nd4j.createFromArray(downData).reshape(NUM_EXPERTS, D_IN, H_EXP);
             INDArray x = Nd4j.createFromArray(deterministicFloats(503, paddedSeqLen * D_IN)).reshape(1, paddedSeqLen, D_IN);
             INDArray topkIdx = Nd4j.createFromArray(idxArr).castTo(DataType.INT64).reshape(1, paddedSeqLen, TOP_K);
             INDArray topkWgt = Nd4j.createFromArray(wgtArr).reshape(1, paddedSeqLen, TOP_K)) {

            registerFusedLayer(store, upFile, downFile, upPiece, downPiece);
            store.finalizeLayout();

            store.setActiveTokenLimit(activeSeqLen);
            INDArray streamOut;
            try {
                streamOut = Nd4j.exec(new MoeStreamFfn(x, topkIdx, topkWgt,
                        store.getStoreId(), 0, MoeStreamFfn.ACT_SWIGLU, 0.0f, false, false))[0];
            } finally {
                store.setActiveTokenLimit(-1);
            }

            INDArray refOut = Nd4j.exec(MoeIndexedFfn.ggmlPacked(x, wUp, wDown, topkIdx, topkWgt,
                    MoeIndexedFfn.ACT_SWIGLU, 0.0f, false, -1, -1))[0];
            try {
                INDArray activeStream = streamOut.get(NDArrayIndex.all(), NDArrayIndex.interval(0, activeSeqLen), NDArrayIndex.all());
                INDArray activeRef = refOut.get(NDArrayIndex.all(), NDArrayIndex.interval(0, activeSeqLen), NDArrayIndex.all());
                double activeDiff = Transforms.abs(activeRef.sub(activeStream)).maxNumber().doubleValue();
                assertTrue(activeDiff < TOL, "Active token parity mismatch under activeTokenLimit: maxDiff=" + activeDiff);

                INDArray padStream = streamOut.get(NDArrayIndex.all(), NDArrayIndex.interval(activeSeqLen, paddedSeqLen), NDArrayIndex.all());
                double padMax = Transforms.abs(padStream).maxNumber().doubleValue();
                assertEquals(0.0, padMax, 1e-6, "Padded rows >= activeTokenLimit should output zeros");

                NativeExpertStreamStore.Stats stats = store.getStats();
                assertEquals(2L, stats.getTier2SsdMisses(),
                        "Only the 2 active-row experts {0,1} should be read from SSD (pad rows must incur 0 misses): " + stats);
            } finally {
                streamOut.close();
                refOut.close();
            }
        }
    }

    @Test
    @DisplayName("Scan-resistant 4-bit heat CLOCK protects hot decode experts across wide prefill wave")
    void testScanResistantEvictionProtectsHotDecodeExpertsAcrossPrefill(@TempDir Path tempDir) throws Exception {
        float[] upData = deterministicFloats(601, NUM_EXPERTS * 2 * H_EXP * D_IN);
        float[] downData = deterministicFloats(602, NUM_EXPERTS * D_IN * H_EXP);
        Path upFile = tempDir.resolve("heat_up.bin");
        Path downFile = tempDir.resolve("heat_down.bin");
        writeShardWithPadding(upFile, 0, floatArrayToLittleEndianBytes(upData));
        writeShardWithPadding(downFile, 0, floatArrayToLittleEndianBytes(downData));

        long upPiece = (long) (2 * H_EXP) * D_IN * 4L;
        long downPiece = (long) D_IN * H_EXP * 4L;
        long expertTotal = upPiece + downPiece;

        NativeExpertStreamStore.Config cfg = NativeExpertStreamStore.Config.builder()
                .tierMode(NativeExpertStreamStore.TierMode.AUTO)
                .deviceCacheBytes(expertTotal * 4L) // 4 Tier-0 slots for 8 experts
                .hostCacheBytes(0L)
                .useIoUring(true)
                .useODirect(false)
                .build();

        try (NativeExpertStreamStore store = NativeExpertStreamStore.create(cfg);
             INDArray wUp = Nd4j.createFromArray(upData).reshape(NUM_EXPERTS, 2 * H_EXP, D_IN);
             INDArray wDown = Nd4j.createFromArray(downData).reshape(NUM_EXPERTS, D_IN, H_EXP)) {

            registerFusedLayer(store, upFile, downFile, upPiece, downPiece);
            store.finalizeLayout();

            // 1. Warm hot decode experts {0, 1} across 4 decode steps (T=1) so heat builds well above cold scans
            int[][] hotIdx = {{0, 1}};
            float[][] hotWgt = {{0.55f, 0.45f}};
            for (int step = 0; step < 4; step++) {
                verifyStepParity(store, null, wUp, wDown, true, hotIdx, hotWgt, 610 + step);
            }

            // 2. Run 4 wide-prefill passes (T=24 > carMaxTokens=16) streaming cold experts {2..7}
            //    through the remaining 2 slots (> 4-slot pool capacity total). Under 1-bit CLOCK,
            //    the 2nd pass wraps clockHand to slot 0 and evicts hot decode experts {0, 1};
            //    under scan-resistant 4-bit heat CLOCK, heat==0 scan slots are recycled instead.
            int[][] coldPairs = {{2, 3}, {4, 5}, {6, 7}, {2, 4}};
            for (int p = 0; p < coldPairs.length; p++) {
                int[][] prefillIdx = new int[24][TOP_K];
                float[][] prefillWgt = new float[24][TOP_K];
                for (int t = 0; t < 24; t++) {
                    prefillIdx[t][0] = coldPairs[p][0];
                    prefillIdx[t][1] = coldPairs[p][1];
                    prefillWgt[t][0] = 0.6f;
                    prefillWgt[t][1] = 0.4f;
                }
                verifyStepParity(store, null, wUp, wDown, true, prefillIdx, prefillWgt, 620 + p);
            }

            // 3. Hot decode experts {0, 1} must STILL be Tier-0 hits with 0 SSD misses!
            NativeExpertStreamStore.Stats before = store.getStats();
            verifyStepParity(store, null, wUp, wDown, true, hotIdx, hotWgt, 630);
            NativeExpertStreamStore.Stats after = store.getStats();
            assertEquals(before.getTier2SsdMisses(), after.getTier2SsdMisses(),
                    "Hot decode experts {0,1} should survive wide prefill without SSD re-read: before="
                            + before + " after=" + after);
            assertEquals(before.getTier0Hits() + 2L, after.getTier0Hits(),
                    "Expected 2 Tier-0 hits for hot decode experts {0,1}");
        }
    }

    @Test
    @DisplayName("Two-tensor non-gated MoE (ffn_up_exps + ffn_down_exps, ACT_CLAMPED_SQUARED_RELU) SSD offload parity")
    void testTwoTensorNonGatedClampedSqReluSsdOffloadParity(@TempDir Path tempDir) throws Exception {
        float[] upData = deterministicFloats(701, NUM_EXPERTS * H_EXP * D_IN);
        float[] downData = deterministicFloats(702, NUM_EXPERTS * D_IN * H_EXP);

        Path ggufPath = tempDir.resolve("nemochonk-2tensor-moe.gguf");
        try (GGUFWriter writer = new GGUFWriter(ggufPath.toFile(), 3)) {
            writer.addMetadata("general.architecture", "nemochonk");
            writer.addMetadataInt("nemochonk.expert_count", NUM_EXPERTS);
            writer.addMetadataInt("nemochonk.expert_used_count", TOP_K);
            writer.registerTensor("blk.0.ffn_up_exps.weight", new long[]{D_IN, H_EXP, NUM_EXPERTS}, GGMLDataType.GGML_TYPE_F32);
            writer.registerTensor("blk.0.ffn_down_exps.weight", new long[]{H_EXP, D_IN, NUM_EXPERTS}, GGMLDataType.GGML_TYPE_F32);
            writer.writeHeader();
            writer.writeTensorData("blk.0.ffn_up_exps.weight", floatArrayToLittleEndianBytes(upData));
            writer.writeTensorData("blk.0.ffn_down_exps.weight", floatArrayToLittleEndianBytes(downData));
            writer.finalizeFile();
        }

        long expertTotal = ((long) H_EXP * D_IN + (long) D_IN * H_EXP) * 4L;
        NativeExpertStreamStore.Config cfg = NativeExpertStreamStore.Config.builder()
                .tierMode(NativeExpertStreamStore.TierMode.AUTO)
                .deviceCacheBytes(expertTotal * 4L)
                .hostCacheBytes(0L)
                .useIoUring(true)
                .useODirect(false)
                .build();

        ConversionOptions opts = ConversionOptions.builder()
                .forTraining(false)
                .ssdExpertOffloadConfig(cfg)
                .build();
        GGMLToSameDiffConverter converter = new GGMLToSameDiffConverter(opts);
        Map<String, INDArray> loaded;
        try (GGUFReader reader = new GGUFReader(ggufPath.toFile())) {
            loaded = converter.loadWeightsFromGGUF(reader, reader.getTensorInfos(), null);
        }
        try {
            assertFalse(loaded.containsKey("blk.0.ffn_up_exps.weight"),
                    "2-tensor ffn_up_exps.weight should be offloaded to NativeExpertStreamStore");
            assertFalse(loaded.containsKey("blk.0.ffn_down_exps.weight"),
                    "2-tensor ffn_down_exps.weight should be offloaded to NativeExpertStreamStore");
            assertTrue(loaded.containsKey(RoutedMoeFfn.EXPERT_STREAM_STORE_ID_KEY));
            NativeExpertStreamStore store = converter.getLastExpertStreamStore();
            assertNotNull(store);
            assertTrue(store.hasLayer(0));

            try (NativeExpertStreamStore owned = store;
                 INDArray wUp = Nd4j.createFromArray(upData).reshape(NUM_EXPERTS, H_EXP, D_IN);
                 INDArray wDown = Nd4j.createFromArray(downData).reshape(NUM_EXPERTS, D_IN, H_EXP)) {

                int[][] prefillIdx = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {1, 6}, {0, 7}};
                float[][] prefillWgt = {{0.6f, 0.4f}, {0.5f, 0.5f}, {0.7f, 0.3f}, {0.55f, 0.45f}, {0.65f, 0.35f}, {0.5f, 0.5f}};
                int[][] decodeIdx = {{3, 5}};
                float[][] decodeWgt = {{0.6f, 0.4f}};
                final float clampScale = 16.0f;

                for (int mode = 0; mode < 2; mode++) {
                    int[][] idx = (mode == 0) ? prefillIdx : decodeIdx;
                    float[][] wgt = (mode == 0) ? prefillWgt : decodeWgt;
                    int nTok = idx.length;
                    try (INDArray x = Nd4j.createFromArray(deterministicFloats(710 + mode, nTok * D_IN)).reshape(1, nTok, D_IN);
                         INDArray topkIdx = Nd4j.createFromArray(idx).castTo(DataType.INT64).reshape(1, nTok, TOP_K);
                         INDArray topkWgt = Nd4j.createFromArray(wgt).reshape(1, nTok, TOP_K)) {
                        INDArray refOut = Nd4j.exec(MoeIndexedFfn.ggmlPacked(x, wUp, wDown, topkIdx, topkWgt,
                                MoeIndexedFfn.ACT_CLAMPED_SQUARED_RELU, clampScale, false, -1, -1))[0];
                        INDArray ssdOut = Nd4j.exec(new MoeStreamFfn(x, topkIdx, topkWgt,
                                owned.getStoreId(), 0, MoeStreamFfn.ACT_CLAMPED_SQUARED_RELU, clampScale, false, false))[0];
                        try {
                            double maxDiff = Transforms.abs(refOut.sub(ssdOut)).maxNumber().doubleValue();
                            assertTrue(maxDiff < TOL,
                                    "2-tensor non-gated ACT_CLAMPED_SQUARED_RELU SSD parity mismatch (mode="
                                            + mode + "): maxDiff=" + maxDiff);
                        } finally {
                            refOut.close();
                            ssdOut.close();
                        }
                    }
                }
            }
        } finally {
            for (INDArray arr : loaded.values()) {
                if (arr != null && !arr.wasClosed()) arr.close();
            }
        }
    }

    private static void registerFusedLayer(NativeExpertStreamStore store, Path upFile, Path downFile,
                                           long upPiece, long downPiece) {
        store.registerLayer(NativeExpertStreamStore.LayerSpec.builder()
                .layerIdx(0).numExperts(NUM_EXPERTS).topK(TOP_K).dIn(D_IN).hExp(H_EXP).fusedGateUp(true)
                .up(NativeExpertStreamStore.PieceSpec.builder()
                        .shardPath(upFile.toAbsolutePath().toString())
                        .baseOffsetBytes(0).expertStrideBytes(upPiece).pieceBytes(upPiece)
                        .rows(2L * H_EXP).rowBytes(D_IN * 4L).quantType(-1).dataType(DataType.FLOAT).build())
                .down(NativeExpertStreamStore.PieceSpec.builder()
                        .shardPath(downFile.toAbsolutePath().toString())
                        .baseOffsetBytes(0).expertStrideBytes(downPiece).pieceBytes(downPiece)
                        .rows(D_IN).rowBytes(H_EXP * 4L).quantType(-1).dataType(DataType.FLOAT).build())
                .build());
    }

    private static void verifyStepParity(NativeExpertStreamStore store,
                                         INDArray wGate, INDArray wUp, INDArray wDown,
                                         boolean fusedGateUp,
                                         int[][] idxArr, float[][] wgtArr, int seed) {
        int numTokens = idxArr.length;
        try (INDArray x = Nd4j.createFromArray(deterministicFloats(seed, numTokens * D_IN)).reshape(1, numTokens, D_IN);
             INDArray topkIdx = Nd4j.createFromArray(idxArr).castTo(DataType.INT64).reshape(1, numTokens, TOP_K);
             INDArray topkWgt = Nd4j.createFromArray(wgtArr).reshape(1, numTokens, TOP_K)) {

            INDArray refOut = fusedGateUp
                    ? Nd4j.exec(MoeIndexedFfn.ggmlPacked(x, wUp, wDown, topkIdx, topkWgt,
                            MoeIndexedFfn.ACT_SWIGLU, 0.0f, false, -1, -1))[0]
                    : Nd4j.exec(new MoeIndexedFfn(x, wGate, wUp, wDown, topkIdx, topkWgt,
                            false, -1, -1, -1))[0];
            INDArray streamOut = Nd4j.exec(new MoeStreamFfn(x, topkIdx, topkWgt,
                    store.getStoreId(), 0, MoeStreamFfn.ACT_SWIGLU, 0.0f, false, false))[0];
            try {
                double maxDiff = Transforms.abs(refOut.sub(streamOut)).maxNumber().doubleValue();
                assertTrue(maxDiff < TOL, "SSD stream parity mismatch (seed=" + seed + "): maxDiff=" + maxDiff);
            } finally {
                refOut.close();
                streamOut.close();
            }
        }
    }
}
