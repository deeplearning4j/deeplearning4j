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

import org.eclipse.deeplearning4j.llm.generation.batch.MultiLoraAdapterRegistry;
import org.eclipse.deeplearning4j.llm.generation.batch.MultiLoraSgmv;
import org.eclipse.deeplearning4j.llm.generation.kvcache.DsaIndexerCacheRebuilder;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KvChunkDiskStore;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.ggml.format.GGMLDataType;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.ggml.format.GGMLTensorInfo;
import org.nd4j.ggml.format.GGUFReader;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Contract and numerical parity tests for the approved 2027-01-01 Strata Watch optimizations:
 * <ol>
 *   <li>4-worker double-buffered KV SSD gather (full prefix &amp; DSA-selective preads)</li>
 *   <li>Derived packed INT8 DSA indexer cache rebuild &amp; stale KV rewind tail trim</li>
 *   <li>Per-tensor mixed-rank 4D trailing-1 GGUF normalization with Conv2D preservation</li>
 *   <li>llama.cpp {@code .gguf} LoRA adapter loading (F32/F16/BF16/Q8_0) &amp; shared-input grouped {@code A*x} SGMV reuse</li>
 * </ol>
 */
@DisplayName("Strata 2027-01-01 Optimizations")
public class Strata20270101OptimizationsTest {

    @TempDir
    Path tempDir;

    @Test
    @DisplayName("4-worker double-buffered KV SSD gather preserves bit-exact parity for full & selective restores")
    public void testParallelDoubleBufferedFullPrefixAndSelectiveGatherParity() throws Exception {
        int blockSize = 16;
        int chunkTokens = 16;
        int totalChunks = 6; // exceeds DEFAULT_GATHER_WORKERS=4 to exercise sliding-window overlap
        int totalTokens = totalChunks * chunkTokens;
        int numLayers = 4;
        int kvHeads = 2;
        int headDim = 8;

        List<String> layerNames = new ArrayList<>();
        DataType[] dtypes = new DataType[numLayers];
        long[] kvHeadsArr = new long[numLayers];
        long[] headDimsArr = new long[numLayers];
        int[] windows = new int[numLayers];
        for (int li = 0; li < numLayers; li++) {
            layerNames.add("past_key_" + li);
            dtypes[li] = DataType.FLOAT;
            kvHeadsArr[li] = kvHeads;
            headDimsArr[li] = headDim;
            windows[li] = 0;
        }

        List<String> recNames = List.of("gdn_state_0");
        KvChunkDiskStore.ModelKvSchema schema = new KvChunkDiskStore.ModelKvSchema(
                "strata-20270101-gather-test", blockSize, chunkTokens,
                layerNames, dtypes, kvHeadsArr, headDimsArr, windows, recNames);

        int[] tokenIds = new int[totalTokens];
        for (int i = 0; i < totalTokens; i++) {
            tokenIds[i] = 100 + i * 7;
        }

        Random rng = new Random(20270101L);
        Map<String, INDArray> srcKv = new LinkedHashMap<>();
        for (String name : layerNames) {
            float[] vals = new float[totalTokens * kvHeads * headDim];
            for (int i = 0; i < vals.length; i++) {
                vals[i] = (rng.nextFloat() - 0.5f) * 4.0f;
            }
            srcKv.put(name, Nd4j.create(vals, new long[]{1L, totalTokens, kvHeads, headDim}, 'c'));
        }
        float[] recVals = new float[16];
        for (int i = 0; i < recVals.length; i++) {
            recVals[i] = (i + 1) * 0.25f;
        }
        Map<String, INDArray> srcRec = new LinkedHashMap<>();
        srcRec.put("gdn_state_0", Nd4j.create(recVals, new long[]{1L, 4L, 4L}, 'c'));

        Path diskDir = tempDir.resolve("kv-parallel-gather");
        try (KvChunkDiskStore store = new KvChunkDiskStore(diskDir, 64L * 1024L * 1024L, 16, schema)) {
            store.submitPrefixChunks(tokenIds, totalTokens, srcKv, layerNames, srcRec);
            assertTrue(store.flush(10, TimeUnit.SECONDS), "All 6 chunks should flush to disk");
            assertEquals(totalChunks, store.getChunkCount());

            KvChunkDiskStore.DiskMatch match = store.lookupLongestMatch(tokenIds, true);
            assertTrue(match.hasMatch());
            assertEquals(totalTokens, match.getMatchedTokenCount());
            assertEquals(totalChunks, match.getChunkCount());

            // 1. Full 6-chunk double-buffered parallel restore
            Map<String, INDArray> dstFull = new LinkedHashMap<>();
            for (String name : layerNames) {
                dstFull.put(name, Nd4j.zeros(DataType.FLOAT, 1L, totalTokens, kvHeads, headDim));
            }
            Map<String, INDArray> dstRec = new LinkedHashMap<>();
            dstRec.put("gdn_state_0", Nd4j.zeros(DataType.FLOAT, 1L, 4L, 4L));

            int restored = store.loadPrefixChunks(match, dstFull, layerNames, dstRec);
            assertEquals(totalTokens, restored);
            assertTrue(store.getParallelGatherChunks() >= totalChunks,
                    "Expected parallel gather across all 6 chunks, got " + store.getParallelGatherChunks());
            assertTrue(store.getDoubleBufferedH2dOverlaps() >= totalChunks - 1,
                    "Expected double-buffered H2D overlap count >= 5, got " + store.getDoubleBufferedH2dOverlaps());

            for (String name : layerNames) {
                assertArrayEquals(srcKv.get(name).data().asFloat(), dstFull.get(name).data().asFloat(), 0.0f,
                        "Full parallel gather mismatch on " + name);
            }
            assertArrayEquals(recVals, dstRec.get("gdn_state_0").data().asFloat(), 0.0f,
                    "Recurrent state mismatch after parallel full gather");

            // 2. DSA-selective 5-chunk parallel gather (deliberately skips chunk 2: tokens [32..47])
            int[] selectedPositions = new int[]{2, 3, 18, 22, 49, 50, 68, 70, 81, 95};
            Map<String, INDArray> dstSel = new LinkedHashMap<>();
            for (String name : layerNames) {
                dstSel.put(name, Nd4j.zeros(DataType.FLOAT, 1L, totalTokens, kvHeads, headDim));
            }
            long gatherBefore = store.getParallelGatherChunks();
            long overlapBefore = store.getDoubleBufferedH2dOverlaps();
            KvChunkDiskStore.SelectiveLoadResult selRes = store.loadSelectiveTokens(
                    match, selectedPositions, dstSel, layerNames, null, 2);

            assertEquals(selectedPositions.length, selRes.getRestoredTokenCount());
            assertEquals(5, selRes.getTouchedChunkCount(), "Chunk 2 must remain untouched");
            assertEquals(totalChunks, selRes.getTotalChunkCount());
            assertTrue(selRes.getBytesSkipped() > 0L);
            assertTrue(store.getParallelGatherChunks() - gatherBefore >= 5L,
                    "Selective parallel gather should process 5 touched chunks via gather pool");
            assertTrue(store.getDoubleBufferedH2dOverlaps() - overlapBefore >= 4L,
                    "Selective parallel gather should record >= 4 double-buffered overlaps");

            BitSet selectedSet = new BitSet(totalTokens);
            for (int pos : selectedPositions) {
                selectedSet.set(pos);
            }
            for (String name : layerNames) {
                INDArray expected = srcKv.get(name);
                INDArray actual = dstSel.get(name);
                for (int t = 0; t < totalTokens; t++) {
                    float[] gotRow = actual.get(NDArrayIndex.point(0), NDArrayIndex.point(t),
                            NDArrayIndex.all(), NDArrayIndex.all()).dup('c').data().asFloat();
                    if (selectedSet.get(t)) {
                        float[] expRow = expected.get(NDArrayIndex.point(0), NDArrayIndex.point(t),
                                NDArrayIndex.all(), NDArrayIndex.all()).dup('c').data().asFloat();
                        assertArrayEquals(expRow, gotRow, 0.0f,
                                "Selected token row " + t + " mismatch on " + name);
                    } else {
                        for (float v : gotRow) {
                            assertEquals(0.0f, v, 0.0f,
                                    "Unselected token row " + t + " should remain zero on " + name);
                        }
                    }
                }
            }

            for (INDArray a : dstFull.values()) a.close();
            for (INDArray a : dstRec.values()) a.close();
            for (INDArray a : dstSel.values()) a.close();
        } finally {
            for (INDArray a : srcKv.values()) a.close();
            for (INDArray a : srcRec.values()) a.close();
        }
    }

    @Test
    @DisplayName("Derived packed INT8 DSA indexer rebuild & KV rewind tail trim scrub stale rows accurately")
    public void testDerivedInt8DsaIndexerRebuildAndRewindTailTrimParity() {
        int B = 1;
        int Tk = 24;
        int validTokens = 16;
        int dIdx = 128;
        int packedWidth = dIdx + 4; // 132 B/row

        Random rng = new Random(9911L);
        float[] fpData = new float[B * Tk * dIdx];
        for (int i = 0; i < fpData.length; i++) {
            fpData[i] = (rng.nextFloat() - 0.5f) * 6.0f;
        }
        INDArray fpKeys = Nd4j.create(fpData, new long[]{B, Tk, dIdx}, 'c');
        // Pre-fill packed INT8 cache with non-zero garbage representing a stale longer session
        INDArray packedInt8 = Nd4j.valueArrayOf(new long[]{B, Tk, packedWidth}, 77L, DataType.INT8);
        INDArray kvBuf = Nd4j.ones(DataType.FLOAT, 1L, Tk, 2L, 8L).mul(3.5f);

        try {
            // 1. Trim stale KV tail beyond rewind boundary validTokens=16
            Map<String, INDArray> kvMap = Map.of("past_key_0", kvBuf);
            int trimmed = DsaIndexerCacheRebuilder.trimStaleKvTail(kvMap, List.of("past_key_0"), validTokens, Tk);
            assertEquals(1, trimmed);
            float[] kvHost = kvBuf.dup('c').data().asFloat();
            int rowStride = 2 * 8;
            for (int t = 0; t < validTokens; t++) {
                assertEquals(3.5f, kvHost[t * rowStride], 1e-6f, "Valid prefix row " + t + " must be preserved");
            }
            for (int t = validTokens; t < Tk; t++) {
                for (int j = 0; j < rowStride; j++) {
                    assertEquals(0.0f, kvHost[t * rowStride + j], 0.0f, "Stale tail row " + t + " must be zeroed");
                }
            }

            // 2. Rebuild derived packed INT8 DSA indexer keys from restored FP keys
            Map<String, INDArray> stateBuffers = new LinkedHashMap<>();
            stateBuffers.put("past_qsa_k_cache.0", packedInt8);
            INDArray orphanCache = Nd4j.valueArrayOf(new long[]{B, Tk, packedWidth}, 42L, DataType.INT8);
            stateBuffers.put("past_qsa_k_cache.1", orphanCache);
            try {
                Map<String, INDArray> fpSources = Map.of("past_qsa_k_cache.0", fpKeys);
                DsaIndexerCacheRebuilder.RebuildSummary summary =
                        DsaIndexerCacheRebuilder.invalidateOrRebuildDsaIndexerCaches(
                                stateBuffers, fpSources, validTokens, true);

                assertEquals(1, summary.getRebuiltLayers());
                assertEquals(1, summary.getScrubbedLayers());
                assertEquals(validTokens, summary.getRebuiltRows());

                // Verify byte-exact symmetric INT8 + 4-byte native-endian FP32 scale layout for rows [0, 16)
                byte[] gotBytes = packedInt8.dup('c').data().asBytes();
                ByteBuffer scaleReader = ByteBuffer.allocate(4).order(ByteOrder.nativeOrder());
                for (int t = 0; t < validTokens; t++) {
                    int fpBase = t * dIdx;
                    float absMax = 0.0f;
                    for (int d = 0; d < dIdx; d++) {
                        absMax = Math.max(absMax, Math.abs(fpData[fpBase + d]));
                    }
                    float expectedScale = absMax / 127.0f;
                    int rowOff = t * packedWidth;
                    scaleReader.clear();
                    scaleReader.put(gotBytes, rowOff + dIdx, 4);
                    scaleReader.flip();
                    float gotScale = scaleReader.getFloat();
                    assertEquals(expectedScale, gotScale, 1e-6f, "Row " + t + " FP32 scale mismatch");

                    float maxDeqErr = 0.0f;
                    for (int d = 0; d < dIdx; d++) {
                        float deq = gotBytes[rowOff + d] * gotScale;
                        maxDeqErr = Math.max(maxDeqErr, Math.abs(deq - fpData[fpBase + d]));
                    }
                    assertTrue(maxDeqErr <= expectedScale * 0.51f + 1e-5f,
                            "Row " + t + " dequant error too large: " + maxDeqErr);
                }

                // Verify tail rows [16, 24) on layer 0 are strictly zeroed
                for (int t = validTokens; t < Tk; t++) {
                    int rowOff = t * packedWidth;
                    for (int j = 0; j < packedWidth; j++) {
                        assertEquals((byte) 0, gotBytes[rowOff + j],
                                "Rebuilt cache tail byte (" + t + "," + j + ") must be zero");
                    }
                }

                // Verify orphan cache layer 1 (no restored FP source) was fully scrubbed
                byte[] orphanBytes = orphanCache.dup('c').data().asBytes();
                for (int i = 0; i < orphanBytes.length; i++) {
                    assertEquals((byte) 0, orphanBytes[i], "Orphan DSA cache must be fully scrubbed");
                }
            } finally {
                orphanCache.close();
            }
        } finally {
            fpKeys.close();
            packedInt8.close();
            kvBuf.close();
        }
    }

    @Test
    @DisplayName("GGUFReader normalizes mixed-rank [K,N,1,1] & Engram [96,rows,1,1] while preserving 4D Conv2D")
    public void testMixedRank4dTrailingUnitDimGgufNormalizationAndConvPreservation() throws Exception {
        // 1. Mixed-rank GSQ-RCO-style GGUF (some canonical 1D/2D, some 4D-padded dense/MoE, plus genuine 4D Conv2D)
        List<SyntheticGgufTensor> mixedTensors = List.of(
                new SyntheticGgufTensor("blk.0.attn_norm.weight", new long[]{8}, GGMLDataType.GGML_TYPE_F32, rampFloats(8, 1.0f)),
                new SyntheticGgufTensor("blk.0.attn_q.weight", new long[]{8, 4}, GGMLDataType.GGML_TYPE_F32, rampFloats(32, 2.0f)),
                new SyntheticGgufTensor("blk.0.attn_output_b.weight", new long[]{16, 8, 1, 1}, GGMLDataType.GGML_TYPE_F32, rampFloats(128, 3.0f)),
                new SyntheticGgufTensor("blk.0.ffn_down_shexp.weight", new long[]{12, 8, 1, 1}, GGMLDataType.GGML_TYPE_F32, rampFloats(96, 4.0f)),
                new SyntheticGgufTensor("blk.0.ffn_gate_exps.weight", new long[]{8, 4, 3, 1}, GGMLDataType.GGML_TYPE_F32, rampFloats(96, 5.0f)),
                new SyntheticGgufTensor("v.conv2d.weight", new long[]{3, 3, 1, 1}, GGMLDataType.GGML_TYPE_F32, rampFloats(9, 6.0f)),
                new SyntheticGgufTensor("v.patch_embd.weight", new long[]{2, 2, 3, 4}, GGMLDataType.GGML_TYPE_F32, rampFloats(48, 7.0f))
        );
        File mixedFile = writeSyntheticGguf(tempDir.resolve("mixed-rank-gsqrco.gguf"), Map.of(), mixedTensors);

        try (GGUFReader reader = new GGUFReader(mixedFile)) {
            GGMLMetadata meta = reader.getMetadata();
            Map<String, GGMLTensorInfo> byName = new LinkedHashMap<>();
            for (GGMLTensorInfo info : meta.getTensors()) {
                byName.put(info.getName(), info);
            }
            assertArrayEquals(new long[]{8}, byName.get("blk.0.attn_norm.weight").getShape());
            assertArrayEquals(new long[]{8, 4}, byName.get("blk.0.attn_q.weight").getShape());
            assertArrayEquals(new long[]{16, 8}, byName.get("blk.0.attn_output_b.weight").getShape());
            assertEquals(2, byName.get("blk.0.attn_output_b.weight").getNumDimensions());
            assertArrayEquals(new long[]{12, 8}, byName.get("blk.0.ffn_down_shexp.weight").getShape());
            assertArrayEquals(new long[]{8, 4, 3}, byName.get("blk.0.ffn_gate_exps.weight").getShape());
            assertEquals(3, byName.get("blk.0.ffn_gate_exps.weight").getNumDimensions());
            // Genuine 4D spatial conv weights MUST stay rank-4
            assertArrayEquals(new long[]{3, 3, 1, 1}, byName.get("v.conv2d.weight").getShape());
            assertArrayEquals(new long[]{2, 2, 3, 4}, byName.get("v.patch_embd.weight").getShape());

            // Verify raw payload bytes remain intact after rank normalization
            byte[] outBBytes = reader.readTensorData(byName.get("blk.0.attn_output_b.weight"));
            ByteBuffer bb = ByteBuffer.wrap(outBBytes).order(ByteOrder.LITTLE_ENDIAN);
            assertEquals(3.0f, bb.getFloat(), 0.0f);
            assertEquals(3.0f + 0.01f, bb.getFloat(), 1e-6f);
        }

        // 2. Engram-only GGUF with zero 1D tensors ([96, 8, 1, 1] -> [96, 8])
        List<SyntheticGgufTensor> engramOnly = List.of(
                new SyntheticGgufTensor("engram.0.weight", new long[]{96, 8, 1, 1}, GGMLDataType.GGML_TYPE_F32, rampFloats(96 * 8, 0.5f))
        );
        File engramFile = writeSyntheticGguf(tempDir.resolve("engram-only.gguf"), Map.of(), engramOnly);
        try (GGUFReader reader = new GGUFReader(engramFile)) {
            GGMLTensorInfo engram = reader.getMetadata().getTensors().get(0);
            assertArrayEquals(new long[]{96, 8}, engram.getShape());
            assertEquals(2, engram.getNumDimensions());
        }
    }

    @Test
    @DisplayName("GGUF LoRA loader (F32/F16/BF16/Q8_0) & shared-input grouped A*x SGMV match ungrouped LoRA")
    public void testGgufLoraLoaderAllDtypesAndGroupedSharedInputAxReuseParity() throws Exception {
        int inDim = 32; // multiple of 32 for Q8_0 test
        int rank = 4;
        int outQ = 16;
        int outK = 12;
        int outV = 12;
        int outGate = 32;
        int vocab = 8;
        float alpha = 16.0f;
        float scaleMultiplier = 0.5f;

        Random rng = new Random(12839L);
        // PyTorch/GGML row-major storage: A is [rank, inDim] (GGML dims [inDim, rank]),
        // B is [outDim, rank] (GGML dims [rank, outDim]).
        float[] qA = randFloats(rng, rank * inDim, 0.25f);
        float[] qB = randFloats(rng, outQ * rank, 0.25f);
        float[] kA = randFloats(rng, rank * inDim, 0.25f);
        float[] kB = randFloats(rng, outK * rank, 0.25f);
        float[] vA = randFloats(rng, rank * inDim, 0.25f);
        float[] vB = randFloats(rng, outV * rank, 0.25f);
        float[] gA = randFloats(rng, rank * inDim, 0.5f);
        float[] gB = randFloats(rng, outGate * rank, 0.5f);
        float[] lmA = randFloats(rng, rank * inDim, 0.2f);
        float[] lmB = randFloats(rng, vocab * rank, 0.2f);

        List<SyntheticGgufTensor> loraTensors = List.of(
                new SyntheticGgufTensor("blk.0.attn_q.weight.lora_a", new long[]{inDim, rank}, GGMLDataType.GGML_TYPE_F32, qA),
                new SyntheticGgufTensor("blk.0.attn_q.weight.lora_b", new long[]{rank, outQ}, GGMLDataType.GGML_TYPE_F32, qB),
                new SyntheticGgufTensor("blk.0.attn_k.weight.lora_a", new long[]{inDim, rank}, GGMLDataType.GGML_TYPE_F16, kA),
                new SyntheticGgufTensor("blk.0.attn_k.weight.lora_b", new long[]{rank, outK}, GGMLDataType.GGML_TYPE_F16, kB),
                new SyntheticGgufTensor("blk.0.attn_v.weight.lora_a", new long[]{inDim, rank}, GGMLDataType.GGML_TYPE_BF16, vA),
                new SyntheticGgufTensor("blk.0.attn_v.weight.lora_b", new long[]{rank, outV}, GGMLDataType.GGML_TYPE_BF16, vB),
                new SyntheticGgufTensor("blk.0.ffn_gate.weight.lora_a", new long[]{inDim, rank}, GGMLDataType.GGML_TYPE_Q8_0, gA),
                new SyntheticGgufTensor("blk.0.ffn_gate.weight.lora_b", new long[]{rank, outGate}, GGMLDataType.GGML_TYPE_Q8_0, gB),
                new SyntheticGgufTensor("output.weight.lora_a", new long[]{inDim, rank}, GGMLDataType.GGML_TYPE_F32, lmA),
                new SyntheticGgufTensor("output.weight.lora_b", new long[]{rank, vocab}, GGMLDataType.GGML_TYPE_F32, lmB)
        );

        Map<String, Object> meta = new LinkedHashMap<>();
        meta.put("general.type", "adapter");
        meta.put("adapter.type", "lora");
        meta.put("adapter.lora.alpha", alpha);
        File ggufFile = writeSyntheticGguf(tempDir.resolve("test-adapter.gguf"), meta, loraTensors);

        try (MultiLoraAdapterRegistry registry = new MultiLoraAdapterRegistry()) {
            MultiLoraAdapterRegistry.LoraAdapter ggufAdapter =
                    registry.loadFromGguf("gguf-lora", ggufFile.toPath(), scaleMultiplier);
            assertNotNull(ggufAdapter);
            assertEquals(rank, ggufAdapter.getRank());
            assertNotNull(ggufAdapter.getLmHeadAdapter(), "output.weight.lora_a/b must map to lm_head");
            assertNotNull(ggufAdapter.getProjection("blk.0.attn_q"));
            assertNotNull(ggufAdapter.getProjection("blk.0.attn_k"));
            assertNotNull(ggufAdapter.getProjection("blk.0.attn_v"));
            assertNotNull(ggufAdapter.getProjection("blk.0.ffn_gate"));

            float expectedScale = (alpha / rank) * scaleMultiplier;
            assertEquals(expectedScale, ggufAdapter.getProjection("blk.0.attn_q").getScale(), 1e-6f);
            assertEquals(inDim, ggufAdapter.getProjection("blk.0.attn_q").getInputDim());
            assertEquals(outQ, ggufAdapter.getProjection("blk.0.attn_q").getOutputDim());

            // Also verify loadFromDirectory auto-dispatches .gguf files
            MultiLoraAdapterRegistry.LoraAdapter autoAdapter =
                    registry.loadFromDirectory("gguf-auto", ggufFile.toPath());
            assertEquals(alpha / rank, autoAdapter.getProjection("blk.0.attn_q").getScale(), 1e-6f);

            // Register a second adapter whose attn_k & attn_v share the exact same loraA instance
            INDArray sharedA = Nd4j.create(randFloats(rng, inDim * rank, 0.25f), new long[]{inDim, rank}, 'c');
            INDArray sharedBk = Nd4j.create(randFloats(rng, rank * outK, 0.25f), new long[]{rank, outK}, 'c');
            INDArray sharedBv = Nd4j.create(randFloats(rng, rank * outV, 0.25f), new long[]{rank, outV}, 'c');
            MultiLoraAdapterRegistry.LoraAdapter sharedAAdapter = MultiLoraAdapterRegistry.LoraAdapter
                    .builder("shared-a", rank, 8.0f)
                    .projection("blk.0.attn_k", sharedA, sharedBk)
                    .projection("blk.0.attn_v", sharedA, sharedBv)
                    .build();
            registry.register(sharedAAdapter);

            MultiLoraAdapterRegistry.GroupedLoraA dedupGroup = sharedAAdapter.getOrBuildGroupedLoraA(
                    List.of("blk.0.attn_k", "blk.0.attn_v"), DataType.FLOAT);
            assertEquals(1, dedupGroup.getUniqueMatrixCount(),
                    "Shared loraA references across targets must deduplicate to 1 matrix");

            // Compare grouped shared-input SGMV vs separate unfused applyProjectionInPlace across mixed batch
            int B = 4;
            String[] adapterIds = new String[]{"gguf-lora", null, "shared-a", "gguf-lora"};
            INDArray sharedX = Nd4j.create(randFloats(rng, B * inDim, 1.0f), new long[]{B, inDim}, 'c');

            Map<String, INDArray> groupedOuts = new LinkedHashMap<>();
            Map<String, INDArray> refOuts = new LinkedHashMap<>();
            groupedOuts.put("blk.0.attn_q", Nd4j.zeros(DataType.FLOAT, B, outQ));
            groupedOuts.put("blk.0.attn_k", Nd4j.zeros(DataType.FLOAT, B, outK));
            groupedOuts.put("blk.0.attn_v", Nd4j.zeros(DataType.FLOAT, B, outV));
            refOuts.put("blk.0.attn_q", Nd4j.zeros(DataType.FLOAT, B, outQ));
            refOuts.put("blk.0.attn_k", Nd4j.zeros(DataType.FLOAT, B, outK));
            refOuts.put("blk.0.attn_v", Nd4j.zeros(DataType.FLOAT, B, outV));

            try {
                MultiLoraSgmv.GroupedSgmvStats stats = MultiLoraSgmv.applySharedInputGroupInPlace(
                        sharedX, groupedOuts, B, adapterIds, registry);
                for (Map.Entry<String, INDArray> e : refOuts.entrySet()) {
                    MultiLoraSgmv.applyProjectionInPlace(sharedX, e.getValue(), B, adapterIds, registry, e.getKey());
                }

                // gguf-lora has 3 targets (1 fused shrink vs 3 unfused); shared-a has 2 targets (1 fused vs 2 unfused)
                assertEquals(2, stats.getSegmentsExecuted());
                assertEquals(2, stats.getShrinkMatmulsExecuted());
                assertEquals(5, stats.getUnfusedShrinkMatmuls());
                assertEquals(3, stats.getShrinkLaunchesSaved());

                for (String target : groupedOuts.keySet()) {
                    float[] got = groupedOuts.get(target).dup('c').data().asFloat();
                    float[] ref = refOuts.get(target).dup('c').data().asFloat();
                    assertArrayEquals(ref, got, 1e-5f,
                            "Grouped shared-input SGMV must match unfused SGMV on " + target);
                }

                // Verify base-model lane (lane 1, adapterId == null) stayed strictly zero
                for (String target : groupedOuts.keySet()) {
                    float[] baseRow = groupedOuts.get(target).getRow(1).dup('c').data().asFloat();
                    for (float v : baseRow) {
                        assertEquals(0.0f, v, 0.0f, "Base-model lane must remain zero on " + target);
                    }
                }
            } finally {
                sharedX.close();
                for (INDArray a : groupedOuts.values()) a.close();
                for (INDArray a : refOuts.values()) a.close();
            }
        }
    }

    // ── Synthetic GGUF writer helpers ────────────────────────────────────────────

    private static final class SyntheticGgufTensor {
        final String name;
        final long[] dims;
        final GGMLDataType type;
        final float[] values;

        SyntheticGgufTensor(String name, long[] dims, GGMLDataType type, float[] values) {
            this.name = name;
            this.dims = dims;
            this.type = type;
            this.values = values;
        }
    }

    private static float[] rampFloats(int n, float base) {
        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            out[i] = base + i * 0.01f;
        }
        return out;
    }

    private static float[] randFloats(Random rng, int n, float scale) {
        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            out[i] = (rng.nextFloat() - 0.5f) * 2.0f * scale;
        }
        return out;
    }

    private static File writeSyntheticGguf(Path outPath,
                                           Map<String, Object> metadata,
                                           List<SyntheticGgufTensor> tensors) throws IOException {
        byte[][] encodedPayloads = new byte[tensors.size()][];
        long[] offsets = new long[tensors.size()];
        long runningOffset = 0L;
        for (int i = 0; i < tensors.size(); i++) {
            encodedPayloads[i] = encodeGgmlPayload(tensors.get(i).type, tensors.get(i).values);
            offsets[i] = runningOffset;
            runningOffset += encodedPayloads[i].length;
            long rem = runningOffset % 32L;
            if (rem != 0L) {
                runningOffset += (32L - rem);
            }
        }

        ByteArrayOutputStream header = new ByteArrayOutputStream();
        putIntLE(header, 0x46554747); // GGUF magic
        putIntLE(header, 3);          // version 3
        putLongLE(header, tensors.size());
        putLongLE(header, metadata.size());

        for (Map.Entry<String, Object> e : metadata.entrySet()) {
            putStringLE(header, e.getKey());
            Object v = e.getValue();
            if (v instanceof String) {
                putIntLE(header, 8);
                putStringLE(header, (String) v);
            } else if (v instanceof Float) {
                putIntLE(header, 6);
                putIntLE(header, Float.floatToRawIntBits((Float) v));
            } else if (v instanceof Integer) {
                putIntLE(header, 4);
                putIntLE(header, (Integer) v);
            } else {
                throw new IllegalArgumentException("Unsupported synthetic metadata value: " + v);
            }
        }

        for (int i = 0; i < tensors.size(); i++) {
            SyntheticGgufTensor t = tensors.get(i);
            putStringLE(header, t.name);
            putIntLE(header, t.dims.length);
            for (long d : t.dims) {
                putLongLE(header, d);
            }
            putIntLE(header, t.type.getTypeId());
            putLongLE(header, offsets[i]);
        }

        while (header.size() % 32 != 0) {
            header.write(0);
        }
        for (int i = 0; i < tensors.size(); i++) {
            header.write(encodedPayloads[i]);
            while (header.size() % 32 != 0) {
                header.write(0);
            }
        }

        Files.write(outPath, header.toByteArray());
        return outPath.toFile();
    }

    private static byte[] encodeGgmlPayload(GGMLDataType type, float[] values) {
        if (type == GGMLDataType.GGML_TYPE_F32) {
            ByteBuffer bb = ByteBuffer.allocate(values.length * 4).order(ByteOrder.LITTLE_ENDIAN);
            for (float v : values) {
                bb.putFloat(v);
            }
            return bb.array();
        }
        if (type == GGMLDataType.GGML_TYPE_BF16) {
            ByteBuffer bb = ByteBuffer.allocate(values.length * 2).order(ByteOrder.LITTLE_ENDIAN);
            for (float v : values) {
                int bits = Float.floatToRawIntBits(v);
                bb.putShort((short) (bits >>> 16));
            }
            return bb.array();
        }
        if (type == GGMLDataType.GGML_TYPE_F16) {
            ByteBuffer bb = ByteBuffer.allocate(values.length * 2).order(ByteOrder.LITTLE_ENDIAN);
            for (float v : values) {
                bb.putShort(floatToHalfBits(v));
            }
            return bb.array();
        }
        if (type == GGMLDataType.GGML_TYPE_Q8_0) {
            int blocks = values.length / 32;
            ByteBuffer bb = ByteBuffer.allocate(blocks * 34).order(ByteOrder.LITTLE_ENDIAN);
            for (int b = 0; b < blocks; b++) {
                int base = b * 32;
                float absMax = 0.0f;
                for (int j = 0; j < 32; j++) {
                    absMax = Math.max(absMax, Math.abs(values[base + j]));
                }
                float scale = absMax > 0.0f ? absMax / 127.0f : 0.0f;
                float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
                bb.putShort(floatToHalfBits(scale));
                for (int j = 0; j < 32; j++) {
                    int q = Math.round(values[base + j] * inv);
                    q = Math.max(-127, Math.min(127, q));
                    bb.put((byte) q);
                }
            }
            return bb.array();
        }
        throw new IllegalArgumentException("Unsupported test encode type: " + type);
    }

    private static short floatToHalfBits(float val) {
        int fbits = Float.floatToRawIntBits(val);
        int sign = (fbits >>> 16) & 0x8000;
        int exp = ((fbits >>> 23) & 0xFF) - 127 + 15;
        int mant = fbits & 0x007FFFFF;
        if (exp <= 0) {
            return (short) sign;
        }
        if (exp >= 31) {
            return (short) (sign | 0x7C00);
        }
        return (short) (sign | (exp << 10) | (mant >>> 13));
    }

    private static void putIntLE(ByteArrayOutputStream out, int v) {
        out.write(v & 0xFF);
        out.write((v >>> 8) & 0xFF);
        out.write((v >>> 16) & 0xFF);
        out.write((v >>> 24) & 0xFF);
    }

    private static void putLongLE(ByteArrayOutputStream out, long v) {
        for (int i = 0; i < 8; i++) {
            out.write((int) ((v >>> (i * 8)) & 0xFFL));
        }
    }

    private static void putStringLE(ByteArrayOutputStream out, String s) throws IOException {
        byte[] bytes = s.getBytes(StandardCharsets.UTF_8);
        putLongLE(out, bytes.length);
        out.write(bytes);
    }
}
