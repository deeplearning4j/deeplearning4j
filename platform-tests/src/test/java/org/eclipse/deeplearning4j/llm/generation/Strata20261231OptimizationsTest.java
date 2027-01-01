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

import org.eclipse.deeplearning4j.llm.generation.constraint.ConstraintConfig;
import org.eclipse.deeplearning4j.llm.generation.constraint.ConstraintMasker;
import org.eclipse.deeplearning4j.llm.generation.constraint.JsonObjectConstraint;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KvChunkDiskStore;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KvPrefixBlockPool;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.generation.speculative.NgramSpeculator;
import org.eclipse.deeplearning4j.llm.generation.speculative.TreeAttentionVerifier;
import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.eclipse.deeplearning4j.vlm.pipeline.VLMPipelineExecutor;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DsaLightningIndexer;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MoeTopkSigmoid;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end contract and parity tests for the Strata v0.2.47 / 2026-12-31 optimizations:
 * <ul>
 *   <li>Wide lossless suffix-copy verification up to {@code T<=32} ({@link NgramSpeculator})</li>
 *   <li>GGML {@code IQ4_NL} 33.2 GiB external Engram decoding ({@link ExternalEngramTableStore})</li>
 *   <li>DSA-selective coalesced cold-KV SSD reads ({@link KvChunkDiskStore#loadSelectiveTokens})</li>
 *   <li>Calibrated DFlash-2 Tree-16 candidate selection ({@link TreeAttentionVerifier})</li>
 *   <li>Universal Dynamic Elastic Vision host-RAM offload/reload ({@link VLMPipelineExecutor})</li>
 *   <li>Certified 132 B INT8 DSA indexer pool parity ({@link DsaLightningIndexer})</li>
 * </ul>
 */
public class Strata20261231OptimizationsTest {

    private static final int[] EXPECTED_IQ4_NL_LUT = {
            -127, -104, -83, -65, -49, -35, -22, -10,
            1, 13, 25, 38, 53, 69, 89, 113
    };

    @Test
    public void testWideSuffixCopySpeculatorRampsTo32AndResetsOnMiss() {
        NgramSpeculator wide = NgramSpeculator.withWideSuffixCopy(3, 5, 32);

        List<Integer> history = new ArrayList<>();
        for (int i = 0; i < 64; i++) {
            history.add(1000 + i);
        }
        for (int i = 0; i < 8; i++) {
            history.add(9000 + i);
        }
        for (int i = 0; i < 10; i++) {
            history.add(1000 + i);
        }

        int[] firstProposal = wide.speculate(history);
        assertTrue(firstProposal.length >= 16,
                "Long suffix match (>= 6 tokens) should immediately engage wide burst >= 16, got " + firstProposal.length);
        for (int i = 0; i < firstProposal.length; i++) {
            assertEquals(1010 + i, firstProposal[i], "Verbatim copy mismatch at offset " + i);
        }

        wide.recordOutcome(firstProposal.length, firstProposal.length);
        wide.recordOutcome(firstProposal.length, firstProposal.length);
        int[] burst32 = wide.speculate(history);
        assertEquals(32, burst32.length, "Sustained copy burst must reach T=32");
        for (int i = 0; i < 32; i++) {
            assertEquals(1010 + i, burst32[i]);
        }

        wide.recordOutcome(32, 0);
        assertEquals(5, wide.getCurrentAdaptiveMaxTokens(), "Miss must snap adaptive window back to base k=5");

        NgramSpeculator fixed = new NgramSpeculator(3, 5);
        int[] fixedProp = fixed.speculate(history);
        assertEquals(5, fixedProp.length);
    }

    @Test
    public void testExternalEngramIq4NlExactGgmlDecodeParity(@TempDir Path tmpDir) throws IOException {
        int headDim = 64;
        int totalRows = 4;
        assertEquals(36, ExternalEngramTableStore.RowEncoding.IQ4_NL.rowBytes(headDim));
        assertEquals(ExternalEngramTableStore.RowEncoding.IQ4_NL,
                ExternalEngramTableStore.RowEncoding.fromGgmlType(ExternalEngramTableStore.GGML_TYPE_IQ4_NL));

        Path modelPath = tmpDir.resolve("Hy4.1-flash-Q2_K_XL.gguf");
        Files.write(modelPath, new byte[]{0});
        Path iq4Path = tmpDir.resolve("Hy4.1-flash-Engram-IQ4_NL.gguf");

        int rowBytes = ExternalEngramTableStore.RowEncoding.IQ4_NL.rowBytes(headDim);
        ByteBuffer raw = ByteBuffer.allocate(totalRows * rowBytes).order(ByteOrder.LITTLE_ENDIAN);
        short fp16Half = (short) 0x3800;
        short fp16Quarter = (short) 0x3400;
        for (int r = 0; r < totalRows; r++) {
            for (int b = 0; b < 2; b++) {
                raw.putShort((r + b) % 2 == 0 ? fp16Half : fp16Quarter);
                for (int j = 0; j < 16; j++) {
                    int loNib = (j + r) & 0x0F;
                    int hiNib = (15 - j + b) & 0x0F;
                    raw.put((byte) (loNib | (hiNib << 4)));
                }
            }
        }
        Files.write(iq4Path, raw.array());

        assertEquals(iq4Path, ExternalEngramTableStore.resolveExternalEngramPath(modelPath, null));
        assertEquals(ExternalEngramTableStore.RowEncoding.IQ4_NL,
                ExternalEngramTableStore.RowEncoding.inferFromPath(iq4Path));

        try (ExternalEngramTableStore store = new ExternalEngramTableStore(
                iq4Path, 0L, totalRows, headDim, ExternalEngramTableStore.RowEncoding.IQ4_NL, 64)) {
            for (int r = 0; r < totalRows; r++) {
                float[] row = store.readRow(r);
                assertEquals(headDim, row.length);
                for (int b = 0; b < 2; b++) {
                    float scale = ((r + b) % 2 == 0) ? 0.5f : 0.25f;
                    int base = b * 32;
                    for (int j = 0; j < 16; j++) {
                        int loNib = (j + r) & 0x0F;
                        int hiNib = (15 - j + b) & 0x0F;
                        assertEquals(scale * EXPECTED_IQ4_NL_LUT[loNib], row[base + j], 1e-6f);
                        assertEquals(scale * EXPECTED_IQ4_NL_LUT[hiNib], row[base + 16 + j], 1e-6f);
                    }
                }
            }
        }
    }

    @Test
    public void testKvChunkDiskStoreSelectiveCoalescedColdReads(@TempDir Path tmpDir) throws Exception {
        int chunkTokens = 16;
        int totalTokens = 64;
        List<String> layerNames = Arrays.asList("past_key.0", "past_value.0");
        KvChunkDiskStore.ModelKvSchema schema = new KvChunkDiskStore.ModelKvSchema(
                "strata-e12-test", 16, chunkTokens, layerNames,
                new DataType[]{DataType.FLOAT, DataType.FLOAT},
                new long[]{2L, 2L}, new long[]{8L, 8L},
                new int[]{0, 0}, Collections.emptyList());

        int[] tokenIds = new int[totalTokens];
        for (int i = 0; i < totalTokens; i++) {
            tokenIds[i] = 100 + i;
        }

        Map<String, INDArray> srcKv = new HashMap<>();
        INDArray srcK = Nd4j.linspace(1.0, totalTokens * 16.0, totalTokens * 16L, DataType.FLOAT)
                .reshape(1, totalTokens, 2, 8);
        INDArray srcV = Nd4j.linspace(10001.0, 10000.0 + totalTokens * 16.0, totalTokens * 16L, DataType.FLOAT)
                .reshape(1, totalTokens, 2, 8);
        srcKv.put("past_key.0", srcK);
        srcKv.put("past_value.0", srcV);

        try (KvChunkDiskStore store = new KvChunkDiskStore(tmpDir, 64L * 1024L * 1024L, 16, schema);
             KvPrefixBlockPool pool = new KvPrefixBlockPool(16, 4L * 1024L * 1024L, 4096, 32)) {
            pool.attachDiskStore(store);
            pool.storeCompletedPrefill(tokenIds, totalTokens, srcKv, layerNames, null);
            assertTrue(store.flush(10, TimeUnit.SECONDS));

            KvChunkDiskStore.DiskMatch match = store.lookupLongestMatch(tokenIds, false);
            assertTrue(match.hasMatch());
            assertEquals(totalTokens, match.getMatchedTokenCount());
            assertEquals(4, match.getChunkCount());

            int[] selected = new int[]{62, 5, 50, 2, 51, 3, 50};
            INDArray dstK = Nd4j.zeros(DataType.FLOAT, 1, totalTokens, 2, 8);
            INDArray dstV = Nd4j.zeros(DataType.FLOAT, 1, totalTokens, 2, 8);
            Map<String, INDArray> dstKv = new HashMap<>();
            dstKv.put("past_key.0", dstK);
            dstKv.put("past_value.0", dstV);

            KvChunkDiskStore.SelectiveLoadResult res = store.loadSelectiveTokens(
                    match, selected, dstKv, layerNames, null, 4);

            assertEquals(6, res.getRestoredTokenCount(), "Deduplicated selected tokens should be 6");
            assertEquals(2, res.getTouchedChunkCount(), "Only chunks 0 and 3 should be opened");
            assertEquals(4, res.getTotalChunkCount());
            assertEquals(3, res.getCoalescedSpanCount(), "Nearby rows [2,3,5] and [50,51] should coalesce");
            assertTrue(res.getBytesSkipped() > res.getBytesRead(),
                    "Selective reads should skip majority of cold KV bytes: read="
                            + res.getBytesRead() + " skipped=" + res.getBytesSkipped());

            int[] expectedPositions = new int[]{2, 3, 5, 50, 51, 62};
            for (int pos : expectedPositions) {
                INDArray expectedK = srcK.get(NDArrayIndex.point(0), NDArrayIndex.point(pos), NDArrayIndex.all(), NDArrayIndex.all());
                INDArray actualK = dstK.get(NDArrayIndex.point(0), NDArrayIndex.point(pos), NDArrayIndex.all(), NDArrayIndex.all());
                INDArray expectedV = srcV.get(NDArrayIndex.point(0), NDArrayIndex.point(pos), NDArrayIndex.all(), NDArrayIndex.all());
                INDArray actualV = dstV.get(NDArrayIndex.point(0), NDArrayIndex.point(pos), NDArrayIndex.all(), NDArrayIndex.all());
                assertEquals(0.0, expectedK.sub(actualK).normmaxNumber().doubleValue(), 1e-6, "K mismatch at pos " + pos);
                assertEquals(0.0, expectedV.sub(actualV).normmaxNumber().doubleValue(), 1e-6, "V mismatch at pos " + pos);
            }
            assertEquals(0.0, dstK.get(NDArrayIndex.point(0), NDArrayIndex.point(20), NDArrayIndex.all(), NDArrayIndex.all())
                    .normmaxNumber().doubleValue(), 1e-6);

            dstK.close();
            dstV.close();
        } finally {
            srcK.close();
            srcV.close();
        }
    }

    @Test
    public void testCalibratedDflash2Tree16BuilderAndVerification() {
        int vocab = 8;
        float[][] stepLogits = new float[][]{
                {0.1f, 4.5f, 3.8f, 0.2f, 0.0f, 0.0f, 0.0f, 0.0f},
                {0.0f, 0.2f, 0.1f, 4.2f, 3.1f, 0.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, 0.0f, 0.0f, 0.1f, 4.0f, 2.9f, 0.0f},
                {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.2f, 3.9f}
        };

        TreeAttentionVerifier.TreeBuildResult built = TreeAttentionVerifier.buildCalibratedCandidateTree(0, stepLogits);
        assertNotNull(built.getRoot());
        assertEquals(TreeAttentionVerifier.DEFAULT_DFLASH_TREE_BUDGET, built.getTreeSize(),
                "Calibrated DFlash-2 tree should fill the Tree-16 budget");

        INDArray mask = TreeAttentionVerifier.buildTreeAttentionMask(built.getRoot(), built.getTreeSize(), 4L);
        INDArray posIds = TreeAttentionVerifier.buildTreePositionIds(built.getRoot(), built.getTreeSize(), 4L);
        assertArrayEquals(new long[]{1, 1, 16, 20}, mask.shape());
        assertArrayEquals(new long[]{1, 16}, posIds.shape());

        INDArray targetLogits = Nd4j.zeros(DataType.FLOAT, 1, built.getTreeSize(), vocab);
        int[] flatTokens = TreeAttentionVerifier.flattenTokenIds(built.getRoot(), built.getTreeSize());
        targetLogits.putScalar(new long[]{0, 0, 2}, 10.0f);
        for (int idx = 1; idx < built.getTreeSize(); idx++) {
            if (flatTokens[idx] == 2) {
                targetLogits.putScalar(new long[]{0, idx, 3}, 10.0f);
            } else if (flatTokens[idx] == 3) {
                targetLogits.putScalar(new long[]{0, idx, 5}, 10.0f);
            } else if (flatTokens[idx] == 5) {
                targetLogits.putScalar(new long[]{0, idx, 7}, 10.0f);
            } else {
                targetLogits.putScalar(new long[]{0, idx, 0}, 10.0f);
            }
        }

        TreeAttentionVerifier.TreeVerificationResult verified =
                TreeAttentionVerifier.verifyTree(built.getRoot(), built.getTreeSize(), targetLogits);
        assertTrue(verified.getAcceptedTokens().length >= 2,
                "Calibrated Tree-16 must recover alternate branch starting at token 2, got "
                        + Arrays.toString(verified.getAcceptedTokens()));
        assertEquals(2, verified.getAcceptedTokens()[0]);
        assertEquals(3, verified.getAcceptedTokens()[1]);

        mask.close();
        posIds.close();
        targetLogits.close();
    }

    @Test
    public void testElasticVisionOffloadAndReloadCycle() {
        SameDiff vision = SameDiff.create();
        SDVariable x = vision.placeHolder("pixel_values", DataType.FLOAT, 1, 4);
        SDVariable w = vision.constant("vision_w", Nd4j.create(new float[]{2.0f, -1.0f, 0.5f, 3.0f}, new long[]{1, 4}));
        SDVariable b = vision.constant("vision_b", Nd4j.create(new float[]{1.0f, 2.0f, 3.0f, 4.0f}, new long[]{1, 4}));
        x.mul(w).add("vision_out", b);

        try (VLMPipelineExecutor exec = new VLMPipelineExecutor(vision, 0, null, 0, null)) {
            assertFalse(exec.isEncoderOffloaded());

            INDArray in1 = Nd4j.create(new float[]{1.0f, 2.0f, 4.0f, 1.0f}, new long[]{1, 4});
            List<INDArray> out1 = exec.encodeAllPagesElastic(
                    Collections.singletonList(Collections.singletonMap("pixel_values", in1)),
                    new String[]{"vision_out"});
            assertTrue(exec.isEncoderOffloaded(), "Encoder constants must offload to Host RAM after elastic encode");
            assertEquals(1, out1.size());
            assertArrayEquals(new float[]{3.0f, 0.0f, 5.0f, 7.0f}, out1.get(0).toFloatVector(), 1e-5f);

            INDArray in2 = Nd4j.create(new float[]{1.0f, 2.0f, 4.0f, 1.0f}, new long[]{1, 4});
            List<INDArray> out2 = exec.encodeAllPagesElastic(
                    Collections.singletonList(Collections.singletonMap("pixel_values", in2)),
                    new String[]{"vision_out"});
            assertTrue(exec.isEncoderOffloaded(), "Encoder constants must re-offload after second elastic turn");
            assertArrayEquals(out1.get(0).toFloatVector(), out2.get(0).toFloatVector(), 1e-6f);

            in1.close();
            in2.close();
            out1.get(0).close();
            out2.get(0).close();
        }
    }

    @Test
    public void testDsaLightningIndexerInt8PackedPoolParity() {
        int B = 1;
        int Tq = 2;
        int Hidx = 4;
        int Didx = 128;
        int Tk = 16;
        int topK = 4;
        float wScale = 0.25f;
        float maskFill = -1.0e9f;

        Random rng = new Random(42L);
        float[] qArr = new float[B * Tq * Hidx * Didx];
        float[] kAll = new float[B * Tk * Didx];
        float[] wArr = new float[B * Tq * Hidx];
        for (int i = 0; i < qArr.length; i++) qArr[i] = (float) rng.nextGaussian();
        for (int i = 0; i < kAll.length; i++) kAll[i] = (float) rng.nextGaussian();
        for (int i = 0; i < wArr.length; i++) wArr[i] = 0.5f + rng.nextFloat();
        for (int topIdx : new int[]{1, 4, 9, 13}) {
            for (int d = 0; d < Didx; d++) {
                kAll[topIdx * Didx + d] = qArr[d] * 3.0f;
            }
        }

        float[] maskArr = new float[B * 1 * Tq * Tk];
        Arrays.fill(maskArr, 0.0f);

        INDArray idxQ = Nd4j.create(qArr, new long[]{B, Tq, Hidx, Didx}, 'c');
        INDArray idxW = Nd4j.create(wArr, new long[]{B, Tq, Hidx}, 'c');
        INDArray causalMask = Nd4j.create(maskArr, new long[]{B, 1, Tq, Tk}, 'c');

        INDArray pastFp32 = Nd4j.zeros(DataType.FLOAT, B, Tk, Didx);
        INDArray pastInt8 = Nd4j.zeros(DataType.INT8, B, Tk, Didx + 4);
        assertEquals(132L, pastInt8.size(2), "Certified INT8 indexer row must be 132 bytes for Didx=128");

        INDArray effFp32 = null;
        INDArray effInt8 = null;
        for (int pos = 0; pos < Tk; pos += Tq) {
            float[] kSlice = Arrays.copyOfRange(kAll, pos * Didx, (pos + Tq) * Didx);
            INDArray idxK = Nd4j.create(kSlice, new long[]{B, Tq, Didx}, 'c');
            INDArray cachePos = Nd4j.scalar(DataType.INT64, (long) pos);

            DsaLightningIndexer fpOp = new DsaLightningIndexer(idxQ, idxK, idxW, pastFp32, causalMask, cachePos, topK, wScale, maskFill);
            INDArray[] fpOut = Nd4j.getExecutioner().exec(fpOp);
            pastFp32.close();
            pastFp32 = fpOut[0];
            if (effFp32 != null) effFp32.close();
            effFp32 = fpOut[1];

            DsaLightningIndexer i8Op = new DsaLightningIndexer(idxQ, idxK, idxW, pastInt8, causalMask, cachePos, topK, wScale, maskFill);
            INDArray[] i8Out = Nd4j.getExecutioner().exec(i8Op);
            pastInt8.close();
            pastInt8 = i8Out[0];
            if (effInt8 != null) effInt8.close();
            effInt8 = i8Out[1];

            idxK.close();
            cachePos.close();
        }

        assertNotNull(effFp32);
        assertNotNull(effInt8);
        float[] fpMask = effFp32.toFloatVector();
        float[] i8Mask = effInt8.toFloatVector();
        assertEquals(fpMask.length, i8Mask.length);
        for (int i = 0; i < fpMask.length; i++) {
            boolean fpKept = fpMask[i] > -1.0e4f;
            boolean i8Kept = i8Mask[i] > -1.0e4f;
            assertEquals(fpKept, i8Kept, "Top-K mask mismatch at flat index " + i);
        }

        idxQ.close();
        idxW.close();
        causalMask.close();
        pastFp32.close();
        pastInt8.close();
        effFp32.close();
        effInt8.close();
    }

    @Test
    public void testOnLoadBf16LmHeadToQ8QuantizerAndConstrainedDraftWindow() {
        String prev = System.getProperty(MtpDraftLmHeadQuantizer.Q8_TARGET_SYS_PROP);
        try {
            System.setProperty(MtpDraftLmHeadQuantizer.Q8_TARGET_SYS_PROP, "force");
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("hidden", DataType.BFLOAT16, 1, 2, 64);
            INDArray wBf16 = Nd4j.randn(DataType.FLOAT, 128, 64).mul(0.2f).castTo(DataType.BFLOAT16);
            SDVariable wVar = sd.var("output.weight", wBf16);
            sd.mmul("logits", x, wVar.permute(1, 0));

            assertTrue(MtpDraftLmHeadQuantizer.maybeOptimizeTargetLmHeadToQ8(sd, "logits"),
                    "BF16 output.weight should rewrite to Q8_0 GgmlQMatMul");
            SameDiffOp producer = sd.getOps().get(sd.getVariables().get("logits").getOutputOfOp());
            assertInstanceOf(GgmlQMatMul.class, producer.getOp());
            GgmlQMatMul q8Op = (GgmlQMatMul) producer.getOp();
            assertEquals(GgmlQMatMul.GGML_QUANT_Q8_0, q8Op.getIArgument(0));
            assertEquals(128L, q8Op.getIArgument(1));
            assertEquals(64L, q8Op.getIArgument(2));
            sd.close();
        } finally {
            if (prev == null) {
                System.clearProperty(MtpDraftLmHeadQuantizer.Q8_TARGET_SYS_PROP);
            } else {
                System.setProperty(MtpDraftLmHeadQuantizer.Q8_TARGET_SYS_PROP, prev);
            }
        }

        // Constrained JSON draft verification (Strata PR #12378)
        String[] vocab = {"{", "\"a\"", ":", "1", "}", "BAD"};
        Map<String, Integer> vocabMap = new HashMap<>();
        for (int i = 0; i < vocab.length; i++) {
            vocabMap.put(vocab[i], i);
        }
        Tokenizer stubTokenizer = new Tokenizer() {
            @Override public Encoding encode(String text, boolean addSpecialTokens) {
                return Encoding.builder().ids(new int[0]).tokens(new String[0]).attentionMask(new int[0]).build();
            }
            @Override public List<Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens) {
                List<Encoding> out = new ArrayList<>(texts.size());
                for (String t : texts) out.add(encode(t, addSpecialTokens));
                return out;
            }
            @Override public String decode(int[] tokenIds, boolean skipSpecialTokens) {
                StringBuilder sb = new StringBuilder();
                for (int id : tokenIds) sb.append(vocab[id]);
                return sb.toString();
            }
            @Override public List<String> decodeBatch(List<int[]> idsBatch, boolean skipSpecialTokens) {
                List<String> out = new ArrayList<>(idsBatch.size());
                for (int[] ids : idsBatch) out.add(decode(ids, skipSpecialTokens));
                return out;
            }
            @Override public int getVocabSize() { return vocab.length; }
            @Override public Integer getTokenId(String token) { return vocabMap.get(token); }
            @Override public String getToken(int tokenId) { return vocab[tokenId]; }
            @Override public Map<String, Integer> getVocab() { return Collections.unmodifiableMap(vocabMap); }
            @Override public int getBosTokenId() { return -1; }
            @Override public int getEosTokenId() { return -1; }
            @Override public int getPadTokenId() { return -1; }
            @Override public int getUnkTokenId() { return -1; }
            @Override public boolean isValid() { return true; }
            @Override public void close() {}
        };

        INDArray logits = Nd4j.create(DataType.FLOAT, 1, 4, vocab.length);
        logits.putScalar(new long[]{0, 0, 0}, 10.0f);
        logits.putScalar(new long[]{0, 1, 1}, 10.0f);
        logits.putScalar(new long[]{0, 2, 5}, 12.0f);
        logits.putScalar(new long[]{0, 2, 2}, 9.0f);
        logits.putScalar(new long[]{0, 3, 3}, 10.0f);

        ConstraintMasker masker = new ConstraintMasker(new JsonObjectConstraint(), vocab.length);
        SamplingConfig sampling = SamplingConfig.builder()
                .temperature(0.0)
                .constraintConfig(ConstraintConfig.jsonObject())
                .build();
        List<Integer> generated = new ArrayList<>();
        // Row 0 checks drafts[0]=0 ("{"), Row 1 checks drafts[1]=1 ("\"a\""), Row 2 masks illegal drafts[2]=5 ("BAD") -> ":" (2)
        int[] drafts = {0, 1, 5};

        GenerationPipeline.ConstrainedSpecVerifyResult res = GenerationPipeline.verifyConstrainedDraftWindow(
                logits, drafts, drafts.length, 8, sampling, generated, new Random(0),
                masker, stubTokenizer, Set.of(), () -> false);

        assertEquals(List.of(0, 1, 2), res.emittedTokens);
        assertEquals(2, res.draftAccepted);
        assertFalse(res.stopped);
        assertEquals("{\"a\":", masker.getEmittedText());
        logits.close();
    }

    @Test
    public void testMoeTopkSigmoidSingleWarpParity() {
        int numExperts = 64;
        int topK = 8;
        Random rng = new Random(12607L);
        float[] row0 = new float[numExperts];
        float[] row1 = new float[numExperts];
        float[] biasArr = new float[numExperts];
        for (int e = 0; e < numExperts; e++) {
            row0[e] = (float) rng.nextGaussian();
            row1[e] = (float) rng.nextGaussian();
            biasArr[e] = (float) (rng.nextGaussian() * 0.2);
        }
        float[] twoRows = new float[2 * numExperts];
        System.arraycopy(row0, 0, twoRows, 0, numExperts);
        System.arraycopy(row1, 0, twoRows, numExperts, numExperts);

        INDArray m1Logits = Nd4j.create(row0, new long[]{1, numExperts}, 'c');
        INDArray m2Logits = Nd4j.create(twoRows, new long[]{2, numExperts}, 'c');
        INDArray bias = Nd4j.create(biasArr, new long[]{numExperts}, 'c');

        try {
            for (int biasMode : new int[]{0, 1, 2}) {
                INDArray[] m1Out = Nd4j.getExecutioner().exec(
                        new MoeTopkSigmoid(m1Logits, bias, topK, true, biasMode, 2.5f, 1e-6f));
                INDArray[] m2Out = Nd4j.getExecutioner().exec(
                        new MoeTopkSigmoid(m2Logits, bias, topK, true, biasMode, 2.5f, 1e-6f));
                try {
                    float[] m1Scores = m1Out[0].toFloatVector();
                    int[] m1Idx = m1Out[1].toIntVector();
                    float[] m2Scores = m2Out[0].get(NDArrayIndex.point(0), NDArrayIndex.all()).toFloatVector();
                    int[] m2Idx = m2Out[1].get(NDArrayIndex.point(0), NDArrayIndex.all()).toIntVector();
                    assertArrayEquals(m2Idx, m1Idx, "Single-warp M=1 expert indices mismatch for biasMode=" + biasMode);
                    assertArrayEquals(m2Scores, m1Scores, 1e-5f, "Single-warp M=1 scores mismatch for biasMode=" + biasMode);
                } finally {
                    for (INDArray a : m1Out) if (a != null && !a.wasClosed()) a.close();
                    for (INDArray a : m2Out) if (a != null && !a.wasClosed()) a.close();
                }
            }
        } finally {
            m1Logits.close();
            m2Logits.close();
            bias.close();
        }
    }
}
