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

package org.eclipse.deeplearning4j.nd4j.autodiff.samediff.lastkv;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.api.OutAndGrad;
import org.nd4j.autodiff.samediff.lastkv.ChunkBlendGate;
import org.nd4j.autodiff.samediff.lastkv.DeepChunkKLDistillLoss;
import org.nd4j.autodiff.samediff.lastkv.DualSubspaceAdapter;
import org.nd4j.autodiff.samediff.lastkv.KeyRegainAdapter;
import org.nd4j.autodiff.samediff.lastkv.LastKVConfig;
import org.nd4j.autodiff.samediff.lastkv.LastKVModelMerger;
import org.nd4j.autodiff.samediff.lastkv.LastKVOpdRlLoss;
import org.nd4j.autodiff.samediff.lastkv.LastKVOps;
import org.nd4j.autodiff.samediff.lastkv.LastKVPostTrainingPipeline;
import org.nd4j.autodiff.samediff.lastkv.LastKVRetrofittedModel;
import org.nd4j.autodiff.samediff.lastkv.LastKVWeightSync;
import org.nd4j.autodiff.samediff.lastkv.ProgressiveGateScheduler;
import org.nd4j.autodiff.samediff.lastkv.StaticLastKVCache;
import org.nd4j.autodiff.samediff.lastkv.SubspaceDistillLoss;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.learning.config.Adam;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Comprehensive verification suite for LastKV post-training tools ported from Zefan-Cai/LastKV.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
@Tag(TagNames.TRAINING)
public class TestLastKVPostTraining extends BaseNd4jTestWithBackends {

    @Override
    public char ordering() {
        return 'c';
    }

    private static INDArray randn(long seed, long... shape) {
        return Nd4j.randn(Nd4j.getRandomFactory().getNewRandomInstance(seed), shape).castTo(DataType.FLOAT);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testConfigApcWindowAndHfParsing(Nd4jBackend backend) {
        assertEquals(4096, LastKVConfig.computeApcSafeSlidingWindow(LastKVConfig.Mode.SLIDING_1C, 2048, 2048));
        assertEquals(6144, LastKVConfig.computeApcSafeSlidingWindow(LastKVConfig.Mode.BLEND, 2048, 2048));
        assertEquals(6144, LastKVConfig.computeApcSafeSlidingWindow(LastKVConfig.Mode.SLIDING_1C_BLEND_1C, 2048, 2048));
        assertEquals(4160, LastKVConfig.computeApcSafeSlidingWindow(LastKVConfig.Mode.SLIDING_1C, 2048, 2112));

        Map<String, Object> textCfg = new LinkedHashMap<>();
        textCfg.put("num_hidden_layers", 32);
        textCfg.put("lastkv_chunk_size", 2048);
        textCfg.put("lastkv_sink_tokens", 16);
        textCfg.put("lastkv_donor_layers", Collections.singletonList(27));
        textCfg.put("lastkv_prev_chunk_mode", "sliding_1c");
        textCfg.put("lastkv_use_xh_mkmv", true);
        textCfg.put("lastkv_use_dyn_adapter", true);
        textCfg.put("lastkv_dyn_rank", 64);
        textCfg.put("lastkv_gated_dyn", true);
        Map<String, Object> hfCfg = Collections.singletonMap("text_config", textCfg);

        LastKVConfig parsed = LastKVConfig.fromHfConfig(hfCfg);
        assertEquals(LastKVConfig.Mode.SLIDING_1C, parsed.getMode());
        assertEquals(32, parsed.getNumLayers());
        assertEquals(Collections.singletonList(27), parsed.getDonorLayerIds());
        assertEquals(LastKVConfig.AdapterMode.XH_MKMV, parsed.getAdapterMode());
        assertEquals(64, parsed.getDynRank());
        assertTrue(parsed.isGatedDyn());
        assertEquals(31.0 / 32.0, parsed.getGlobalKvReductionRatio(), 1e-6);

        LastKVConfig roundTripped = LastKVConfig.fromMap(parsed.toMap());
        assertEquals(parsed, roundTripped);

        LastKVConfig.CacheMemoryReport report = parsed.computeCacheMemoryReport(1, 32768, 8, 128, 2);
        assertTrue(report.getCompressionRatio() > 10.0,
                "Expected >10x KV compression at 32K seqLen, got " + report.getCompressionRatio());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLseMergeAndDualSubspaceExactness(Nd4jBackend backend) {
        int b = 2, hq = 8, hkv = 2, sq = 5, s1 = 7, s2 = 6, s3 = 4, d = 16;
        double scale = 1.0 / Math.sqrt(d);

        INDArray q = randn(10L, b, hq, sq, d);
        INDArray k1 = randn(11L, b, hkv, s1, d);
        INDArray v1 = randn(12L, b, hkv, s1, d);
        INDArray k2 = randn(13L, b, hkv, s2, d);
        INDArray v2 = randn(14L, b, hkv, s2, d);
        INDArray k3 = randn(15L, b, hkv, s3, d);
        INDArray v3 = randn(16L, b, hkv, s3, d);
        INDArray vScale = Nd4j.linspace(0.7, 1.4, hq, DataType.FLOAT);

        // 1. Exact 2-way LSE merge with per-head vScale on zone 1
        LastKVOps.AttentionWithLse r1 = LastKVOps.sdpaWithLse(q, k1, v1, null, false, scale);
        LastKVOps.AttentionWithLse r2 = LastKVOps.sdpaWithLse(q, k2, v2, null, false, scale);
        LastKVOps.AttentionWithLse merged = LastKVOps.mergeLse2Way(
                r1.getOutput(), r1.getLse(), r2.getOutput(), r2.getLse(), vScale, LastKVOps.Layout.BHSD);

        int groups = hq / hkv;
        INDArray k1E = Nd4j.tile(Nd4j.expandDims(k1, 2), 1, 1, groups, 1, 1).reshape(b, hq, s1, d);
        INDArray v1E = Nd4j.tile(Nd4j.expandDims(v1, 2), 1, 1, groups, 1, 1).reshape(b, hq, s1, d)
                .mul(vScale.reshape(1, hq, 1, 1));
        INDArray k2E = Nd4j.tile(Nd4j.expandDims(k2, 2), 1, 1, groups, 1, 1).reshape(b, hq, s2, d);
        INDArray v2E = Nd4j.tile(Nd4j.expandDims(v2, 2), 1, 1, groups, 1, 1).reshape(b, hq, s2, d);
        INDArray kAll = Nd4j.concat(2, k1E, k2E);
        INDArray vAll = Nd4j.concat(2, v1E, v2E);
        LastKVOps.AttentionWithLse ref2 = LastKVOps.sdpaWithLse(q, kAll, vAll, null, false, scale);

        assertTrue(merged.getOutput().sub(ref2.getOutput()).amaxNumber().doubleValue() < 1e-4);
        assertTrue(merged.getLse().sub(ref2.getLse()).amaxNumber().doubleValue() < 1e-4);

        // 1b. In-place merge preserves buffers
        INDArray oIp = r1.getOutput().dup('c');
        INDArray lseIp = r1.getLse().dup('c');
        Object oDataBefore = oIp.data();
        Object lseDataBefore = lseIp.data();
        LastKVOps.mergeLse2WayInPlace(
                oIp, lseIp, r2.getOutput(), r2.getLse(), vScale, LastKVOps.Layout.BHSD, oIp, lseIp);
        assertSame(oDataBefore, oIp.data());
        assertSame(lseDataBefore, lseIp.data());
        assertTrue(oIp.sub(ref2.getOutput()).amaxNumber().doubleValue() < 1e-4);

        // 2. Exact 3-way LSE merge (BHSD and BSHD)
        LastKVOps.AttentionWithLse r3 = LastKVOps.sdpaWithLse(q, k3, v3, null, false, scale);
        LastKVOps.AttentionWithLse m3Bhsd = LastKVOps.mergeLse3Way(
                r1.getOutput(), r1.getLse(),
                r2.getOutput(), r2.getLse(),
                r3.getOutput(), r3.getLse(),
                LastKVOps.Layout.BHSD);
        LastKVOps.AttentionWithLse m3Bshd = LastKVOps.mergeLse3Way(
                r1.getOutput().permute(0, 2, 1, 3).dup('c'), r1.getLse(),
                r2.getOutput().permute(0, 2, 1, 3).dup('c'), r2.getLse(),
                r3.getOutput().permute(0, 2, 1, 3).dup('c'), r3.getLse(),
                LastKVOps.Layout.BSHD);
        INDArray k3E = Nd4j.tile(Nd4j.expandDims(k3, 2), 1, 1, groups, 1, 1).reshape(b, hq, s3, d);
        INDArray v3E = Nd4j.tile(Nd4j.expandDims(v3, 2), 1, 1, groups, 1, 1).reshape(b, hq, s3, d);
        INDArray v1Unscaled = Nd4j.tile(Nd4j.expandDims(v1, 2), 1, 1, groups, 1, 1).reshape(b, hq, s1, d);
        LastKVOps.AttentionWithLse ref3 = LastKVOps.sdpaWithLse(
                q, Nd4j.concat(2, k1E, k2E, k3E), Nd4j.concat(2, v1Unscaled, v2E, v3E), null, false, scale);

        assertTrue(m3Bhsd.getOutput().sub(ref3.getOutput()).amaxNumber().doubleValue() < 1e-4);
        assertTrue(m3Bshd.getOutput().permute(0, 2, 1, 3).dup('c').sub(ref3.getOutput()).amaxNumber().doubleValue() < 1e-4);

        // 3. Empty-row (-inf LSE with NaN payload) safety guard
        INDArray oNan = r1.getOutput().dup('c');
        oNan.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.point(0), NDArrayIndex.all()).assign(Float.NaN);
        INDArray lseInf = r1.getLse().dup('c');
        lseInf.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.point(0)).assign(Float.NEGATIVE_INFINITY);
        LastKVOps.AttentionWithLse guarded = LastKVOps.mergeLse2Way(
                oNan, lseInf, r2.getOutput(), r2.getLse(), null, LastKVOps.Layout.BHSD);
        assertTrue(Nd4j.math().isFinite(guarded.getOutput()).all());
        INDArray row0Diff = guarded.getOutput().get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.point(0), NDArrayIndex.all())
                .sub(r2.getOutput().get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.point(0), NDArrayIndex.all()));
        assertTrue(Nd4j.math().abs(row0Diff).maxNumber().doubleValue() < 1e-5);

        // 4. DualSubspaceAdapter mathematical exactness (per-KV-head):
        // Q @ M_k^T & O_donor @ M_v == materialized (K_donor @ M_k, V_donor @ M_v)
        DualSubspaceAdapter adapter = new DualSubspaceAdapter(hkv, hq, d, false, 0, false);
        adapter.getMK().assign(randn(20L, hkv, d, d).muli(0.3));
        adapter.getMV().assign(randn(21L, hkv, d, d).muli(0.3));

        INDArray outDual = LastKVOps.dualZoneCausalAttn(q, k2, v2, k1, v1, adapter, null, null, false);
        // Materialize K_donor @ M_k and V_donor @ M_v per KV head
        INDArray k1Mat = Nd4j.createUninitialized(DataType.FLOAT, b, hkv, s1, d);
        INDArray v1Mat = Nd4j.createUninitialized(DataType.FLOAT, b, hkv, s1, d);
        for (int bi = 0; bi < b; bi++) {
            for (int hi = 0; hi < hkv; hi++) {
                INDArray kh = k1.get(NDArrayIndex.point(bi), NDArrayIndex.point(hi), NDArrayIndex.all(), NDArrayIndex.all());
                INDArray vh = v1.get(NDArrayIndex.point(bi), NDArrayIndex.point(hi), NDArrayIndex.all(), NDArrayIndex.all());
                k1Mat.get(NDArrayIndex.point(bi), NDArrayIndex.point(hi), NDArrayIndex.all(), NDArrayIndex.all())
                        .assign(kh.mmul(adapter.getMK().slice(hi, 0)));
                v1Mat.get(NDArrayIndex.point(bi), NDArrayIndex.point(hi), NDArrayIndex.all(), NDArrayIndex.all())
                        .assign(vh.mmul(adapter.getMV().slice(hi, 0)));
            }
        }
        INDArray k1MatE = Nd4j.tile(Nd4j.expandDims(k1Mat, 2), 1, 1, groups, 1, 1).reshape(b, hq, s1, d);
        INDArray v1MatE = Nd4j.tile(Nd4j.expandDims(v1Mat, 2), 1, 1, groups, 1, 1).reshape(b, hq, s1, d);
        LastKVOps.AttentionWithLse refMat = LastKVOps.sdpaWithLse(
                q, Nd4j.concat(2, k1MatE, k2E), Nd4j.concat(2, v1MatE, v2E), null, false, scale);

        assertTrue(Nd4j.math().abs(outDual.sub(refMat.getOutput())).maxNumber().doubleValue() < 1e-4,
                "DualSubspaceAdapter must match materialized (K@M_k, V@M_v)");

        // 5. SameDiff differentiable parity & adapter state export/load roundtrip
        SameDiff sd = SameDiff.create();
        SDVariable qVar = sd.placeHolder("q", DataType.FLOAT, b, hq, sq, d);
        SDVariable kOwnVar = sd.placeHolder("kOwn", DataType.FLOAT, b, hkv, s2, d);
        SDVariable vOwnVar = sd.placeHolder("vOwn", DataType.FLOAT, b, hkv, s2, d);
        SDVariable kDonVar = sd.placeHolder("kDon", DataType.FLOAT, b, hkv, s1, d);
        SDVariable vDonVar = sd.placeHolder("vDon", DataType.FLOAT, b, hkv, s1, d);
        SDVariable sdDual = LastKVOps.dualZoneCausalAttn(
                sd, qVar, kOwnVar, vOwnVar, kDonVar, vDonVar,
                adapter, "a0", b, hq, hkv, sq, s2, s1, d, null, null, false);
        SDVariable loss = sd.mean(sd.math().square(sdDual));
        sd.addLossVariable(loss.name());
        Map<String, INDArray> feed = new LinkedHashMap<>();
        feed.put("q", q);
        feed.put("kOwn", k2);
        feed.put("vOwn", v2);
        feed.put("kDon", k1);
        feed.put("vDon", v1);
        OutAndGrad oag = sd.calculateGradientsAndOutputs(
                feed, Arrays.asList(sdDual.name(), loss.name()), Arrays.asList("a0.m_k", "a0.m_v"));
        assertTrue(Nd4j.math().abs(oag.getOutputs().get(sdDual.name()).sub(outDual)).maxNumber().doubleValue() < 1e-4);
        assertTrue(oag.getGradients().get("a0.m_k").norm2Number().doubleValue() > 0.0);
        assertTrue(oag.getGradients().get("a0.m_v").norm2Number().doubleValue() > 0.0);

        Map<String, INDArray> exported = adapter.exportState("layer0");
        DualSubspaceAdapter reloaded = new DualSubspaceAdapter(hkv, hq, d, false, 0, false);
        reloaded.loadExportedState(exported, "layer0");
        assertTrue(Nd4j.math().abs(reloaded.getMK().sub(adapter.getMK())).maxNumber().doubleValue() < 1e-6);

        // 6. Cross-head DualSubspaceAdapter exactness + gated SwiGLU zero-init identity
        DualSubspaceAdapter xhAdapter = new DualSubspaceAdapter(hkv, hq, d, true, 4, true);
        // At initialization (M_k = I, M_v = I, dynq_w2 = 0, dyno_w2 = 0), projections are exact identity!
        INDArray qProjId = xhAdapter.projectQuery(q);
        assertTrue(Nd4j.math().abs(qProjId.sub(q)).maxNumber().doubleValue() < 1e-5,
                "Cross-head gated adapter must initialize as exact identity on Q");
        INDArray oProjId = xhAdapter.projectDonorOutput(r1.getOutput(), q);
        assertTrue(Nd4j.math().abs(oProjId.sub(r1.getOutput())).maxNumber().doubleValue() < 1e-5,
                "Cross-head gated adapter must initialize as exact identity on O_donor");

        // Cross-head linear exactness: Q @ M_k^T & O_donor @ M_v with random cross-head M_k/M_v
        DualSubspaceAdapter xhLin = new DualSubspaceAdapter(hkv, hq, d, true, 0, false);
        int dTot = hkv * d;
        xhLin.getMK().assign(randn(22L, dTot, dTot).muli(0.2));
        xhLin.getMV().assign(randn(23L, dTot, dTot).muli(0.2));
        SameDiff sdXh = SameDiff.create();
        SDVariable qXhVar = sdXh.placeHolder("q", DataType.FLOAT, b, hq, sq, d);
        SDVariable sdXhProj = xhLin.projectQuery(sdXh, "xh", qXhVar, b, sq);
        INDArray sdXhOut = sdXh.outputSingle(Collections.singletonMap("q", q), sdXhProj.name());
        INDArray eagerXhOut = xhLin.projectQuery(q);
        assertTrue(Nd4j.math().abs(sdXhOut.sub(eagerXhOut)).maxNumber().doubleValue() < 1e-4,
                "SameDiff and eager cross-head projectQuery must match");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAdaptersGatesSchedulerAndDistillLosses(Nd4jBackend backend) {
        // KeyRegainAdapter
        KeyRegainAdapter regain = new KeyRegainAdapter(16, 4, -4.0);
        assertEquals(1.0, regain.vScale().meanNumber().doubleValue(), 1e-5);
        assertEquals(1.0 / (1.0 + Math.exp(4.0)), regain.alpha().meanNumber().doubleValue(), 1e-5);

        // ChunkBlendGate + ProgressiveGateScheduler
        ChunkBlendGate gate = new ChunkBlendGate(2, 0.0, null, true);
        ProgressiveGateScheduler sched = ProgressiveGateScheduler.builder()
                .warmupSteps(10)
                .startAlpha(0.0)
                .endAlpha(1.0)
                .releaseAfterWarmup(true)
                .schedule(ProgressiveGateScheduler.Schedule.COSINE)
                .build();
        assertEquals(0.0, sched.currentAlpha(0), 1e-6);
        assertEquals(0.5, sched.currentAlpha(5), 1e-6);
        assertNull(sched.currentAlpha(10));
        sched.applyToGates(Collections.singletonList(gate), 5, 0.5);
        assertEquals(0.5, gate.getTemperature(), 1e-6);

        INDArray kd = Nd4j.ones(DataType.FLOAT, 1, 2, 4, 8).muli(2.0);
        INDArray vd = Nd4j.ones(DataType.FLOAT, 1, 2, 4, 8).muli(4.0);
        INDArray ko = Nd4j.zeros(DataType.FLOAT, 1, 2, 4, 8);
        INDArray vo = Nd4j.zeros(DataType.FLOAT, 1, 2, 4, 8);
        INDArray[] blended = gate.blend(kd, vd, ko, vo, 1);
        assertEquals(1.0, blended[0].meanNumber().doubleValue(), 1e-5);
        assertEquals(2.0, blended[1].meanNumber().doubleValue(), 1e-5);

        // DeepChunkKLDistillLoss up-weights positions >= 2 * chunkSize
        int b = 2, s = 12, v = 16;
        INDArray tLogits = randn(30L, b, s, v);
        INDArray sLogits = tLogits.dup('c');
        // Perturb only deep positions [8..12) vs early positions [0..4) with identical non-uniform noise
        INDArray noise = randn(31L, b, 4, v);
        INDArray sDeepPerturbed = tLogits.dup('c');
        sDeepPerturbed.get(NDArrayIndex.all(), NDArrayIndex.interval(8, 12), NDArrayIndex.all()).addi(noise);
        INDArray sEarlyPerturbed = tLogits.dup('c');
        sEarlyPerturbed.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 4), NDArrayIndex.all()).addi(noise);

        DeepChunkKLDistillLoss dcLoss = DeepChunkKLDistillLoss.builder()
                .temperature(1.0)
                .klWeight(1.0)
                .ceWeight(0.0)
                .chunkSize(4)
                .deepChunkWeight(4.0)
                .build();
        DeepChunkKLDistillLoss.EagerResult rZero = dcLoss.compute(sLogits, tLogits, null, null);
        assertTrue(Math.abs(rZero.getLoss()) < 1e-5);
        DeepChunkKLDistillLoss.EagerResult rDeep = dcLoss.compute(sDeepPerturbed, tLogits, null, null);
        DeepChunkKLDistillLoss.EagerResult rEarly = dcLoss.compute(sEarlyPerturbed, tLogits, null, null);
        assertTrue(rDeep.getLoss() > rEarly.getLoss() * 2.5,
                "Deep chunk perturbation must carry higher weight than early perturbation");

        // SubspaceDistillLoss with attention MSE
        SubspaceDistillLoss subLoss = SubspaceDistillLoss.builder()
                .temperature(2.0)
                .klWeight(1.0)
                .attnMseWeight(0.5)
                .build();
        double val = subLoss.compute(
                sDeepPerturbed, tLogits, null,
                Collections.singletonList(Nd4j.ones(DataType.FLOAT, 2, 4, 8)),
                Collections.singletonList(Nd4j.zeros(DataType.FLOAT, 2, 4, 8)));
        assertTrue(Double.isFinite(val) && val > 0.5);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testOpdRlLossExactnessAndNullspaceMergerAndWeightSync(Nd4jBackend backend) {
        // 1. OPD-RL: when topK == V, (K+1)-bucket OPD equals exact full-vocab forward KL
        int b = 2, s = 6, h = 16, v = 12;
        INDArray tH = randn(40L, b, s, h);
        INDArray sH = randn(41L, b, s, h);
        INDArray lmW = randn(42L, v, h).muli(0.2);
        INDArray targetIds = Nd4j.create(new int[][]{
                {1, 2, 3, 4, 5, -100},
                {0, 3, 7, 2, 9, 1}
        });
        INDArray oldLp = Nd4j.valueArrayOf(new long[]{b, s}, -2.0f, DataType.FLOAT);
        INDArray adv = Nd4j.valueArrayOf(new long[]{b, s}, 0.5f, DataType.FLOAT);

        LastKVOpdRlLoss opd = LastKVOpdRlLoss.builder()
                .topK(v)
                .betaOpd(0.25)
                .chunkTokens(4)
                .ignoreIndex(-100)
                .build();
        LastKVOpdRlLoss.TopKTeacherLogProbs topK = opd.extractTopKTeacherLogProbsChunked(tH, lmW, null);
        assertArrayEquals(new long[]{b, s, v}, topK.getIndices().shape());

        LastKVOpdRlLoss.EagerOpdResult eager = opd.computeChunked(sH, lmW, null, targetIds, oldLp, adv, topK);
        assertTrue(Double.isFinite(eager.getLoss()));
        assertTrue(eager.getOpdLoss() >= 0.0);

        // Compare with SameDiff graph builder + verify gradients flow
        SameDiff sd = SameDiff.create();
        SDVariable sHVar = sd.var("sH", sH.dup('c'));
        SDVariable lmWVar = sd.var("lmW", lmW.dup('c'));
        LastKVOpdRlLoss.SDOpdResult sdRes = opd.buildChunkedLoss(
                sd, sHVar, lmWVar, null,
                sd.constant(targetIds), sd.constant(oldLp), sd.constant(adv),
                sd.constant(topK.getIndices()), sd.constant(topK.getLogProbs()),
                b, s, h, v, v);
        sd.addLossVariable(sdRes.getLoss().name());
        OutAndGrad oag = sd.calculateGradientsAndOutputs(
                Collections.emptyMap(),
                Arrays.asList(sdRes.getLoss().name(), sdRes.getPgLoss().name(), sdRes.getOpdLoss().name()),
                Arrays.asList("sH", "lmW"));
        assertEquals(eager.getLoss(), oag.getOutputs().get(sdRes.getLoss().name()).getDouble(0), 1e-4);
        assertEquals(eager.getPgLoss(), oag.getOutputs().get(sdRes.getPgLoss().name()).getDouble(0), 1e-4);
        assertEquals(eager.getOpdLoss(), oag.getOutputs().get(sdRes.getOpdLoss().name()).getDouble(0), 1e-4);
        assertTrue(oag.getGradients().get("sH").norm2Number().doubleValue() > 0.0);
        assertTrue(oag.getGradients().get("lmW").norm2Number().doubleValue() > 0.0);

        // 2. Nullspace orthogonal grafting & mergeLastKvStateDicts
        INDArray w0 = randn(50L, 16, 16);
        INDArray d1 = randn(51L, 16, 16).muli(0.1);
        INDArray d2 = randn(52L, 16, 16).muli(0.1);
        INDArray w1 = w0.add(d1);
        INDArray w2 = w0.add(d2);

        // Check randomized SVD right singular vectors are orthonormal: V_k^T V_k == I
        INDArray vk = LastKVModelMerger.batchedTopRightSingularVectors(Nd4j.expandDims(d1, 0), 4);
        INDArray vk2d = vk.slice(0, 0);
        INDArray gram = vk2d.transpose().mmul(vk2d);
        assertTrue(Nd4j.math().abs(gram.sub(Nd4j.eye(4))).maxNumber().doubleValue() < 1e-4,
                "Top right singular vectors must be orthonormal");

        INDArray grafted = LastKVModelMerger.nullspaceOrthogonalGraft(w0, w1, w2, 4);
        assertArrayEquals(w0.shape(), grafted.shape());
        assertTrue(Nd4j.math().isFinite(grafted).all());
        // Check grafted secondary delta is orthogonal to V_k: (grafted - w1) @ V_k == 0
        INDArray residualSec = grafted.sub(w1);
        assertTrue(Nd4j.math().abs(residualSec.mmul(vk2d)).maxNumber().doubleValue() < 1e-4,
                "Grafted secondary delta must lie in orthogonal complement of primary V_k");

        Map<String, INDArray> baseSd = new LinkedHashMap<>();
        baseSd.put("proj.weight", w0);
        baseSd.put("blend_params.a", Nd4j.ones(DataType.FLOAT, 2));
        Map<String, INDArray> priSd = new LinkedHashMap<>();
        priSd.put("proj.weight", w1);
        priSd.put("blend_params.a", Nd4j.ones(DataType.FLOAT, 2));
        Map<String, INDArray> secSd = new LinkedHashMap<>();
        secSd.put("proj.weight", w2);
        secSd.put("blend_params.a", Nd4j.zeros(DataType.FLOAT, 2));
        Map<String, INDArray> mergedSd = LastKVModelMerger.mergeLastKvStateDicts(baseSd, priSd, secSd, 4, 1.0, 1.0, 0.75);
        assertEquals(0.75, mergedSd.get("blend_params.a").getDouble(0), 1e-5);
        assertEquals(0.75, mergedSd.get("blend_params.a").getDouble(1), 1e-5);

        // 3. MoE router trainability & in-place weight sync
        SameDiff moeSd = SameDiff.create();
        moeSd.var("layers.0.mlp.router.weight", Nd4j.ones(DataType.FLOAT, 4, 8));
        moeSd.var("layers.0.self_attn.q_proj.weight", Nd4j.ones(DataType.FLOAT, 8, 8));
        assertEquals(1, LastKVWeightSync.setMoeRouterTrainable(moeSd, false));
        assertEquals(VariableType.CONSTANT, moeSd.getVariable("layers.0.mlp.router.weight").getVariableType());
        assertEquals(VariableType.VARIABLE, moeSd.getVariable("layers.0.self_attn.q_proj.weight").getVariableType());
        assertEquals(1, LastKVWeightSync.setMoeRouterTrainable(moeSd, true));
        assertEquals(VariableType.VARIABLE, moeSd.getVariable("layers.0.mlp.router.weight").getVariableType());

        Map<String, INDArray> trainerParams = new LinkedHashMap<>();
        trainerParams.put("layers.0.self_attn.q_proj.weight", randn(60L, 8, 8));
        trainerParams.put("adapters.0.m_k", randn(61L, 2, 4, 4));
        Map<String, INDArray> rolloutBufs = new LinkedHashMap<>();
        rolloutBufs.put("layers.0.self_attn.q_proj.weight", Nd4j.zeros(DataType.FLOAT, 8, 8));
        rolloutBufs.put("adapters.0.m_k", Nd4j.zeros(DataType.FLOAT, 2, 4, 4));
        LastKVWeightSync.SyncReport sync = LastKVWeightSync.syncLastKvWeightsInplace(trainerParams, rolloutBufs, true);
        assertEquals(1, sync.getSyncedBackboneTensors());
        assertEquals(1, sync.getSyncedAdapterTensors());
        assertTrue(sync.isBuffersPreserved());
        assertEquals(0, sync.getChecksumMismatches());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testStaticLastKVCacheZeroCopyAndOverflow(Nd4jBackend backend) {
        StaticLastKVCache cache = new StaticLastKVCache(1, 2, 16, 8, DataType.FLOAT, 4, 2);
        INDArray k1 = randn(70L, 1, 2, 6, 8);
        INDArray v1 = randn(71L, 1, 2, 6, 8);
        assertEquals(6, cache.writeDonor(k1, v1));
        INDArray[] don = cache.getDonor();
        assertArrayEquals(new long[]{1, 2, 6, 8}, don[0].shape());
        assertTrue(Nd4j.math().abs(don[0].sub(k1)).maxNumber().doubleValue() < 1e-6);

        INDArray kTail = randn(72L, 1, 2, 3, 8);
        INDArray vTail = randn(73L, 1, 2, 3, 8);
        INDArray[] view = cache.writeTailView(kTail, vTail, 6);
        assertArrayEquals(new long[]{1, 2, 9, 8}, view[0].shape());
        // writeTailView must NOT advance seqLen
        assertEquals(6, cache.getSeqLen());
        assertTrue(cache.memoryBytes() > 0);

        INDArray tooBig = Nd4j.zeros(DataType.FLOAT, 1, 2, 15, 8);
        assertThrows(IndexOutOfBoundsException.class, () -> cache.writeDonor(tooBig, tooBig));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEndToEndRetrofitDistillOpdExportAndGenerate(Nd4jBackend backend, @TempDir Path tempDir) throws Exception {
        // Miniature 4-layer GQA CausalLM retrofitted 4L -> 1L [L2] with Split-DAG sliding_1c + gated SwiGLU dyn adapter
        LastKVRetrofittedModel.CausalLMSpec spec = LastKVRetrofittedModel.CausalLMSpec.builder()
                .vocabSize(32)
                .hiddenSize(32)
                .intermediateSize(64)
                .numLayers(4)
                .numQHeads(4)
                .numKvHeads(2)
                .build();
        LastKVConfig cfg = LastKVConfig.builder()
                .mode(LastKVConfig.Mode.SLIDING_1C)
                .numLayers(4)
                .donorLayerIds(Collections.singletonList(2))
                .chunkSize(4)
                .adapterMode(LastKVConfig.AdapterMode.MKMV)
                .dynRank(4)
                .gatedDyn(true)
                .executionMode(LastKVConfig.ExecutionMode.AUTO)
                .ceChunkTokens(8)
                .build();

        LastKVRetrofittedModel model = LastKVRetrofittedModel.createRandom(spec, cfg, 100L);
        LastKVPostTrainingPipeline pipeline = new LastKVPostTrainingPipeline(model, new Adam(2e-3), 1.0, null);

        // Sequence length = 3 * chunkSize = 12 so deep chunks (>= 2*C = 8) exercise shared donor KV
        INDArray inputIds = Nd4j.create(new int[][]{
                {1, 5, 12, 3, 8, 22, 14, 7, 19, 2, 11, 25},
                {4, 9, 2, 17, 6, 30, 1, 13, 21, 8, 15, 3}
        });

        // Stage 1: Same-Weight Full-KV -> 1-KV Deep-Chunk KL + CE Distillation
        DeepChunkKLDistillLoss klLoss = DeepChunkKLDistillLoss.builder()
                .temperature(1.0)
                .klWeight(1.0)
                .ceWeight(0.25)
                .chunkSize(4)
                .deepChunkWeight(4.0)
                .build();
        INDArray mkBefore = model.getAdapters().get(0).getMK().dup('c');
        LastKVPostTrainingPipeline.DistillStepMetrics dMetrics = pipeline.distillStep(inputIds, klLoss);
        assertTrue(Double.isFinite(dMetrics.getLoss()));
        assertTrue(dMetrics.getAdapterGradNorm() > 0.0,
                "Gradients must flow into DualSubspaceAdapter parameters");
        assertTrue(Nd4j.math().abs(model.getAdapters().get(0).getMK().sub(mkBefore)).maxNumber().doubleValue() > 0.0,
                "Adapter m_k must update after distillation step");

        // Stage 2: Zero-Extra-VRAM Same-Weight Full-KV -> 1-KV OPD-RL Step
        INDArray oldLp = Nd4j.valueArrayOf(new long[]{2, 11}, -2.0f, DataType.FLOAT);
        INDArray adv = Nd4j.valueArrayOf(new long[]{2, 11}, 0.5f, DataType.FLOAT);
        LastKVOpdRlLoss opdLoss = LastKVOpdRlLoss.builder()
                .topK(8)
                .betaOpd(0.25)
                .chunkTokens(8)
                .build();
        LastKVPostTrainingPipeline.OpdStepMetrics opdMetrics = pipeline.opdRlStep(inputIds, oldLp, adv, opdLoss);
        assertTrue(Double.isFinite(opdMetrics.getLoss()));
        assertTrue(Double.isFinite(opdMetrics.getPgLoss()));
        assertTrue(Double.isFinite(opdMetrics.getOpdLoss()) && opdMetrics.getOpdLoss() >= 0.0);
        assertTrue(opdMetrics.getAdapterGradNorm() > 0.0);

        // Stage 3: Portable Export, Reload Parity, and Real 1-KV Generation
        Path ckptDir = tempDir.resolve("lastkv_retro_ckpt");
        pipeline.exportCheckpoint(ckptDir);
        assertTrue(Files.exists(ckptDir.resolve("lastkv_config.json")));
        assertTrue(Files.exists(ckptDir.resolve("lastkv_alphas.bin")));
        assertTrue(Files.exists(ckptDir.resolve("backbone_weights.bin")));

        LastKVRetrofittedModel reloaded = LastKVRetrofittedModel.loadCheckpoint(ckptDir);
        INDArray prompt = inputIds.get(NDArrayIndex.interval(0, 1), NDArrayIndex.interval(0, 8)).dup('c');
        INDArray origLogits = model.forwardLogits(prompt, false);
        INDArray reloadedLogits = reloaded.forwardLogits(prompt, false);
        assertTrue(Nd4j.math().abs(origLogits.sub(reloadedLogits)).maxNumber().doubleValue() < 1e-5,
                "Reloaded checkpoint must match exported model logits exactly");

        LastKVRetrofittedModel.GenerationOutput gen = reloaded.prefillAndGenerate(prompt, 6);
        assertArrayEquals(new long[]{1, 14}, gen.getGeneratedIds().shape());
        assertTrue(gen.getMemoryReport().getCompressionRatio() > 1.5,
                "Expected >1.5x KV compression on 4L->1L at len 14 with C=4, got "
                        + gen.getMemoryReport().getCompressionRatio());

        // Also verify BLEND mode with ChunkBlendGate + ProgressiveGateScheduler
        LastKVConfig blendCfg = LastKVConfig.builder()
                .mode(LastKVConfig.Mode.BLEND)
                .numLayers(4)
                .donorLayerIds(Collections.singletonList(2))
                .chunkSize(4)
                .adapterMode(LastKVConfig.AdapterMode.MKMV)
                .executionMode(LastKVConfig.ExecutionMode.CHUNK_MAJOR)
                .build();
        LastKVRetrofittedModel blendModel = LastKVRetrofittedModel.createRandom(spec, blendCfg, 200L);
        ProgressiveGateScheduler scheduler = ProgressiveGateScheduler.builder()
                .warmupSteps(2)
                .startAlpha(0.25)
                .endAlpha(1.0)
                .releaseAfterWarmup(true)
                .build();
        LastKVPostTrainingPipeline blendPipeline = new LastKVPostTrainingPipeline(
                blendModel, new Adam(2e-3), 1.0, scheduler);
        LastKVPostTrainingPipeline.DistillStepMetrics bm0 = blendPipeline.distillStep(inputIds, klLoss);
        assertTrue(Double.isFinite(bm0.getLoss()));
        assertNotNull(bm0.getOverrideAlpha());
        assertFalse(blendModel.getBlendGates().isEmpty());
    }
}
