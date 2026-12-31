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

package org.nd4j.autodiff.samediff.lastkv;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.Getter;
import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.shade.jackson.databind.ObjectMapper;
import org.nd4j.shade.jackson.databind.SerializationFeature;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.Serializable;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Universal SameDiff GQA CausalLM {@code N -> 1L} (or {@code N -> KL}) LastKV Retrofit wrapper
 * for post-training distillation, same-weight OPD-RL, portable checkpoint export/reload, and
 * real 1-KV autoregressive generation.
 *
 * <p>Supports:</p>
 * <ul>
 *   <li><b>Modes</b>: {@link LastKVConfig.Mode#SLIDING_1C}, {@link LastKVConfig.Mode#BLEND}, and
 *       {@link LastKVConfig.Mode#SLIDING_1C_BLEND_1C}.</li>
 *   <li><b>Split-DAG Execution</b>: layers {@code 0 .. max(donorLayerIds)} run chunk-streaming to
 *       populate shared donor KV without future leakage; trailing consumer layers
 *       {@code max(donorLayerIds)+1 .. L-1} run full-sequence Layer-Major under
 *       {@link LastKVConfig.Mode#SLIDING_1C}.</li>
 *   <li><b>Zero-Extra-VRAM Self-Distillation</b>: pass {@code forceFullKv = true} on the exact
 *       same backbone weights to compute Full-KV teacher hidden states/logits.</li>
 *   <li><b>Real 1-KV Generation</b>: {@link #prefillAndGenerate} allocates full-horizon
 *       {@link StaticLastKVCache} strictly on donor layer(s) and bounded {@code <= chunkSize}
 *       local windows on consumer layers.</li>
 * </ul>
 */
public class LastKVRetrofittedModel {

    private static final double RMS_NORM_EPS = 1e-6;
    private static final ObjectMapper JSON = new ObjectMapper()
            .enable(SerializationFeature.INDENT_OUTPUT);

    /**
     * Architecture hyperparameters of the GQA CausalLM backbone.
     */
    @Data
    @Builder
    @NoArgsConstructor
    @AllArgsConstructor
    public static class CausalLMSpec implements Serializable {
        private static final long serialVersionUID = 1L;
        private int vocabSize;
        private int hiddenSize;
        private int intermediateSize;
        private int numLayers;
        private int numQHeads;
        private int numKvHeads;
        @Builder.Default
        private int headDim = 0;
        @Builder.Default
        private double ropeTheta = 10000.0;
        @Builder.Default
        private double rmsNormEps = RMS_NORM_EPS;

        public int resolvedHeadDim() {
            return headDim > 0 ? headDim : (hiddenSize / numQHeads);
        }

        public void validate() {
            Preconditions.checkArgument(vocabSize > 0 && hiddenSize > 0 && intermediateSize > 0,
                    "vocabSize, hiddenSize, and intermediateSize must be positive");
            Preconditions.checkArgument(numLayers > 0 && numQHeads > 0 && numKvHeads > 0,
                    "numLayers, numQHeads, and numKvHeads must be positive");
            Preconditions.checkArgument(numQHeads % numKvHeads == 0,
                    "numQHeads (%s) must be divisible by numKvHeads (%s)", numQHeads, numKvHeads);
            int d = resolvedHeadDim();
            Preconditions.checkArgument(d > 0 && d % 2 == 0,
                    "headDim (%s) must be positive and even for RoPE", d);
        }
    }

    /**
     * Result of {@link #prefillAndGenerate(INDArray, int)}.
     */
    @Getter
    @AllArgsConstructor
    public static final class GenerationOutput {
        private final INDArray generatedIds;
        private final LastKVConfig.CacheMemoryReport memoryReport;
    }

    @Getter
    private final CausalLMSpec modelSpec;
    @Getter
    private final LastKVConfig config;
    @Getter
    private final Map<String, INDArray> backboneParams;
    @Getter
    private final Set<Integer> donorSet;
    @Getter
    private final Map<Integer, Integer> consumerToDonor;
    @Getter
    private final Map<Integer, DualSubspaceAdapter> adapters;
    @Getter
    private final Map<Integer, ChunkBlendGate> blendGates;

    public LastKVRetrofittedModel(
            CausalLMSpec modelSpec,
            LastKVConfig config,
            Map<String, INDArray> backboneParams) {
        this(modelSpec, config, backboneParams, 42L);
    }

    public LastKVRetrofittedModel(
            CausalLMSpec modelSpec,
            LastKVConfig config,
            Map<String, INDArray> backboneParams,
            long adapterSeed) {
        Preconditions.checkNotNull(modelSpec, "modelSpec must not be null");
        Preconditions.checkNotNull(config, "config must not be null");
        Preconditions.checkNotNull(backboneParams, "backboneParams must not be null");
        modelSpec.validate();
        config.setNumLayers(modelSpec.getNumLayers());
        config.validate();

        this.modelSpec = modelSpec;
        this.config = config;
        this.backboneParams = new LinkedHashMap<>(backboneParams);
        this.donorSet = new LinkedHashSet<>(config.getDonorLayerIds());
        this.consumerToDonor = new LinkedHashMap<>();
        this.adapters = new LinkedHashMap<>();
        this.blendGates = new LinkedHashMap<>();

        int headDim = modelSpec.resolvedHeadDim();
        for (int l = 0; l < modelSpec.getNumLayers(); l++) {
            if (donorSet.contains(l)) {
                continue;
            }
            consumerToDonor.put(l, config.getDonorForConsumer(l));
            if (config.usesDualSubspaceAdapter()) {
                adapters.put(l, new DualSubspaceAdapter(
                        modelSpec.getNumKvHeads(),
                        modelSpec.getNumQHeads(),
                        headDim,
                        config.isCrossHeadAdapter(),
                        config.getDynRank(),
                        config.isGatedDyn(),
                        adapterSeed + l * 31L));
            }
            if (config.usesBlendGate()) {
                blendGates.put(l, new ChunkBlendGate(
                        modelSpec.getNumKvHeads(),
                        0.0,
                        config.getBlendRatio(),
                        true));
            }
        }
    }

    /**
     * Create a randomly initialized GQA CausalLM retrofitted with LastKV (useful for unit tests,
     * benchmarks, and smoke runs).
     */
    public static LastKVRetrofittedModel createRandom(
            CausalLMSpec spec, LastKVConfig config, long seed) {
        spec.validate();
        int v = spec.getVocabSize();
        int h = spec.getHiddenSize();
        int inter = spec.getIntermediateSize();
        int hq = spec.getNumQHeads();
        int hkv = spec.getNumKvHeads();
        int d = spec.resolvedHeadDim();
        double scale = 0.05;

        Map<String, INDArray> params = new LinkedHashMap<>();
        long s = seed;
        params.put("embed_tokens.weight", LastKVOps.randnFloat(s++, v, h).muli(scale));
        for (int l = 0; l < spec.getNumLayers(); l++) {
            String p = "layers." + l + ".";
            params.put(p + "input_layernorm.weight", Nd4j.ones(DataType.FLOAT, h));
            params.put(p + "self_attn.q_proj.weight", LastKVOps.randnFloat(s++, (long) hq * d, h).muli(scale));
            params.put(p + "self_attn.k_proj.weight", LastKVOps.randnFloat(s++, (long) hkv * d, h).muli(scale));
            params.put(p + "self_attn.v_proj.weight", LastKVOps.randnFloat(s++, (long) hkv * d, h).muli(scale));
            params.put(p + "self_attn.o_proj.weight", LastKVOps.randnFloat(s++, h, (long) hq * d).muli(scale));
            params.put(p + "post_attention_layernorm.weight", Nd4j.ones(DataType.FLOAT, h));
            params.put(p + "mlp.gate_proj.weight", LastKVOps.randnFloat(s++, inter, h).muli(scale));
            params.put(p + "mlp.up_proj.weight", LastKVOps.randnFloat(s++, inter, h).muli(scale));
            params.put(p + "mlp.down_proj.weight", LastKVOps.randnFloat(s++, h, inter).muli(scale));
        }
        params.put("norm.weight", Nd4j.ones(DataType.FLOAT, h));
        params.put("lm_head.weight", LastKVOps.randnFloat(s++, v, h).muli(scale));
        return new LastKVRetrofittedModel(spec, config, params, seed + 1000L);
    }

    /**
     * Extract backbone parameters from an existing {@link SameDiff} model and retrofit it with LastKV.
     */
    public static LastKVRetrofittedModel fromSameDiff(
            SameDiff baseModel, CausalLMSpec spec, LastKVConfig config) {
        Preconditions.checkNotNull(baseModel, "baseModel must not be null");
        Map<String, INDArray> params = new LinkedHashMap<>();
        for (SDVariable v : baseModel.variables()) {
            if ((v.getVariableType() == VariableType.VARIABLE || v.getVariableType() == VariableType.CONSTANT)
                    && v.getArr() != null) {
                params.put(v.name(), v.getArr());
            }
        }
        return new LastKVRetrofittedModel(spec, config, params);
    }

    public INDArray getLmHeadWeight() {
        return backboneParams.get("lm_head.weight");
    }

    public INDArray getLmHeadBias() {
        return backboneParams.get("lm_head.bias");
    }

    /**
     * Return all live parameter arrays (backbone + adapters + blend gates) keyed by canonical name.
     */
    public Map<String, INDArray> getAllParameters() {
        Map<String, INDArray> all = new LinkedHashMap<>(backboneParams);
        for (Map.Entry<Integer, DualSubspaceAdapter> e : adapters.entrySet()) {
            all.putAll(e.getValue().exportState("adapters." + e.getKey()));
        }
        for (Map.Entry<Integer, ChunkBlendGate> e : blendGates.entrySet()) {
            all.putAll(e.getValue().exportState("blend_gates." + e.getKey()));
        }
        return all;
    }

    /**
     * Return names of trainable parameters (honoring {@link LastKVConfig#isFreezeBackboneMlp()}).
     */
    public List<String> getTrainableParameterNames() {
        List<String> names = new ArrayList<>();
        for (String name : backboneParams.keySet()) {
            if (config.isFreezeBackboneMlp() && name.contains(".mlp.")) {
                continue;
            }
            names.add(name);
        }
        for (Map.Entry<Integer, DualSubspaceAdapter> e : adapters.entrySet()) {
            String prefix = "adapters." + e.getKey();
            names.addAll(e.getValue().exportState(prefix).keySet());
        }
        for (Map.Entry<Integer, ChunkBlendGate> e : blendGates.entrySet()) {
            String prefix = "blend_gates." + e.getKey();
            names.addAll(e.getValue().exportState(prefix).keySet());
        }
        return names;
    }

    /**
     * Apply a map of updated parameters (e.g. from {@link LastKVModelMerger}) in-place.
     */
    public void loadAllParameters(Map<String, INDArray> state) {
        for (Map.Entry<String, INDArray> e : backboneParams.entrySet()) {
            INDArray src = state.get(e.getKey());
            if (src != null) {
                INDArray dst = e.getValue();
                dst.assign(src.dataType() == dst.dataType() ? src : src.castTo(dst.dataType()));
                dst.syncToDevice();
            }
        }
        for (Map.Entry<Integer, DualSubspaceAdapter> e : adapters.entrySet()) {
            e.getValue().loadExportedState(state, "adapters." + e.getKey());
        }
        for (Map.Entry<Integer, ChunkBlendGate> e : blendGates.entrySet()) {
            e.getValue().loadExportedState(state, "blend_gates." + e.getKey());
        }
    }

    /**
     * Compute exact KV-cache memory report for this retrofitted model.
     */
    public LastKVConfig.CacheMemoryReport cacheMemoryReport(int batchSize, int seqLen, DataType dtype) {
        return config.computeCacheMemoryReport(
                batchSize, seqLen, modelSpec.getNumKvHeads(), modelSpec.resolvedHeadDim(), dtype.width());
    }

    // -------------------------------------------------------------------------
    // Differentiable SameDiff forward graph builder (Full-KV & LastKV)
    // -------------------------------------------------------------------------

    /**
     * Register all backbone, adapter, and blend-gate parameters into {@code sd} backed by this
     * model's live arrays (respecting {@code freezeBackboneMlp}), returning the list of trainable
     * variable names.
     */
    public List<String> registerParametersInGraph(SameDiff sd) {
        List<String> trainable = new ArrayList<>();
        for (Map.Entry<String, INDArray> e : backboneParams.entrySet()) {
            String name = e.getKey();
            boolean frozen = config.isFreezeBackboneMlp() && name.contains(".mlp.");
            if (!sd.hasVariable(name)) {
                if (frozen) {
                    sd.constant(name, e.getValue());
                } else {
                    sd.var(name, e.getValue());
                }
            }
            if (!frozen) {
                trainable.add(name);
            }
        }
        for (Map.Entry<Integer, DualSubspaceAdapter> e : adapters.entrySet()) {
            trainable.addAll(e.getValue().registerVariables(sd, "adapters." + e.getKey()));
        }
        for (Map.Entry<Integer, ChunkBlendGate> e : blendGates.entrySet()) {
            trainable.addAll(e.getValue().registerVariables(sd, "blend_gates." + e.getKey()));
        }
        return trainable;
    }

    /**
     * Build a differentiable SameDiff forward graph producing final normalized hidden states
     * {@code [B, S, H]} under either Full-KV ({@code forceFullKv = true}) or LastKV
     * ({@code forceFullKv = false}, with Split-DAG Layer-Major acceleration when applicable).
     */
    public SDVariable buildForwardHiddenGraph(
            SameDiff sd,
            SDVariable inputIds,
            long batchSize,
            long seqLen,
            boolean forceFullKv,
            Double overrideBlendAlpha) {
        registerParametersInGraph(sd);
        int h = modelSpec.getHiddenSize();
        int hq = modelSpec.getNumQHeads();
        int hkv = modelSpec.getNumKvHeads();
        int d = modelSpec.resolvedHeadDim();
        int numLayers = modelSpec.getNumLayers();

        SDVariable embedW = sd.getVariable("embed_tokens.weight").castTo(DataType.FLOAT);
        SDVariable flatIds = inputIds.reshape(batchSize * seqLen).castTo(DataType.INT32);
        SDVariable hiddenIn = sd.gather(embedW, flatIds, 0).reshape(batchSize, seqLen, h);

        INDArray[] cosSinFull = computeRotaryCosSin(batchSize, 0, seqLen, d, modelSpec.getRopeTheta());
        INDArray cosFullArr = cosSinFull[0];
        INDArray sinFullArr = cosSinFull[1];

        if (forceFullKv) {
            SDVariable cosVar = sd.constant(cosFullArr);
            SDVariable sinVar = sd.constant(sinFullArr);
            SDVariable hidden = hiddenIn;
            for (int l = 0; l < numLayers; l++) {
                SDVariable normH = rmsNorm(sd, hidden, sd.getVariable("layers." + l + ".input_layernorm.weight"));
                SDVariable[] qkv = projectLayerQkv(sd, l, normH, cosVar, sinVar, batchSize, seqLen);
                SDVariable attnOut = LastKVOps.sdpaWithLse(
                        sd, qkv[0], qkv[1], qkv[2], batchSize, hq, hkv, seqLen, seqLen, d, null, true, null)
                        .getOutput();
                hidden = runDecoderLayerResidual(sd, l, hidden, attnOut, batchSize, seqLen);
            }
            return rmsNorm(sd, hidden, sd.getVariable("norm.weight"));
        }

        int chunkSize = config.getChunkSize();
        int sink = config.getSinkTokens();
        LastKVConfig.Mode mode = config.getMode();
        int maxDonor = config.getMaxDonorLayer();
        boolean useSplitDag = config.getExecutionMode() == LastKVConfig.ExecutionMode.AUTO
                && mode == LastKVConfig.Mode.SLIDING_1C
                && maxDonor < numLayers - 1;
        int chunkEndLayer = useSplitDag ? (maxDonor + 1) : numLayers;

        Map<Integer, List<SDVariable[]>> donorHist = new LinkedHashMap<>();
        for (int donor : donorSet) {
            donorHist.put(donor, new ArrayList<>());
        }
        Map<Integer, List<SDVariable[]>> consumerPrev = new LinkedHashMap<>();
        Map<Integer, SDVariable[]> consumerSink = new LinkedHashMap<>();
        Map<Integer, Long> consumerSinkLen = new LinkedHashMap<>();
        for (int l = 0; l < chunkEndLayer; l++) {
            if (!donorSet.contains(l)) {
                consumerPrev.put(l, new ArrayList<>());
                consumerSink.put(l, null);
                consumerSinkLen.put(l, 0L);
            }
        }

        List<SDVariable> chunkOutputs = new ArrayList<>();
        for (int cStart = 0; cStart < seqLen; cStart += chunkSize) {
            int cEnd = (int) Math.min(cStart + chunkSize, seqLen);
            int qLen = cEnd - cStart;
            SDVariable hChunk = sd.slice(hiddenIn, new int[]{0, cStart, 0}, (int) batchSize, qLen, h);
            SDVariable cosC = sd.constant(cosFullArr.get(
                    NDArrayIndex.all(), NDArrayIndex.interval(cStart, cEnd), NDArrayIndex.all()).dup('c'));
            SDVariable sinC = sd.constant(sinFullArr.get(
                    NDArrayIndex.all(), NDArrayIndex.interval(cStart, cEnd), NDArrayIndex.all()).dup('c'));

            for (int l = 0; l < chunkEndLayer; l++) {
                SDVariable normH = rmsNorm(sd, hChunk, sd.getVariable("layers." + l + ".input_layernorm.weight"));
                SDVariable[] qkv = projectLayerQkv(sd, l, normH, cosC, sinC, batchSize, qLen);
                SDVariable q = qkv[0];
                SDVariable kCurr = qkv[1];
                SDVariable vCurr = qkv[2];
                SDVariable attnOut;

                if (donorSet.contains(l)) {
                    List<SDVariable[]> hist = donorHist.get(l);
                    SDVariable kAll;
                    SDVariable vAll;
                    long totalSk;
                    if (!hist.isEmpty()) {
                        SDVariable[] ks = new SDVariable[hist.size() + 1];
                        SDVariable[] vs = new SDVariable[hist.size() + 1];
                        totalSk = 0;
                        for (int i = 0; i < hist.size(); i++) {
                            ks[i] = hist.get(i)[0];
                            vs[i] = hist.get(i)[1];
                            totalSk += Math.min(chunkSize, (int) seqLen - i * chunkSize);
                        }
                        ks[hist.size()] = kCurr;
                        vs[hist.size()] = vCurr;
                        totalSk += qLen;
                        kAll = sd.concat(2, ks);
                        vAll = sd.concat(2, vs);
                    } else {
                        kAll = kCurr;
                        vAll = vCurr;
                        totalSk = qLen;
                    }
                    INDArray causal = LastKVOps.buildCausalMask(qLen, totalSk, totalSk - qLen);
                    attnOut = LastKVOps.sdpaWithLse(
                            sd, q, kAll, vAll, batchSize, hq, hkv, qLen, totalSk, d, causal, false, null)
                            .getOutput();
                    hist.add(new SDVariable[]{kCurr, vCurr});
                } else {
                    int dId = consumerToDonor.get(l);
                    DualSubspaceAdapter adapter = adapters.get(l);
                    String adapterPrefix = "adapters." + l;
                    List<SDVariable[]> dChunks = donorHist.get(dId);
                    List<SDVariable[]> prevOwn = consumerPrev.get(l);
                    int nCompletedPrevChunks = cStart / chunkSize;

                    if (prevOwn.isEmpty()) {
                        attnOut = LastKVOps.sdpaWithLse(
                                sd, q, kCurr, vCurr, batchSize, hq, hkv, qLen, qLen, d, null, true, null)
                                .getOutput();
                    } else if (mode == LastKVConfig.Mode.SLIDING_1C) {
                        SDVariable[] prevLast = prevOwn.get(prevOwn.size() - 1);
                        int prevChunkLen = chunkSize;
                        SDVariable kLoc = sd.concat(2, prevLast[0], kCurr);
                        SDVariable vLoc = sd.concat(2, prevLast[1], vCurr);
                        long sPrev = prevChunkLen;
                        long sLoc = sPrev + qLen;

                        boolean[][] ownMaskArr = new boolean[qLen][(int) sLoc];
                        for (int qi = 0; qi < qLen; qi++) {
                            long qPos = qi + sPrev;
                            for (int ki = 0; ki < sLoc; ki++) {
                                ownMaskArr[qi][ki] = (ki <= qPos) && (qPos - ki < chunkSize);
                            }
                        }
                        INDArray ownMask = Nd4j.create(ownMaskArr);

                        if (nCompletedPrevChunks > 0 && dChunks.size() >= nCompletedPrevChunks) {
                            SDVariable[] dks = new SDVariable[nCompletedPrevChunks];
                            SDVariable[] dvs = new SDVariable[nCompletedPrevChunks];
                            long sDon = 0;
                            for (int i = 0; i < nCompletedPrevChunks; i++) {
                                dks[i] = dChunks.get(i)[0];
                                dvs[i] = dChunks.get(i)[1];
                                sDon += chunkSize;
                            }
                            SDVariable kDon = dks.length == 1 ? dks[0] : sd.concat(2, dks);
                            SDVariable vDon = dvs.length == 1 ? dvs[0] : sd.concat(2, dvs);

                            boolean[][] donMaskArr = new boolean[qLen][(int) sDon];
                            boolean anyDon = false;
                            for (int qi = 0; qi < qLen; qi++) {
                                long qAbs = cStart + qi;
                                for (int ki = 0; ki < sDon; ki++) {
                                    boolean allowed = (ki >= sink) && (ki <= qAbs - chunkSize);
                                    donMaskArr[qi][ki] = allowed;
                                    if (allowed) anyDon = true;
                                }
                            }
                            if (anyDon) {
                                attnOut = LastKVOps.dualZoneCausalAttn(
                                        sd, q, kLoc, vLoc, kDon, vDon,
                                        adapter, adapterPrefix, batchSize, hq, hkv, qLen, sLoc, sDon, d,
                                        ownMask, Nd4j.create(donMaskArr), false);
                            } else {
                                attnOut = LastKVOps.sdpaWithLse(
                                        sd, q, kLoc, vLoc, batchSize, hq, hkv, qLen, sLoc, d, ownMask, false, null)
                                        .getOutput();
                            }
                        } else {
                            attnOut = LastKVOps.sdpaWithLse(
                                    sd, q, kLoc, vLoc, batchSize, hq, hkv, qLen, sLoc, d, ownMask, false, null)
                                    .getOutput();
                        }
                    } else {
                        // BLEND or SLIDING_1C_BLEND_1C: blend t-1 with donor using ChunkBlendGate
                        ChunkBlendGate gate = blendGates.get(l);
                        String gatePrefix = "blend_gates." + l;
                        SDVariable[] prevLast = prevOwn.get(prevOwn.size() - 1);
                        SDVariable kPBlend;
                        SDVariable vPBlend;
                        int availDonors = Math.min(nCompletedPrevChunks, dChunks.size());
                        if (availDonors > 0 && gate != null) {
                            SDVariable[] dLast = dChunks.get(availDonors - 1);
                            SDVariable[] blended = gate.blend(
                                    sd, gatePrefix, dLast[0], dLast[1], prevLast[0], prevLast[1], 4, 1, overrideBlendAlpha);
                            kPBlend = blended[0];
                            vPBlend = blended[1];
                        } else {
                            kPBlend = prevLast[0];
                            vPBlend = prevLast[1];
                        }
                        SDVariable kLoc = sd.concat(2, kPBlend, kCurr);
                        SDVariable vLoc = sd.concat(2, vPBlend, vCurr);
                        long sPrev = chunkSize;
                        long sLoc = sPrev + qLen;
                        INDArray ownMask = LastKVOps.buildCausalMask(qLen, sLoc, sPrev);

                        if (availDonors > 1) {
                            int farCount = availDonors - 1;
                            SDVariable[] fks = new SDVariable[farCount];
                            SDVariable[] fvs = new SDVariable[farCount];
                            long sFar = 0;
                            for (int i = 0; i < farCount; i++) {
                                fks[i] = dChunks.get(i)[0];
                                fvs[i] = dChunks.get(i)[1];
                                sFar += chunkSize;
                            }
                            SDVariable kFar = fks.length == 1 ? fks[0] : sd.concat(2, fks);
                            SDVariable vFar = fvs.length == 1 ? fvs[0] : sd.concat(2, fvs);
                            attnOut = LastKVOps.dualZoneCausalAttn(
                                    sd, q, kLoc, vLoc, kFar, vFar,
                                    adapter, adapterPrefix, batchSize, hq, hkv, qLen, sLoc, sFar, d,
                                    ownMask, null, false);
                        } else {
                            attnOut = LastKVOps.sdpaWithLse(
                                    sd, q, kLoc, vLoc, batchSize, hq, hkv, qLen, sLoc, d, ownMask, false, null)
                                    .getOutput();
                        }
                    }

                    if (sink > 0 && consumerSink.get(l) == null && cStart == 0) {
                        int sKeep = Math.min(sink, qLen);
                        consumerSink.put(l, new SDVariable[]{
                                sd.slice(kCurr, new int[]{0, 0, 0, 0}, (int) batchSize, hkv, sKeep, d),
                                sd.slice(vCurr, new int[]{0, 0, 0, 0}, (int) batchSize, hkv, sKeep, d)
                        });
                        consumerSinkLen.put(l, (long) sKeep);
                    }
                    int maxKeep = mode == LastKVConfig.Mode.SLIDING_1C_BLEND_1C ? 2 : 1;
                    prevOwn.add(new SDVariable[]{kCurr, vCurr});
                    if (prevOwn.size() > maxKeep) {
                        prevOwn.remove(0);
                    }
                }

                hChunk = runDecoderLayerResidual(sd, l, hChunk, attnOut, batchSize, qLen);
            }
            chunkOutputs.add(hChunk);
        }

        SDVariable hiddenMid = chunkOutputs.size() == 1
                ? chunkOutputs.get(0)
                : sd.concat(1, chunkOutputs.toArray(new SDVariable[0]));

        if (useSplitDag) {
            // Trailing consumer layers strictly after max(donorLayers) run 1-shot full-sequence Layer-Major
            SDVariable cosFullVar = sd.constant(cosFullArr);
            SDVariable sinFullVar = sd.constant(sinFullArr);
            Map<Integer, SDVariable[]> donorFull = new LinkedHashMap<>();
            for (int donor : donorSet) {
                List<SDVariable[]> hist = donorHist.get(donor);
                SDVariable[] ks = new SDVariable[hist.size()];
                SDVariable[] vs = new SDVariable[hist.size()];
                for (int i = 0; i < hist.size(); i++) {
                    ks[i] = hist.get(i)[0];
                    vs[i] = hist.get(i)[1];
                }
                donorFull.put(donor, new SDVariable[]{
                        ks.length == 1 ? ks[0] : sd.concat(2, ks),
                        vs.length == 1 ? vs[0] : sd.concat(2, vs)
                });
            }

            boolean[][] ownMaskArr = new boolean[(int) seqLen][(int) seqLen];
            boolean[][] donMaskArr = new boolean[(int) seqLen][(int) seqLen];
            boolean anyDon = false;
            for (int qi = 0; qi < seqLen; qi++) {
                for (int ki = 0; ki < seqLen; ki++) {
                    ownMaskArr[qi][ki] = ((ki <= qi) && (qi - ki < chunkSize))
                            || ((ki < sink) && (ki <= qi));
                    boolean dAllow = (ki >= sink) && (ki <= qi - chunkSize);
                    donMaskArr[qi][ki] = dAllow;
                    if (dAllow) anyDon = true;
                }
            }
            INDArray ownMask = Nd4j.create(ownMaskArr);
            INDArray donMask = anyDon ? Nd4j.create(donMaskArr) : null;

            for (int l = chunkEndLayer; l < numLayers; l++) {
                SDVariable normH = rmsNorm(sd, hiddenMid, sd.getVariable("layers." + l + ".input_layernorm.weight"));
                SDVariable[] qkv = projectLayerQkv(sd, l, normH, cosFullVar, sinFullVar, batchSize, seqLen);
                int dId = consumerToDonor.get(l);
                SDVariable[] dKv = donorFull.get(dId);
                DualSubspaceAdapter adapter = adapters.get(l);
                SDVariable attnOut;
                if (anyDon) {
                    attnOut = LastKVOps.dualZoneCausalAttn(
                            sd, qkv[0], qkv[1], qkv[2], dKv[0], dKv[1],
                            adapter, "adapters." + l, batchSize, hq, hkv, seqLen, seqLen, seqLen, d,
                            ownMask, donMask, false);
                } else {
                    attnOut = LastKVOps.sdpaWithLse(
                            sd, qkv[0], qkv[1], qkv[2], batchSize, hq, hkv, seqLen, seqLen, d, ownMask, false, null)
                            .getOutput();
                }
                hiddenMid = runDecoderLayerResidual(sd, l, hiddenMid, attnOut, batchSize, seqLen);
            }
        }

        return rmsNorm(sd, hiddenMid, sd.getVariable("norm.weight"));
    }

    /**
     * Project normalized hidden states {@code [B, S, H]} through {@code lm_head} to logits {@code [B, S, V]}.
     */
    public SDVariable buildLmHeadLogits(SameDiff sd, SDVariable hidden, long batchSize, long seqLen) {
        SDVariable lmW = sd.getVariable("lm_head.weight").castTo(DataType.FLOAT);
        SDVariable flat = hidden.castTo(DataType.FLOAT).reshape(batchSize * seqLen, modelSpec.getHiddenSize());
        SDVariable logits = flat.mmul(sd.transpose(lmW));
        if (sd.hasVariable("lm_head.bias")) {
            logits = logits.add(sd.getVariable("lm_head.bias").castTo(DataType.FLOAT)
                    .reshape(1, modelSpec.getVocabSize()));
        }
        return logits.reshape(batchSize, seqLen, modelSpec.getVocabSize());
    }

    /**
     * Eagerly execute forward hidden states {@code [B, S, H]} (used for teacher passes and evaluation).
     */
    public INDArray forwardHidden(INDArray inputIds, boolean forceFullKv) {
        long batchSize = inputIds.size(0);
        long seqLen = inputIds.size(1);
        SameDiff sd = SameDiff.create();
        SDVariable idsVar = sd.placeHolder("input_ids", DataType.INT32, batchSize, seqLen);
        SDVariable hidden = buildForwardHiddenGraph(sd, idsVar, batchSize, seqLen, forceFullKv, null);
        String outName = hidden.name();
        return sd.outputSingle(Collections.singletonMap("input_ids", inputIds.castTo(DataType.INT32)), outName);
    }

    /**
     * Eagerly execute forward logits {@code [B, S, V]}.
     */
    public INDArray forwardLogits(INDArray inputIds, boolean forceFullKv) {
        long batchSize = inputIds.size(0);
        long seqLen = inputIds.size(1);
        SameDiff sd = SameDiff.create();
        SDVariable idsVar = sd.placeHolder("input_ids", DataType.INT32, batchSize, seqLen);
        SDVariable hidden = buildForwardHiddenGraph(sd, idsVar, batchSize, seqLen, forceFullKv, null);
        SDVariable logits = buildLmHeadLogits(sd, hidden, batchSize, seqLen);
        return sd.outputSingle(Collections.singletonMap("input_ids", inputIds.castTo(DataType.INT32)), logits.name());
    }

    // -------------------------------------------------------------------------
    // Real 1-KV Autoregressive Generation (StaticLastKVCache + Bounded Windows)
    // -------------------------------------------------------------------------

    /**
     * Greedy autoregressive generation using real 1-KV {@link StaticLastKVCache} on donor layers
     * and strictly bounded {@code <= chunkSize} local sliding windows on consumer layers.
     */
    public GenerationOutput prefillAndGenerate(INDArray promptIds, int maxNewTokens) {
        Preconditions.checkArgument(promptIds.rank() == 2,
                "Expected [B, S_prompt] promptIds, got rank %s", promptIds.rank());
        Preconditions.checkArgument(maxNewTokens >= 0, "maxNewTokens must be >= 0");

        int batchSize = (int) promptIds.size(0);
        int promptLen = (int) promptIds.size(1);
        int totalMax = promptLen + maxNewTokens;
        int chunkSize = config.getChunkSize();
        int hkv = modelSpec.getNumKvHeads();
        int d = modelSpec.resolvedHeadDim();

        Map<Integer, StaticLastKVCache> donorCaches = new LinkedHashMap<>();
        for (int donor : donorSet) {
            donorCaches.put(donor, new StaticLastKVCache(batchSize, hkv, totalMax, d, DataType.FLOAT));
        }
        Map<Integer, INDArray[]> consumerWindows = new LinkedHashMap<>();
        for (int consumer : consumerToDonor.keySet()) {
            consumerWindows.put(consumer, new INDArray[]{null, null});
        }

        INDArray promptI32 = promptIds.castTo(DataType.INT32);
        INDArray lastLogits = null;
        for (int cStart = 0; cStart < promptLen; cStart += chunkSize) {
            int cEnd = Math.min(cStart + chunkSize, promptLen);
            INDArray chunkIds = promptI32.get(NDArrayIndex.all(), NDArrayIndex.interval(cStart, cEnd)).dup('c');
            lastLogits = stepDecodeEager(chunkIds, cStart, donorCaches, consumerWindows);
        }

        int[][] allTokens = new int[batchSize][totalMax];
        for (int b = 0; b < batchSize; b++) {
            for (int t = 0; t < promptLen; t++) {
                allTokens[b][t] = promptI32.getInt(b, t);
            }
        }

        int curPos = promptLen;
        for (int step = 0; step < maxNewTokens; step++) {
            int[][] nextTokArr = new int[batchSize][1];
            for (int b = 0; b < batchSize; b++) {
                INDArray row = lastLogits.get(NDArrayIndex.point(b), NDArrayIndex.point(0), NDArrayIndex.all());
                int argmax = Nd4j.argMax(row, -1).getInt(0);
                nextTokArr[b][0] = argmax;
                allTokens[b][curPos] = argmax;
            }
            curPos++;
            if (step + 1 < maxNewTokens) {
                lastLogits = stepDecodeEager(Nd4j.create(nextTokArr), curPos - 1, donorCaches, consumerWindows);
            }
        }

        INDArray generated = Nd4j.create(allTokens);
        LastKVConfig.CacheMemoryReport report = cacheMemoryReport(batchSize, totalMax, DataType.BFLOAT16);
        return new GenerationOutput(generated, report);
    }

    private INDArray stepDecodeEager(
            INDArray tokIds,
            int startPos,
            Map<Integer, StaticLastKVCache> donorCaches,
            Map<Integer, INDArray[]> consumerWindows) {
        int batchSize = (int) tokIds.size(0);
        int curLen = (int) tokIds.size(1);
        int h = modelSpec.getHiddenSize();
        int hq = modelSpec.getNumQHeads();
        int hkv = modelSpec.getNumKvHeads();
        int d = modelSpec.resolvedHeadDim();
        int chunkSize = config.getChunkSize();

        INDArray embedW = backboneParams.get("embed_tokens.weight").castTo(DataType.FLOAT);
        INDArray hidden = Nd4j.createUninitialized(DataType.FLOAT, batchSize, curLen, h);
        for (int b = 0; b < batchSize; b++) {
            for (int t = 0; t < curLen; t++) {
                int id = tokIds.getInt(b, t);
                hidden.get(NDArrayIndex.point(b), NDArrayIndex.point(t), NDArrayIndex.all())
                        .assign(embedW.getRow(id));
            }
        }

        INDArray[] cosSin = computeRotaryCosSin(batchSize, startPos, curLen, d, modelSpec.getRopeTheta());
        INDArray cos = cosSin[0];
        INDArray sin = cosSin[1];

        for (int l = 0; l < modelSpec.getNumLayers(); l++) {
            INDArray normH = rmsNormEager(hidden, backboneParams.get("layers." + l + ".input_layernorm.weight"));
            INDArray[] qkv = projectLayerQkvEager(l, normH, cos, sin);
            INDArray q = qkv[0];
            INDArray kNew = qkv[1];
            INDArray vNew = qkv[2];
            INDArray attnOut;

            if (donorSet.contains(l)) {
                StaticLastKVCache dc = donorCaches.get(l);
                INDArray[] prev = dc.getDonor();
                INDArray kAll = prev[0] != null ? Nd4j.concat(2, prev[0], kNew) : kNew;
                INDArray vAll = prev[1] != null ? Nd4j.concat(2, prev[1], vNew) : vNew;
                long sk = kAll.size(2);
                INDArray mask = curLen == 1 ? null : LastKVOps.buildCausalMask(curLen, sk, sk - curLen);
                attnOut = LastKVOps.sdpaWithLse(q, kAll, vAll, mask, false, null).getOutput();
                dc.writeDonor(kNew, vNew);
            } else {
                int dId = consumerToDonor.get(l);
                DualSubspaceAdapter adapter = adapters.get(l);
                INDArray[] win = consumerWindows.get(l);
                INDArray kLoc = win[0] != null ? Nd4j.concat(2, win[0], kNew) : kNew;
                INDArray vLoc = win[1] != null ? Nd4j.concat(2, win[1], vNew) : vNew;
                int sLoc = (int) kLoc.size(2);

                StaticLastKVCache dc = donorCaches.get(dId);
                int donLen = dc.getSeqLen();
                int farEnd = Math.max(0, startPos + curLen - chunkSize);
                int farN = Math.min(donLen, farEnd);
                INDArray kDon = null;
                INDArray vDon = null;
                if (farN > 0) {
                    INDArray[] donView = dc.getDonor(farN);
                    kDon = donView[0];
                    vDon = donView[1];
                }

                INDArray ownMask = null;
                INDArray donMask = null;
                boolean anyDon = kDon != null;
                if (curLen > 1) {
                    int sOld = sLoc - curLen;
                    boolean[][] om = new boolean[curLen][sLoc];
                    for (int qi = 0; qi < curLen; qi++) {
                        int qp = qi + sOld;
                        for (int ki = 0; ki < sLoc; ki++) {
                            om[qi][ki] = (ki <= qp) && (qp - ki < chunkSize);
                        }
                    }
                    ownMask = Nd4j.create(om);
                    if (kDon != null) {
                        boolean[][] dm = new boolean[curLen][farN];
                        anyDon = false;
                        for (int qi = 0; qi < curLen; qi++) {
                            int qAbs = startPos + qi;
                            for (int ki = 0; ki < farN; ki++) {
                                boolean ok = ki <= (qAbs - chunkSize);
                                dm[qi][ki] = ok;
                                if (ok) anyDon = true;
                            }
                        }
                        donMask = Nd4j.create(dm);
                    }
                }

                if (kDon != null && anyDon) {
                    attnOut = LastKVOps.dualZoneCausalAttn(
                            q, kLoc, vLoc, kDon, vDon, adapter, ownMask, donMask, false);
                } else {
                    attnOut = LastKVOps.sdpaWithLse(q, kLoc, vLoc, ownMask, false, null).getOutput();
                }

                if (sLoc > chunkSize) {
                    kLoc = kLoc.get(NDArrayIndex.all(), NDArrayIndex.all(),
                            NDArrayIndex.interval(sLoc - chunkSize, sLoc), NDArrayIndex.all()).dup('c');
                    vLoc = vLoc.get(NDArrayIndex.all(), NDArrayIndex.all(),
                            NDArrayIndex.interval(sLoc - chunkSize, sLoc), NDArrayIndex.all()).dup('c');
                }
                consumerWindows.put(l, new INDArray[]{kLoc, vLoc});
            }

            hidden = runDecoderLayerResidualEager(l, hidden, attnOut);
        }

        hidden = rmsNormEager(hidden, backboneParams.get("norm.weight"));
        INDArray lastH = hidden.get(NDArrayIndex.all(), NDArrayIndex.interval(curLen - 1, curLen), NDArrayIndex.all())
                .dup('c').reshape(batchSize, h);
        INDArray lmW = backboneParams.get("lm_head.weight").castTo(DataType.FLOAT);
        INDArray logits = lastH.mmul(lmW.transpose());
        if (backboneParams.containsKey("lm_head.bias")) {
            logits.addiRowVector(backboneParams.get("lm_head.bias").castTo(DataType.FLOAT));
        }
        return logits.reshape(batchSize, 1, modelSpec.getVocabSize());
    }

    // -------------------------------------------------------------------------
    // Portable Checkpoint Export & Reload
    // -------------------------------------------------------------------------

    /**
     * Export backbone weights, adapter/gate alpha state ({@code lastkv_alphas.bin}), and
     * {@code lastkv_config.json} with a relative {@code lastkv_alphas_path} reference.
     */
    public void exportCheckpoint(Path outDir) throws IOException {
        Preconditions.checkNotNull(outDir, "outDir must not be null");
        Files.createDirectories(outDir);

        Map<String, INDArray> alphaState = new LinkedHashMap<>();
        for (Map.Entry<Integer, DualSubspaceAdapter> e : adapters.entrySet()) {
            alphaState.putAll(e.getValue().exportState("adapters." + e.getKey()));
        }
        for (Map.Entry<Integer, ChunkBlendGate> e : blendGates.entrySet()) {
            alphaState.putAll(e.getValue().exportState("blend_gates." + e.getKey()));
        }

        writeTensorBundle(outDir.resolve("backbone_weights.bin").toFile(), backboneParams);
        writeTensorBundle(outDir.resolve("lastkv_alphas.bin").toFile(), alphaState);

        Map<String, Object> manifest = new LinkedHashMap<>();
        manifest.put("lastkv_alphas_path", "lastkv_alphas.bin");
        manifest.put("backbone_weights_path", "backbone_weights.bin");
        manifest.put("lastkv_config", config.toMap());
        Map<String, Object> specMap = new LinkedHashMap<>();
        specMap.put("vocab_size", modelSpec.getVocabSize());
        specMap.put("hidden_size", modelSpec.getHiddenSize());
        specMap.put("intermediate_size", modelSpec.getIntermediateSize());
        specMap.put("num_layers", modelSpec.getNumLayers());
        specMap.put("num_q_heads", modelSpec.getNumQHeads());
        specMap.put("num_kv_heads", modelSpec.getNumKvHeads());
        specMap.put("head_dim", modelSpec.resolvedHeadDim());
        specMap.put("rope_theta", modelSpec.getRopeTheta());
        specMap.put("rms_norm_eps", modelSpec.getRmsNormEps());
        manifest.put("model_spec", specMap);

        JSON.writeValue(outDir.resolve("lastkv_config.json").toFile(), manifest);
    }

    /**
     * Reload a checkpoint exported by {@link #exportCheckpoint(Path)}.
     */
    @SuppressWarnings("unchecked")
    public static LastKVRetrofittedModel loadCheckpoint(Path inDir) throws IOException {
        Preconditions.checkNotNull(inDir, "inDir must not be null");
        File cfgFile = inDir.resolve("lastkv_config.json").toFile();
        Map<String, Object> manifest = JSON.readValue(cfgFile, Map.class);

        LastKVConfig cfg = LastKVConfig.fromMap((Map<String, Object>) manifest.get("lastkv_config"));
        Map<String, Object> sm = (Map<String, Object>) manifest.get("model_spec");
        CausalLMSpec spec = CausalLMSpec.builder()
                .vocabSize(((Number) sm.get("vocab_size")).intValue())
                .hiddenSize(((Number) sm.get("hidden_size")).intValue())
                .intermediateSize(((Number) sm.get("intermediate_size")).intValue())
                .numLayers(((Number) sm.get("num_layers")).intValue())
                .numQHeads(((Number) sm.get("num_q_heads")).intValue())
                .numKvHeads(((Number) sm.get("num_kv_heads")).intValue())
                .headDim(((Number) sm.get("head_dim")).intValue())
                .ropeTheta(((Number) sm.get("rope_theta")).doubleValue())
                .rmsNormEps(((Number) sm.get("rms_norm_eps")).doubleValue())
                .build();

        String backboneRel = String.valueOf(manifest.get("backbone_weights_path"));
        String alphasRel = String.valueOf(manifest.get("lastkv_alphas_path"));
        Map<String, INDArray> backbone = readTensorBundle(inDir.resolve(backboneRel).toFile());
        Map<String, INDArray> alphas = readTensorBundle(inDir.resolve(alphasRel).toFile());

        LastKVRetrofittedModel model = new LastKVRetrofittedModel(spec, cfg, backbone);
        for (Map.Entry<Integer, DualSubspaceAdapter> e : model.adapters.entrySet()) {
            e.getValue().loadExportedState(alphas, "adapters." + e.getKey());
        }
        for (Map.Entry<Integer, ChunkBlendGate> e : model.blendGates.entrySet()) {
            e.getValue().loadExportedState(alphas, "blend_gates." + e.getKey());
        }
        return model;
    }

    private static void writeTensorBundle(File file, Map<String, INDArray> tensors) throws IOException {
        try (DataOutputStream dos = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(file)))) {
            dos.writeInt(tensors.size());
            for (Map.Entry<String, INDArray> e : tensors.entrySet()) {
                dos.writeUTF(e.getKey());
                Nd4j.write(e.getValue(), dos);
            }
        }
    }

    private static Map<String, INDArray> readTensorBundle(File file) throws IOException {
        Map<String, INDArray> out = new LinkedHashMap<>();
        try (DataInputStream dis = new DataInputStream(new BufferedInputStream(new FileInputStream(file)))) {
            int count = dis.readInt();
            for (int i = 0; i < count; i++) {
                String name = dis.readUTF();
                INDArray arr = Nd4j.read(dis);
                out.put(name, arr);
            }
        }
        return out;
    }

    // -------------------------------------------------------------------------
    // Shared Layer Primitives (SameDiff + Eager)
    // -------------------------------------------------------------------------

    private SDVariable rmsNorm(SameDiff sd, SDVariable x, SDVariable weight) {
        SDVariable xf = x.castTo(DataType.FLOAT);
        SDVariable meanSq = sd.mean(sd.math().square(xf), true, -1);
        SDVariable normed = xf.mul(sd.math().rsqrt(meanSq.add(modelSpec.getRmsNormEps())));
        return normed.mul(weight.castTo(DataType.FLOAT));
    }

    private INDArray rmsNormEager(INDArray x, INDArray weight) {
        INDArray xf = x.castTo(DataType.FLOAT);
        INDArray meanSq = xf.mul(xf).mean(true, -1);
        return xf.mul(Nd4j.math().rsqrt(meanSq.add(modelSpec.getRmsNormEps())))
                .mul(weight.castTo(DataType.FLOAT).reshape(1, 1, modelSpec.getHiddenSize()));
    }

    private SDVariable[] projectLayerQkv(
            SameDiff sd, int layerIdx, SDVariable normH, SDVariable cos, SDVariable sin, long batchSize, long seqLen) {
        String p = "layers." + layerIdx + ".self_attn.";
        int h = modelSpec.getHiddenSize();
        int hq = modelSpec.getNumQHeads();
        int hkv = modelSpec.getNumKvHeads();
        int d = modelSpec.resolvedHeadDim();

        SDVariable flat = normH.castTo(DataType.FLOAT).reshape(batchSize * seqLen, h);
        SDVariable q = flat.mmul(sd.transpose(sd.getVariable(p + "q_proj.weight").castTo(DataType.FLOAT)))
                .reshape(batchSize, seqLen, hq, d);
        SDVariable k = flat.mmul(sd.transpose(sd.getVariable(p + "k_proj.weight").castTo(DataType.FLOAT)))
                .reshape(batchSize, seqLen, hkv, d);
        SDVariable v = flat.mmul(sd.transpose(sd.getVariable(p + "v_proj.weight").castTo(DataType.FLOAT)))
                .reshape(batchSize, seqLen, hkv, d);

        q = sd.permute(q, 0, 2, 1, 3);
        k = sd.permute(k, 0, 2, 1, 3);
        v = sd.permute(v, 0, 2, 1, 3);

        SDVariable c = sd.expandDims(cos, 1);
        SDVariable s = sd.expandDims(sin, 1);
        SDVariable qRot = q.mul(c).add(rotateHalf(sd, q, batchSize, hq, seqLen, d).mul(s));
        SDVariable kRot = k.mul(c).add(rotateHalf(sd, k, batchSize, hkv, seqLen, d).mul(s));
        return new SDVariable[]{qRot, kRot, v};
    }

    private INDArray[] projectLayerQkvEager(int layerIdx, INDArray normH, INDArray cos, INDArray sin) {
        String p = "layers." + layerIdx + ".self_attn.";
        long batchSize = normH.size(0);
        long seqLen = normH.size(1);
        int h = modelSpec.getHiddenSize();
        int hq = modelSpec.getNumQHeads();
        int hkv = modelSpec.getNumKvHeads();
        int d = modelSpec.resolvedHeadDim();

        INDArray flat = normH.castTo(DataType.FLOAT).reshape(batchSize * seqLen, h);
        INDArray q = flat.mmul(backboneParams.get(p + "q_proj.weight").castTo(DataType.FLOAT).transpose())
                .reshape(batchSize, seqLen, hq, d).permute(0, 2, 1, 3).dup('c');
        INDArray k = flat.mmul(backboneParams.get(p + "k_proj.weight").castTo(DataType.FLOAT).transpose())
                .reshape(batchSize, seqLen, hkv, d).permute(0, 2, 1, 3).dup('c');
        INDArray v = flat.mmul(backboneParams.get(p + "v_proj.weight").castTo(DataType.FLOAT).transpose())
                .reshape(batchSize, seqLen, hkv, d).permute(0, 2, 1, 3).dup('c');

        INDArray c = Nd4j.expandDims(cos, 1);
        INDArray s = Nd4j.expandDims(sin, 1);
        INDArray qRot = q.mul(c).add(rotateHalfEager(q).mul(s));
        INDArray kRot = k.mul(c).add(rotateHalfEager(k).mul(s));
        return new INDArray[]{qRot, kRot, v};
    }

    private SDVariable runDecoderLayerResidual(
            SameDiff sd, int layerIdx, SDVariable hidden, SDVariable attnOutBhsd, long batchSize, long seqLen) {
        String p = "layers." + layerIdx + ".";
        int h = modelSpec.getHiddenSize();
        int hq = modelSpec.getNumQHeads();
        int d = modelSpec.resolvedHeadDim();

        SDVariable oIn = sd.permute(attnOutBhsd, 0, 2, 1, 3).reshape(batchSize * seqLen, (long) hq * d);
        SDVariable oProj = oIn.mmul(sd.transpose(sd.getVariable(p + "self_attn.o_proj.weight").castTo(DataType.FLOAT)))
                .reshape(batchSize, seqLen, h);
        SDVariable postAttn = hidden.add(oProj);

        SDVariable mlpIn = rmsNorm(sd, postAttn, sd.getVariable(p + "post_attention_layernorm.weight"))
                .reshape(batchSize * seqLen, h);
        SDVariable gate = mlpIn.mmul(sd.transpose(sd.getVariable(p + "mlp.gate_proj.weight").castTo(DataType.FLOAT)));
        SDVariable up = mlpIn.mmul(sd.transpose(sd.getVariable(p + "mlp.up_proj.weight").castTo(DataType.FLOAT)));
        SDVariable down = sd.nn().swish(gate).mul(up)
                .mmul(sd.transpose(sd.getVariable(p + "mlp.down_proj.weight").castTo(DataType.FLOAT)))
                .reshape(batchSize, seqLen, h);
        return postAttn.add(down);
    }

    private INDArray runDecoderLayerResidualEager(int layerIdx, INDArray hidden, INDArray attnOutBhsd) {
        String p = "layers." + layerIdx + ".";
        long batchSize = hidden.size(0);
        long seqLen = hidden.size(1);
        int h = modelSpec.getHiddenSize();
        int hq = modelSpec.getNumQHeads();
        int d = modelSpec.resolvedHeadDim();

        INDArray oIn = attnOutBhsd.permute(0, 2, 1, 3).dup('c').reshape(batchSize * seqLen, (long) hq * d);
        INDArray oProj = oIn.mmul(backboneParams.get(p + "self_attn.o_proj.weight").castTo(DataType.FLOAT).transpose())
                .reshape(batchSize, seqLen, h);
        INDArray postAttn = hidden.add(oProj);

        INDArray mlpIn = rmsNormEager(postAttn, backboneParams.get(p + "post_attention_layernorm.weight"))
                .reshape(batchSize * seqLen, h);
        INDArray gate = mlpIn.mmul(backboneParams.get(p + "mlp.gate_proj.weight").castTo(DataType.FLOAT).transpose());
        INDArray up = mlpIn.mmul(backboneParams.get(p + "mlp.up_proj.weight").castTo(DataType.FLOAT).transpose());
        INDArray down = Nd4j.nn().silu(gate).mul(up)
                .mmul(backboneParams.get(p + "mlp.down_proj.weight").castTo(DataType.FLOAT).transpose())
                .reshape(batchSize, seqLen, h);
        return postAttn.add(down);
    }

    private static SDVariable rotateHalf(
            SameDiff sd, SDVariable x, long batchSize, int heads, long seqLen, int d) {
        int d2 = d / 2;
        SDVariable first = sd.slice(x, new int[]{0, 0, 0, 0}, (int) batchSize, heads, (int) seqLen, d2);
        SDVariable second = sd.slice(x, new int[]{0, 0, 0, d2}, (int) batchSize, heads, (int) seqLen, d2);
        return sd.concat(3, second.neg(), first);
    }

    private static INDArray rotateHalfEager(INDArray x) {
        int d = (int) x.size(3);
        int d2 = d / 2;
        INDArray first = x.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, d2));
        INDArray second = x.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(d2, d));
        return Nd4j.concat(3, second.neg(), first);
    }

    private static INDArray[] computeRotaryCosSin(
            long batchSize, long startPos, long seqLen, int headDim, double ropeTheta) {
        int half = headDim / 2;
        double[] invFreq = new double[half];
        for (int i = 0; i < half; i++) {
            invFreq[i] = 1.0 / Math.pow(ropeTheta, (2.0 * i) / headDim);
        }
        float[][][] cosArr = new float[(int) batchSize][(int) seqLen][headDim];
        float[][][] sinArr = new float[(int) batchSize][(int) seqLen][headDim];
        for (int s = 0; s < seqLen; s++) {
            double pos = startPos + s;
            for (int i = 0; i < half; i++) {
                double angle = pos * invFreq[i];
                float c = (float) Math.cos(angle);
                float sn = (float) Math.sin(angle);
                for (int b = 0; b < batchSize; b++) {
                    cosArr[b][s][i] = c;
                    cosArr[b][s][i + half] = c;
                    sinArr[b][s][i] = sn;
                    sinArr[b][s][i + half] = sn;
                }
            }
        }
        return new INDArray[]{Nd4j.create(cosArr), Nd4j.create(sinArr)};
    }
}
