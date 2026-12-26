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

package org.nd4j.ggml.architecture;

import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SDIndex;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Architecture handler for SenseNova-Loop ({@code sensenova/SenseNova-Loop-9B},
 * {@code sensenova_loop}, {@code SenseNovaLoopForConditionalGeneration}).
 *
 * <p>Matches {@code modeling_sensenova_loop.py}:</p>
 * <ul>
 *   <li><b>Looped Qwen3.5 hybrid backbone</b>: executes physical layers along
 *       {@code range(start) + range(start, end) * count + range(end, num_phys)}.
 *       Physical weights are shared by reference across every loop visit while each virtual
 *       execution slot owns independent KV ({@code full_attention}) or GDN + conv
 *       ({@code linear_attention}) cache states.</li>
 *   <li><b>Manifold-Constrained Hyper-Connections (mHC)</b>: on physical layers
 *       {@code [mhc.start, mhc.end)} (constrained within a single loop phase), expands the residual
 *       stream to {@code streams} (2 or 4) channels on entry, routes pre/post/mix weights via FP32
 *       {@code mhc_attn} / {@code mhc_ffn} routers with log-space Sinkhorn-Knopp doubly-stochastic
 *       projection (or identity when {@code fixed_identity = true}), and mean-reduces streams back
 *       to {@code [B, S, D]} on exit.</li>
 * </ul>
 */
@Slf4j
public class SenseNovaLoopArchitecture extends LLaMAArchitecture {

    public static final String RAW_KEY_LOOP_START = "sensenova_loop.loop.start";
    public static final String RAW_KEY_LOOP_END = "sensenova_loop.loop.end";
    public static final String RAW_KEY_LOOP_COUNT = "sensenova_loop.loop.count";
    public static final String RAW_KEY_MHC_ENABLED = "sensenova_loop.mhc.enabled";
    public static final String RAW_KEY_MHC_START = "sensenova_loop.mhc.start";
    public static final String RAW_KEY_MHC_END = "sensenova_loop.mhc.end";
    public static final String RAW_KEY_MHC_STREAMS = "sensenova_loop.mhc.streams";
    public static final String RAW_KEY_MHC_ITERATIONS = "sensenova_loop.mhc.iterations";
    public static final String RAW_KEY_MHC_FIXED_IDENTITY = "sensenova_loop.mhc.fixed_identity";
    public static final String RAW_KEY_MHC_PRE_SCALE = "sensenova_loop.mhc.pre_scale";
    public static final String RAW_KEY_GDN_KEY_HEADS = "sensenova_loop.gdn.key_heads";

    private static final double MHC_NORM_EPS = 1e-6;
    private static final Set<String> SUPPORTED_VARIANTS = Set.of("sensenova_loop", "sensenova-loop");

    private final ThreadLocal<LoopContext> activeContext = new ThreadLocal<>();

    @Override
    public String getName() {
        return "sensenova_loop";
    }

    @Override
    public Set<String> getSupportedVariants() {
        return SUPPORTED_VARIANTS;
    }

    @Override
    public String getDefaultChatTemplateType() {
        return "chatml";
    }

    @Override
    public String getModelSystemProperty() {
        return "sensenova_loop.gguf.path";
    }

    @Override
    public boolean canHandle(GGMLMetadata metadata) {
        if (metadata == null || metadata.getArchitecture() == null) {
            return false;
        }
        return SUPPORTED_VARIANTS.contains(metadata.getArchitecture().toLowerCase(Locale.ROOT));
    }

    @Override
    protected boolean multiplyNormInFloat() {
        return true;
    }

    @Override
    protected int getGdnKeyHeads(int valueHeads) {
        LoopContext ctx = activeContext.get();
        if (ctx != null && ctx.gdnKeyHeads > 0) {
            return ctx.gdnKeyHeads;
        }
        return super.getGdnKeyHeads(valueHeads);
    }

    @Override
    public ArchitectureConfig getConfig(GGMLMetadata metadata) {
        ArchitectureConfig base = super.getConfig(metadata);
        LoopContext ctx = LoopContext.fromMetadata(metadata, base);
        return expandConfig(base, ctx);
    }

    @Override
    public SameDiff buildGraph(GGMLMetadata metadata, Map<String, INDArray> weights, ConversionOptions options) {
        ArchitectureConfig baseConfig = super.getConfig(metadata);
        LoopContext ctx = LoopContext.fromMetadata(metadata, baseConfig);
        return buildLoopedGraph(baseConfig, ctx, weights, options);
    }

    /**
     * Build a SenseNova-Loop graph directly from an already-parsed base {@link ArchitectureConfig}
     * and explicit loop / mHC settings (used by {@code SenseNovaLoopSafeTensorsBuilder}).
     */
    public SameDiff buildLoopedGraph(ArchitectureConfig baseConfig, LoopContext ctx,
                                     Map<String, INDArray> physicalWeights, ConversionOptions options) {
        ArchitectureConfig expandedConfig = expandConfig(baseConfig, ctx);
        log.info("Building SenseNova-Loop graph: physLayers={}, loop=[{},{})x{}, virtualSlots={}, mhc={}",
                ctx.numPhysLayers, ctx.loopStart, ctx.loopEnd, ctx.loopCount, ctx.plan.length,
                ctx.mhc != null ? ("[" + ctx.mhc.start + "," + ctx.mhc.end + ") streams=" + ctx.mhc.streams) : "none");
        activeContext.set(ctx);
        try {
            return super.buildGraph(expandedConfig, physicalWeights, options);
        } finally {
            activeContext.remove();
        }
    }

    @Override
    protected int physicalWeightLayer(int layerIdx) {
        LoopContext ctx = activeContext.get();
        if (ctx != null && layerIdx >= 0 && layerIdx < ctx.plan.length) {
            return ctx.plan[layerIdx];
        }
        return layerIdx;
    }

    @Override
    protected SDVariable buildTransformerBlock(SameDiff sd, SDVariable input, int layerIdx,
                                               ArchitectureConfig config, Map<String, INDArray> weights,
                                               DataType dtype, SDVariable positionOffset,
                                               SDVariable cachePosition, SDVariable actualSequenceLength,
                                               SDVariable causalMask, SDVariable keyCache, SDVariable valueCache,
                                               SDVariable gdnStateIn, SDVariable convStateIn) {
        LoopContext ctx = activeContext.get();
        if (ctx == null || ctx.mhc == null) {
            return super.buildTransformerBlock(sd, input, layerIdx, config, weights, dtype,
                    positionOffset, cachePosition, actualSequenceLength, causalMask,
                    keyCache, valueCache, gdnStateIn, convStateIn);
        }
        int phys = ctx.plan[layerIdx];
        MhcSettings mhc = ctx.mhc;
        if (phys < mhc.start || phys >= mhc.end) {
            return super.buildTransformerBlock(sd, input, layerIdx, config, weights, dtype,
                    positionOffset, cachePosition, actualSequenceLength, causalMask,
                    keyCache, valueCache, gdnStateIn, convStateIn);
        }

        String prefix = "blk." + phys;
        String layerType = getLayerType(config, layerIdx);
        int hiddenSize = config.getHiddenSize();

        // Enter mHC residual stream: [B, S, streams, D]
        SDVariable residual = enterMhc(sd, input, phys, mhc, hiddenSize, layerIdx);

        // Attention sublayer wrapped by mhc_attn
        MhcRouteResult attnRoute = routeMhc(sd, residual, weights, prefix + ".mhc_attn",
                mhc, hiddenSize, layerIdx, "attn");
        SDVariable normed = buildRMSNorm(sd, attnRoute.branch,
                "model.layers." + layerIdx + ".input_layernorm",
                "model.layers." + phys + ".input_layernorm.weight",
                prefix + ".attn_norm", weights, config, dtype);
        SDVariable attnOut = buildAttention(sd, normed, layerIdx, layerType, config, weights, dtype,
                positionOffset, cachePosition, actualSequenceLength, causalMask,
                keyCache, valueCache, gdnStateIn, convStateIn);
        residual = mergeMhc(sd, residual, attnOut, attnRoute.post, attnRoute.mix, layerIdx, "attn");

        // FFN sublayer wrapped by mhc_ffn
        MhcRouteResult ffnRoute = routeMhc(sd, residual, weights, prefix + ".mhc_ffn",
                mhc, hiddenSize, layerIdx, "ffn");
        SDVariable ffnNormed = buildRMSNorm(sd, ffnRoute.branch,
                "model.layers." + layerIdx + ".post_attention_layernorm",
                "model.layers." + phys + ".post_attention_layernorm.weight",
                prefix + ".ffn_norm", weights, config, dtype);
        SDVariable ffnOut = buildFeedForward(sd, ffnNormed, layerIdx, config, weights, dtype);
        residual = mergeMhc(sd, residual, ffnOut, ffnRoute.post, ffnRoute.mix, layerIdx, "ffn");

        // Leave mHC residual stream: mean over streams at mhc.end - 1, else flatten to [B, S, streams * D]
        return leaveMhc(sd, residual, phys, mhc, hiddenSize, layerIdx);
    }

    private static SDVariable enterMhc(SameDiff sd, SDVariable hidden, int phys, MhcSettings mhc,
                                       int hiddenSize, int visit) {
        SDVariable b = sd.sizeAt(hidden, 0);
        SDVariable s = sd.sizeAt(hidden, 1);
        if (phys == mhc.start) {
            SDVariable expanded = sd.expandDims("mhc_expand_" + visit, hidden, 2);
            SDVariable[] copies = new SDVariable[mhc.streams];
            for (int i = 0; i < mhc.streams; i++) {
                copies[i] = expanded;
            }
            return sd.concat("mhc_enter_" + visit, 2, copies);
        }
        SDVariable shape4 = sd.stack("mhc_unflat_shape_" + visit, 0,
                b, s, sd.constant((long) mhc.streams), sd.constant((long) hiddenSize));
        return sd.reshape("mhc_enter_" + visit, hidden, shape4);
    }

    private static SDVariable leaveMhc(SameDiff sd, SDVariable residual, int phys, MhcSettings mhc,
                                       int hiddenSize, int visit) {
        if (phys == mhc.end - 1) {
            return residual.mean("mhc_leave_" + visit, false, 2);
        }
        SDVariable b = sd.sizeAt(residual, 0);
        SDVariable s = sd.sizeAt(residual, 1);
        SDVariable shape3 = sd.stack("mhc_flat_shape_" + visit, 0,
                b, s, sd.constant((long) mhc.streams * hiddenSize));
        return sd.reshape("mhc_leave_" + visit, residual, shape3);
    }

    private static MhcRouteResult routeMhc(SameDiff sd, SDVariable residual, Map<String, INDArray> weights,
                                           String weightPrefix, MhcSettings mhc, int hiddenSize,
                                           int visit, String sub) {
        String tag = "mhc_" + sub + "_" + visit;
        DataType resDtype = residual.dataType();
        int streams = mhc.streams;
        SDVariable b = sd.sizeAt(residual, 0);
        SDVariable s = sd.sizeAt(residual, 1);

        // Flatten [B, S, streams, D] -> [B, S, streams * D] in FP32
        SDVariable flatShape = sd.stack(tag + "_flat_shape", 0,
                b, s, sd.constant((long) streams * hiddenSize));
        SDVariable flat = sd.reshape(tag + "_flat", residual, flatShape);
        if (flat.dataType() != DataType.FLOAT) {
            flat = flat.castTo(tag + "_flat_f32", DataType.FLOAT);
        }

        // Weightless RMSNorm (eps = 1e-6) in FP32
        SDVariable normalized = new RmsNorm(sd, flat, null, MHC_NORM_EPS).outputVariable();
        normalized = sd.updateVariableNameAndReference(normalized, tag + "_norm");

        String wKey = weightPrefix + ".weight";
        String bKey = weightPrefix + ".bias";
        INDArray wArr = weights.get(wKey);
        if (wArr == null) {
            throw new IllegalArgumentException("Missing mHC router weight: " + wKey);
        }
        SDVariable wVar = sd.getVariable(wKey) != null ? sd.getVariable(wKey) : sd.var(wKey, wArr);
        SDVariable logits = QuantizedLinear.matMulFloatOutput(sd, tag + "_logits_mm",
                normalized, wVar, weights, wKey, DataType.FLOAT);
        INDArray bArr = weights.get(bKey);
        if (bArr != null) {
            SDVariable bVar = sd.getVariable(bKey) != null ? sd.getVariable(bKey) : sd.var(bKey, bArr);
            if (bVar.dataType() != DataType.FLOAT) {
                bVar = bVar.castTo(tag + "_bias_f32", DataType.FLOAT);
            }
            logits = logits.add(tag + "_logits", bVar);
        }

        SDVariable preLogits = logits.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(0, streams));
        SDVariable postLogits = logits.get(SDIndex.all(), SDIndex.all(), SDIndex.interval(streams, 2 * streams));

        SDVariable pre = sd.nn().sigmoid(tag + "_pre", preLogits);
        SDVariable post = sd.nn().sigmoid(tag + "_post_sig", postLogits).mul(tag + "_post", 2.0);

        SDVariable mix;
        if (mhc.fixedIdentity) {
            INDArray eye = Nd4j.eye(streams).castTo(DataType.FLOAT).reshape(1, 1, streams, streams);
            mix = sd.constant(tag + "_mix_eye", eye);
        } else {
            SDVariable mixLogits = logits.get(SDIndex.all(), SDIndex.all(),
                    SDIndex.interval(2 * streams, 2 * streams + streams * streams));
            SDVariable mixShape = sd.stack(tag + "_mix_shape", 0,
                    b, s, sd.constant((long) streams), sd.constant((long) streams));
            SDVariable mixMat = sd.reshape(tag + "_mix_raw", mixLogits, mixShape);
            mix = sinkhornLogSpace(sd, mixMat, mhc.iterations, tag);
        }

        // branch = sum_s(pre[b, t, s, 1] * residual[b, t, s, d]) * pre_scale
        SDVariable preCast = pre.dataType() == resDtype ? pre : pre.castTo(tag + "_pre_cast", resDtype);
        SDVariable pre4dShape = sd.stack(tag + "_pre4d_shape", 0,
                b, s, sd.constant((long) streams), sd.constant(1L));
        SDVariable pre4d = sd.reshape(tag + "_pre4d", preCast, pre4dShape);
        SDVariable branch = pre4d.mul(tag + "_weighted_res", residual).sum(tag + "_branch_sum", false, 2);
        if (mhc.preScale != 1.0) {
            branch = branch.mul(tag + "_branch", mhc.preScale);
        }
        return new MhcRouteResult(branch, post, mix);
    }

    private static SDVariable mergeMhc(SameDiff sd, SDVariable residual, SDVariable branch,
                                       SDVariable post, SDVariable mix, int visit, String sub) {
        String tag = "mhc_" + sub + "_merge_" + visit;
        DataType resDtype = residual.dataType();
        SDVariable b = sd.sizeAt(residual, 0);
        SDVariable s = sd.sizeAt(residual, 1);
        SDVariable streams = sd.sizeAt(residual, 2);
        SDVariable d = sd.sizeAt(residual, 3);

        // mixed_residual = matmul(mix, residual): [B, S, streams, streams] @ [B, S, streams, D]
        SDVariable mixCast = mix.dataType() == resDtype ? mix : mix.castTo(tag + "_mix_cast", resDtype);
        SDVariable mixedResidual = sd.linalg().mmul(tag + "_mixed_res", mixCast, residual);

        // branch_update = post.unsqueeze(-1) * branch.unsqueeze(-2)
        SDVariable branchCast = branch.dataType() == resDtype ? branch : branch.castTo(tag + "_branch_cast", resDtype);
        SDVariable postCast = post.dataType() == resDtype ? post : post.castTo(tag + "_post_cast", resDtype);
        SDVariable post4d = sd.reshape(tag + "_post4d", postCast,
                sd.stack(tag + "_post4d_shape", 0, b, s, streams, sd.constant(1L)));
        SDVariable branch4d = sd.reshape(tag + "_branch4d", branchCast,
                sd.stack(tag + "_branch4d_shape", 0, b, s, sd.constant(1L), d));
        SDVariable branchUpdate = post4d.mul(tag + "_branch_upd", branch4d);
        return mixedResidual.add(tag + "_out", branchUpdate);
    }

    /**
     * Log-space Sinkhorn-Knopp normalization alternating across rows (axis -1) and columns (axis -2),
     * matching {@code sinkhorn(logits, iterations)} in {@code modeling_sensenova_loop.py}.
     */
    static SDVariable sinkhornLogSpace(SameDiff sd, SDVariable logits, int iterations, String tag) {
        SDVariable cur = logits.dataType() == DataType.FLOAT ? logits : logits.castTo(tag + "_sk_f32", DataType.FLOAT);
        for (int iter = 0; iter < iterations; iter++) {
            cur = subtractLogSumExp(sd, cur, 3, tag + "_sk_r" + iter);
            cur = subtractLogSumExp(sd, cur, 2, tag + "_sk_c" + iter);
        }
        return sd.math().exp(tag + "_mix", cur);
    }

    private static SDVariable subtractLogSumExp(SameDiff sd, SDVariable x, int axis, String tag) {
        SDVariable maxVal = x.max(tag + "_max", true, axis);
        SDVariable shifted = x.sub(tag + "_shift", maxVal);
        SDVariable sumExp = sd.math().exp(tag + "_exp", shifted).sum(tag + "_sum", true, axis);
        SDVariable lse = sd.math().log(tag + "_log", sumExp).add(tag + "_lse", maxVal);
        return x.sub(tag + "_out", lse);
    }

    private static ArchitectureConfig expandConfig(ArchitectureConfig base, LoopContext ctx) {
        List<String> physTypes = base.getLayerTypes();
        List<String> expandedTypes = new ArrayList<>(ctx.plan.length);
        for (int phys : ctx.plan) {
            if (physTypes != null && phys < physTypes.size()) {
                expandedTypes.add(physTypes.get(phys));
            } else {
                int interval = base.getFullAttentionInterval();
                if (interval > 0) {
                    expandedTypes.add(((phys + 1) % interval == 0) ? "full_attention" : "linear_attention");
                } else {
                    expandedTypes.add("full_attention");
                }
            }
        }
        return ArchitectureConfig.builder()
                .numLayers(ctx.plan.length)
                .numMtpLayers(0)
                .hiddenSize(base.getHiddenSize())
                .intermediateSize(base.getIntermediateSize())
                .numAttentionHeads(base.getNumAttentionHeads())
                .numKVHeads(base.getNumKVHeads())
                .headDim(base.getHeadDimension())
                .vocabSize(base.getVocabSize())
                .contextLength(base.getContextLength())
                .layerNormEpsilon(base.getLayerNormEpsilon())
                .ropeFreqBase(base.getRopeFreqBase())
                .ropeDimensionCount(base.getRopeDimensionCount())
                .ropeType(base.getRopeType())
                .layerTypes(expandedTypes)
                .fullAttentionInterval(0)
                .ssmGroupCount(ctx.gdnKeyHeads > 0 ? ctx.gdnKeyHeads : base.getSsmGroupCount())
                .numExperts(base.getNumExperts())
                .numExpertsPerToken(base.getNumExpertsPerToken())
                .expertFeedForwardLength(base.getExpertFeedForwardLength())
                .sharedIntermediateSize(base.getSharedIntermediateSize())
                .expertWeightsNorm(base.isExpertWeightsNorm())
                .expertGatingFunc(base.getExpertGatingFunc())
                .exportRecurrentStatePrefixes(base.isExportRecurrentStatePrefixes())
                .inPlaceRecurrentStateCommit(base.isInPlaceRecurrentStateCommit())
                .useRmsNorm(true)
                .useSwiGLU(true)
                .useRotaryEmbeddings(true)
                .decoderOnly(true)
                .build();
    }

    /** Validated loop execution plan matching {@code execution_plan()} in {@code modeling_sensenova_loop.py}. */
    public static int[] computeExecutionPlan(int numLayers, int start, int end, int count) {
        if (numLayers <= 0 || start < 0 || start >= end || end > numLayers || count < 1) {
            throw new IllegalArgumentException(
                    "Invalid SenseNova-Loop interval [" + start + ", " + end + ") x " + count
                            + " for numLayers=" + numLayers);
        }
        int total = start + (end - start) * count + (numLayers - end);
        int[] plan = new int[total];
        int idx = 0;
        for (int i = 0; i < start; i++) {
            plan[idx++] = i;
        }
        for (int c = 0; c < count; c++) {
            for (int i = start; i < end; i++) {
                plan[idx++] = i;
            }
        }
        for (int i = end; i < numLayers; i++) {
            plan[idx++] = i;
        }
        return plan;
    }

    public static final class MhcSettings {
        public final int start;
        public final int end;
        public final int streams;
        public final int iterations;
        public final boolean fixedIdentity;
        public final double preScale;

        public MhcSettings(int start, int end, int streams, int iterations,
                           boolean fixedIdentity, double preScale) {
            if (streams != 2 && streams != 4) {
                throw new IllegalArgumentException("mHC streams must be 2 or 4, got " + streams);
            }
            if (iterations < 1) {
                throw new IllegalArgumentException("mHC iterations must be >= 1, got " + iterations);
            }
            if (!Double.isFinite(preScale) || preScale <= 0.0) {
                throw new IllegalArgumentException("mHC pre_scale must be finite positive, got " + preScale);
            }
            this.start = start;
            this.end = end;
            this.streams = streams;
            this.iterations = iterations;
            this.fixedIdentity = fixedIdentity;
            this.preScale = preScale;
        }

        public void validateAgainstLoop(int numLayers, int loopStart, int loopEnd) {
            if (start < 0 || start >= end || end > numLayers) {
                throw new IllegalArgumentException("Invalid mHC range [" + start + ", " + end + ") for " + numLayers);
            }
            int[] bounds = new int[]{0, loopStart, loopEnd, numLayers};
            boolean insidePhase = false;
            for (int i = 0; i < bounds.length - 1; i++) {
                if (bounds[i] <= start && end <= bounds[i + 1]) {
                    insidePhase = true;
                    break;
                }
            }
            if (!insidePhase) {
                throw new IllegalArgumentException(
                        "mHC range [" + start + ", " + end + ") cannot cross loop phase boundaries [0, "
                                + loopStart + ", " + loopEnd + ", " + numLayers + "]");
            }
        }
    }

    public static final class LoopContext {
        public final int numPhysLayers;
        public final int loopStart;
        public final int loopEnd;
        public final int loopCount;
        public final int[] plan;
        public final MhcSettings mhc;
        public final int gdnKeyHeads;

        public LoopContext(int numPhysLayers, int loopStart, int loopEnd, int loopCount,
                           MhcSettings mhc, int gdnKeyHeads) {
            this.numPhysLayers = numPhysLayers;
            this.loopStart = loopStart;
            this.loopEnd = loopEnd;
            this.loopCount = loopCount;
            this.plan = computeExecutionPlan(numPhysLayers, loopStart, loopEnd, loopCount);
            if (mhc != null) {
                mhc.validateAgainstLoop(numPhysLayers, loopStart, loopEnd);
            }
            this.mhc = mhc;
            this.gdnKeyHeads = gdnKeyHeads;
        }

        static LoopContext fromMetadata(GGMLMetadata metadata, ArchitectureConfig base) {
            Map<String, Object> raw = metadata.getRawMetadata() != null ? metadata.getRawMetadata() : Map.of();
            int numLayers = base.getNumLayers();
            int start = getInt(raw, RAW_KEY_LOOP_START, 0);
            int end = getInt(raw, RAW_KEY_LOOP_END, numLayers);
            int count = getInt(raw, RAW_KEY_LOOP_COUNT, 1);
            int gdnKeyHeads = getInt(raw, RAW_KEY_GDN_KEY_HEADS, base.getSsmGroupCount());

            MhcSettings mhc = null;
            Object mhcEnabled = raw.get(RAW_KEY_MHC_ENABLED);
            boolean hasMhc = (mhcEnabled instanceof Boolean && (Boolean) mhcEnabled)
                    || raw.containsKey(RAW_KEY_MHC_STREAMS);
            if (hasMhc) {
                int mhcStart = getInt(raw, RAW_KEY_MHC_START, start);
                int mhcEnd = getInt(raw, RAW_KEY_MHC_END, end);
                int streams = getInt(raw, RAW_KEY_MHC_STREAMS, 2);
                int iters = getInt(raw, RAW_KEY_MHC_ITERATIONS, 20);
                boolean fixedId = raw.get(RAW_KEY_MHC_FIXED_IDENTITY) instanceof Boolean
                        && (Boolean) raw.get(RAW_KEY_MHC_FIXED_IDENTITY);
                double preScale = raw.get(RAW_KEY_MHC_PRE_SCALE) instanceof Number
                        ? ((Number) raw.get(RAW_KEY_MHC_PRE_SCALE)).doubleValue()
                        : 1.0;
                mhc = new MhcSettings(mhcStart, mhcEnd, streams, iters, fixedId, preScale);
            }
            return new LoopContext(numLayers, start, end, count, mhc, gdnKeyHeads);
        }

        private static int getInt(Map<String, Object> raw, String key, int def) {
            Object v = raw.get(key);
            return v instanceof Number ? ((Number) v).intValue() : def;
        }
    }

    private static final class MhcRouteResult {
        final SDVariable branch;
        final SDVariable post;
        final SDVariable mix;

        MhcRouteResult(SDVariable branch, SDVariable post, SDVariable mix) {
            this.branch = branch;
            this.post = post;
            this.mix = mix;
        }
    }
}
