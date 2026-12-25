/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * SPDX-License-Identifier: Apache-2.0
 *  ******************************************************************************
 */

package org.eclipse.deeplearning4j.audio.zonos3;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.safetensors.SafeTensorsHeader;
import org.eclipse.deeplearning4j.safetensors.SafeTensorsReader;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.io.EOFException;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * Native ND4J execution engine for the 48-layer Zyphra ZONOS3-Small Audio-Language Model
 * backbone ({@code lm_dense.safetensors} + {@code lm_experts_{nvfp4|q8|bf16}.safetensors}).
 *
 * <p>Implements the exact ZONOS3-Small architecture:</p>
 * <ul>
 *   <li>Multi-stream {@code embed_norm} (audio codebook 0 + codebook 1 + text token, or refcomp override)</li>
 *   <li>Block Attention Residuals ({@code block_attnres_block_size = 8}, 4 layers/block)</li>
 *   <li>36 Gated DeltaNet (GDN) layers + 12 Full Attention layers (QK-RMSNorm, {@code temp_abs}, RoPE, head gate)</li>
 *   <li>Layer 0 Dense SwiGLU + Layers 1..47 Latent-MoE (256 experts, top-8, on-demand NVFP4/Q8/BF16 expert reads)</li>
 *   <li>Text head ({@code 41088}) and 10-codebook Audio head ({@code 10 x 4098}) with logit softcapping ({@code 15.0})</li>
 * </ul>
 * <p>Keeps expert weights compact in quantized on-disk / file-backed storage and dequantizes ONLY
 * the 8 active experts per layer per token, so the 61B model runs comfortably inside 121 GiB RAM
 * on ARM64 GB10 (spark) as well as x86_64 GPU/CPU hosts.</p>
 */
@Slf4j
public class Zonos3Lm implements AutoCloseable {

    public enum Precision {
        NVFP4, Q8, BF16
    }

    // NVFP4 E2M1 4-bit code lookup table
    private static final float[] FP4_E2M1_LUT = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };

    private static final float[] FP8_E4M3_LUT = buildFp8E4M3Lut();

    private static float[] buildFp8E4M3Lut() {
        float[] lut = new float[256];
        for (int b = 0; b < 256; b++) {
            int sign = (b >>> 7) & 1;
            int exp = (b >>> 3) & 0xF;
            int mant = b & 0x7;
            float val;
            if (exp == 0) {
                val = (float) ((mant / 8.0) * Math.pow(2.0, -6));
            } else if (exp == 15 && mant == 7) {
                val = 0.0f; // NaN slot
            } else {
                val = (float) ((1.0 + mant / 8.0) * Math.pow(2.0, exp - 7));
            }
            lut[b] = sign == 1 ? -val : val;
        }
        return lut;
    }

    private final Zonos3Config cfg;
    private final Precision precision;
    private final Map<String, INDArray> denseWeights;
    private final Map<String, float[]> hostFloats;
    private final SafeTensorsHeader expertsHeader;
    private final RandomAccessFile expertsFile;
    private final FileChannel expertsChannel;
    private final long expertsDataStart;
    private final float[][] ropeCosSin;
    private final ExecutorService expertPool;

    // Reusable per-stream recurrent & KV states (single active request at a time, guarded by caller)
    private final int numGdnLayers;
    private final int numAttnLayers;
    private final int[] gdnIndexByLayer;
    private final int[] attnIndexByLayer;

    public static final class SessionState {
        final float[][][] gdnState;     // [nGdn][vHeads][headDim * headDim] (V-major)
        final float[][][] gdnRing;      // [nGdn][4][convDim]
        final float[][][][] kvCacheK;   // [nAttn][maxLen][kvHeads][headDim] (lazy grown)
        final float[][][][] kvCacheV;
        int position;

        SessionState(Zonos3Config cfg, int nGdn, int nAttn, int initialCapacity) {
            this.gdnState = new float[nGdn][cfg.getGdnVHeads()][cfg.getGdnHeadDim() * cfg.getGdnHeadDim()];
            this.gdnRing = new float[nGdn][cfg.getGdnConvKernel()][cfg.getGdnConvDim()];
            int cap = Math.max(256, initialCapacity);
            this.kvCacheK = new float[nAttn][cap][][];
            this.kvCacheV = new float[nAttn][cap][][];
            this.position = 0;
        }
    }

    private Zonos3Lm(Zonos3Config cfg, Precision precision, Map<String, INDArray> denseWeights,
                     Map<String, float[]> hostFloats, SafeTensorsHeader expertsHeader,
                     RandomAccessFile expertsFile, long expertsDataStart) {
        this.cfg = cfg;
        this.precision = precision;
        this.denseWeights = denseWeights;
        this.hostFloats = hostFloats;
        this.expertsHeader = expertsHeader;
        this.expertsFile = expertsFile;
        this.expertsChannel = expertsFile.getChannel();
        this.expertsDataStart = expertsDataStart;
        this.ropeCosSin = Zac1AudioCodec.buildRoPE(cfg.getMaxSeqLen(), cfg.getHeadDim(), cfg.getRopeTheta());
        int threads = Math.min(Math.max(1, cfg.getMoeRouterTopK()),
                Math.max(1, Runtime.getRuntime().availableProcessors()));
        this.expertPool = threads > 1 ? Executors.newFixedThreadPool(threads, r -> {
            Thread t = new Thread(r, "zonos3-moe-worker");
            t.setDaemon(true);
            return t;
        }) : null;

        this.gdnIndexByLayer = new int[cfg.getNLayers()];
        this.attnIndexByLayer = new int[cfg.getNLayers()];
        int gi = 0, ai = 0;
        for (int l = 0; l < cfg.getNLayers(); l++) {
            if (cfg.isGdn(l)) {
                gdnIndexByLayer[l] = gi++;
                attnIndexByLayer[l] = -1;
            } else {
                gdnIndexByLayer[l] = -1;
                attnIndexByLayer[l] = ai++;
            }
        }
        this.numGdnLayers = gi;
        this.numAttnLayers = ai;
    }

    public static Zonos3Lm load(Path artifactDir, Zonos3Config cfg) throws IOException {
        Path denseFile = artifactDir.resolve("lm_dense.safetensors");
        if (!Files.isRegularFile(denseFile)) {
            throw new IOException("ZONOS3 lm_dense.safetensors not found in " + artifactDir);
        }

        Precision prec;
        Path expertsPath;
        if (Files.isRegularFile(artifactDir.resolve("lm_experts_nvfp4.safetensors"))) {
            prec = Precision.NVFP4;
            expertsPath = artifactDir.resolve("lm_experts_nvfp4.safetensors");
        } else if (Files.isRegularFile(artifactDir.resolve("lm_experts_q8.safetensors"))) {
            prec = Precision.Q8;
            expertsPath = artifactDir.resolve("lm_experts_q8.safetensors");
        } else if (Files.isRegularFile(artifactDir.resolve("lm_experts_bf16.safetensors"))) {
            prec = Precision.BF16;
            expertsPath = artifactDir.resolve("lm_experts_bf16.safetensors");
        } else {
            throw new IOException("No lm_experts_{nvfp4|q8|bf16}.safetensors found in " + artifactDir);
        }

        log.info("Loading ZONOS3 LM dense weights from {} (experts={} @ {})...", denseFile, prec, expertsPath.getFileName());
        Map<String, INDArray> dense = new HashMap<>();
        Map<String, float[]> hostFloats = new HashMap<>();
        try (SafeTensorsReader reader = SafeTensorsReader.open(denseFile.toFile())) {
            for (String name : reader.getTensorNames()) {
                INDArray raw = reader.readTensor(name);
                INDArray f32;
                if (raw.dataType() != DataType.FLOAT) {
                    f32 = raw.castTo(DataType.FLOAT);
                    raw.close();
                } else {
                    f32 = raw;
                }
                if (shouldCacheOnHost(name)) {
                    hostFloats.put(name, f32.data().asFloat());
                    f32.close();
                } else {
                    dense.put(name, f32);
                }
            }
        }

        RandomAccessFile raf = new RandomAccessFile(expertsPath.toFile(), "r");
        SafeTensorsHeader header = SafeTensorsHeader.fromRandomAccessFile(raf);
        long dataStart = 8L + header.getHeaderSize();
        log.info("Loaded ZONOS3 LM ({} device matrices, {} host tables/vectors, {} expert tensors, precision={})",
                dense.size(), hostFloats.size(), header.getTensorCount(), prec);
        return new Zonos3Lm(cfg, prec, dense, hostFloats, header, raf, dataStart);
    }

    private static boolean shouldCacheOnHost(String name) {
        return name.equals("emb.audio0")
                || name.equals("emb.audio1")
                || name.equals("emb.text")
                || name.equals("queries")
                || name.equals("out_norm")
                || name.endsWith(".attn_norm")
                || name.endsWith(".ffn_norm")
                || name.endsWith(".conv")
                || name.endsWith(".A_log")
                || name.endsWith(".dt_bias")
                || name.endsWith(".out_weight")
                || name.endsWith(".temp_abs")
                || name.endsWith(".router_bias");
    }

    public Zonos3Config getConfig() {
        return cfg;
    }

    public Precision getPrecision() {
        return precision;
    }

    public SessionState newSession(int expectedMaxLen) {
        return new SessionState(cfg, numGdnLayers, numAttnLayers, expectedMaxLen);
    }

    /**
     * Step one token row {@code rowTokens[11]} (10 audio codebooks + 1 text token), or a
     * reference embedding {@code overrideEmb [dim]} when non-null, advancing {@code state}
     * by 1 position and returning the final normalized hidden vector {@code float[dim]}.
     */
    public float[] stepRow(SessionState state, int[] rowTokens, float[] overrideEmb) throws IOException {
        int dim = cfg.getDim();
        float eps = cfg.getNormEps();

        // 1. embed_norm
        float[] x = new float[dim];
        if (overrideEmb != null) {
            System.arraycopy(overrideEmb, 0, x, 0, dim);
        } else {
            float[] embA0 = reqFloat("emb.audio0");
            float[] embA1 = reqFloat("emb.audio1");
            float[] embT = reqFloat("emb.text");
            addRow(embA0, rowTokens[0], dim, x);
            addRow(embA1, rowTokens[1], dim, x);
            addRow(embT, rowTokens[cfg.getNCodebooks()], dim, x);
        }
        rmsNormInPlace(x, eps);

        // Block Attention Residuals bank for this row
        int nBlocks = cfg.getNumBlocks();
        int nQueries = cfg.getNumQueries();
        float[][] bank = new float[nBlocks][dim];
        float[][] bankLogits = new float[nBlocks][nQueries];
        float[] queries = reqFloat("queries"); // [nQueries, dim]

        int pos = state.position;

        // 2. 48 Transformer layers
        for (int l = 0; l < cfg.getNLayers(); l++) {
            boolean boundary = cfg.startsBlock(l);
            if (boundary) {
                int blkIdx = l / cfg.getLayersPerBlock();
                bankStore(x, bank[blkIdx], bankLogits[blkIdx], queries, nQueries, dim, eps);
            }

            float[] aIn = mixNorm(x, bank, bankLogits, queries, 2 * l, cfg.bankBeforeAttn(l),
                    reqFloat("l" + l + ".attn_norm"), eps, null);

            float[] o;
            if (cfg.isGdn(l)) {
                o = stepGdn(l, aIn, state, pos);
            } else {
                o = stepAttention(l, aIn, state, pos);
            }

            // h = o @ wo.T + (boundary ? 0 : x)
            float[] h = matvec(req("l" + l + ".wo"), o);
            if (!boundary) {
                for (int i = 0; i < dim; i++) h[i] += x[i];
            }

            float[] rstdOut = new float[1];
            float[] fIn = mixNorm(h, bank, bankLogits, queries, 2 * l + 1, cfg.bankBeforeFfn(l),
                    reqFloat("l" + l + ".ffn_norm"), eps, rstdOut);

            if (cfg.isMoe(l)) {
                x = stepLatentMoe(l, fIn, rstdOut[0], h);
            } else {
                x = stepDenseSwiGlu(l, fIn, h);
            }
        }

        state.position = pos + 1;

        // 3. Final AttnRes mix + out_norm
        return mixNorm(x, bank, bankLogits, queries, nQueries - 1, nBlocks,
                reqFloat("out_norm"), eps, null);
    }

    /** Compute softcapped text logits {@code float[textVocab]} from final hidden state. */
    public float[] computeTextLogits(float[] hidden) {
        float[] logits = matvec(req("head.text"), hidden);
        applySoftcap(logits, cfg.getLossSoftcap());
        return logits;
    }

    /** Compute softcapped 10-codebook audio logits {@code float[10][audioVocab]} from final hidden state. */
    public float[][] computeAudioLogits(float[] hidden) {
        float[] flat = matvec(req("head.audio"), hidden);
        applySoftcap(flat, cfg.getLossSoftcap());
        int nCb = cfg.getNCodebooks();
        int av = cfg.getAudioVocab();
        float[][] out = new float[nCb][av];
        for (int c = 0; c < nCb; c++) {
            System.arraycopy(flat, c * av, out[c], 0, av);
        }
        return out;
    }

    private float[] stepGdn(int layer, float[] aIn, SessionState state, int pos) {
        int gi = gdnIndexByLayer[layer];
        float[] mixed = matvec(req("l" + layer + ".gdn_in"), aIn);

        int qDim = cfg.getGdnInnerDim(); // 1536
        int vDim = cfg.getGdnValueDim(); // 3072
        int convDim = cfg.getGdnConvDim(); // 6144
        int kKernel = cfg.getGdnConvKernel(); // 4
        int qkHeads = cfg.getGdnQkHeads(); // 12
        int vHeads = cfg.getGdnVHeads(); // 24
        int hd = cfg.getGdnHeadDim(); // 128

        // Update causal conv ring buffer at slot (pos & 3)
        float[][] ring = state.gdnRing[gi];
        int ringSlot = pos & (kKernel - 1);
        System.arraycopy(mixed, 0, ring[ringSlot], 0, convDim);

        // Causal depthwise conv1d (k=4, no bias) + SiLU on first convDim channels
        float[] convW = reqFloat("l" + layer + ".conv"); // [convDim, 4]
        float[] convOut = new float[convDim];
        for (int ch = 0; ch < convDim; ch++) {
            float acc = 0.0f;
            int wOff = ch * kKernel;
            for (int ki = 0; ki < kKernel; ki++) {
                int srcPos = pos - (kKernel - 1) + ki;
                if (srcPos >= 0) {
                    acc += ring[srcPos & (kKernel - 1)][ch] * convW[wOff + ki];
                }
            }
            convOut[ch] = siluScalar(acc);
        }

        // L2-normalize q (12 heads x 128) and k (12 heads x 128)
        for (int h = 0; h < qkHeads; h++) {
            l2NormSlice(convOut, h * hd, hd, 1e-6f);
            l2NormSlice(convOut, qDim + h * hd, hd, 1e-6f);
        }

        // Compute per-head alpha and beta
        float[] aLog = reqFloat("l" + layer + ".A_log");
        float[] dtBias = reqFloat("l" + layer + ".dt_bias");
        int aOff = convDim + vDim;
        int bOff = aOff + vHeads;
        float qScale = (float) (1.0 / Math.sqrt(hd));

        float[] rawOut = new float[vDim];
        float[][] gdnS = state.gdnState[gi]; // [vHeads][hd * hd] (V-major: row v, col k)

        for (int vh = 0; vh < vHeads; vh++) {
            int kh = vh / 2;
            int qBase = kh * hd;
            int kBase = qDim + kh * hd;
            int vBase = 2 * qDim + vh * hd;

            float aVal = mixed[aOff + vh] + dtBias[vh];
            float sp = aVal > 20.0f ? aVal : (float) Math.log1p(Math.exp(aVal));
            float alpha = (float) Math.exp(-Math.exp(aLog[vh]) * sp);
            float beta = sigmoidScalar(mixed[bOff + vh]);

            float[] S = gdnS[vh];
            // 1. Decay state & compute pred = S @ k
            for (int vi = 0; vi < hd; vi++) {
                int rowOff = vi * hd;
                float pred = 0.0f;
                for (int ki = 0; ki < hd; ki++) {
                    float sv = S[rowOff + ki] * alpha;
                    S[rowOff + ki] = sv;
                    pred += sv * convOut[kBase + ki];
                }
                float delta = beta * (convOut[vBase + vi] - pred);
                float outVal = 0.0f;
                for (int ki = 0; ki < hd; ki++) {
                    float sv = S[rowOff + ki] + delta * convOut[kBase + ki];
                    S[rowOff + ki] = sv;
                    outVal += sv * convOut[qBase + ki];
                }
                rawOut[vh * hd + vi] = outVal * qScale;
            }
        }

        // Per-head RMSNorm * out_weight * silu(z)
        float[] outW = reqFloat("l" + layer + ".out_weight"); // [hd]
        int zOff = convDim;
        for (int vh = 0; vh < vHeads; vh++) {
            int base = vh * hd;
            float ss = 0.0f;
            for (int d = 0; d < hd; d++) {
                float v = rawOut[base + d];
                ss += v * v;
            }
            float rstd = (float) (1.0 / Math.sqrt(ss / hd + cfg.getNormEps()));
            for (int d = 0; d < hd; d++) {
                rawOut[base + d] = rawOut[base + d] * rstd * outW[d] * siluScalar(mixed[zOff + base + d]);
            }
        }
        return rawOut;
    }

    private float[] stepAttention(int layer, float[] aIn, SessionState state, int pos) {
        int ai = attnIndexByLayer[layer];
        int nHeads = cfg.getNHeads();
        int nKv = cfg.getNKvHeads();
        int hd = cfg.getHeadDim();
        int halfHd = hd / 2;
        int groupSize = nHeads / nKv;

        float[] raw = matvec(req("l" + layer + ".attn_in"), aIn);
        float[] tempAbs = reqFloat("l" + layer + ".temp_abs");
        float[] ropeCos = ropeCosSin[0];
        float[] ropeSin = ropeCosSin[1];
        int ropeBase = pos * halfHd;

        // Prepare Q (RMSNorm * tempAbs + RoPE)
        float[][] q = new float[nHeads][hd];
        for (int h = 0; h < nHeads; h++) {
            int base = h * hd;
            float r = rmsInv(raw, base, hd, 1e-6f) * tempAbs[h];
            applyInterleavedRope(raw, base, r, ropeCos, ropeSin, ropeBase, q[h], hd);
        }

        // Prepare K (RMSNorm + RoPE) and V, store in KV cache
        float[][] kCur = new float[nKv][hd];
        float[][] vCur = new float[nKv][hd];
        int kStart = nHeads * hd;
        int vStart = (nHeads + nKv) * hd;
        for (int kh = 0; kh < nKv; kh++) {
            int kb = kStart + kh * hd;
            float r = rmsInv(raw, kb, hd, 1e-6f);
            applyInterleavedRope(raw, kb, r, ropeCos, ropeSin, ropeBase, kCur[kh], hd);
            System.arraycopy(raw, vStart + kh * hd, vCur[kh], 0, hd);
        }

        ensureKvCapacity(state, ai, pos);
        state.kvCacheK[ai][pos] = kCur;
        state.kvCacheV[ai][pos] = vCur;

        // Causal GQA attention over [0..pos] + head sigmoid gate
        int gateStart = (nHeads + 2 * nKv) * hd;
        float scale = (float) (1.0 / Math.sqrt(hd));
        float[] out = new float[nHeads * hd];
        float[] scores = new float[pos + 1];

        for (int h = 0; h < nHeads; h++) {
            int kh = h / groupSize;
            float[] qh = q[h];
            float maxS = Float.NEGATIVE_INFINITY;
            for (int t = 0; t <= pos; t++) {
                float[] kt = state.kvCacheK[ai][t][kh];
                float dot = 0.0f;
                for (int d = 0; d < hd; d++) dot += qh[d] * kt[d];
                float sc = dot * scale;
                scores[t] = sc;
                if (sc > maxS) maxS = sc;
            }
            float sumE = 0.0f;
            for (int t = 0; t <= pos; t++) {
                float e = (float) Math.exp(scores[t] - maxS);
                scores[t] = e;
                sumE += e;
            }
            float gate = sigmoidScalar(raw[gateStart + h]) / sumE;
            int outOff = h * hd;
            for (int t = 0; t <= pos; t++) {
                float w = scores[t] * gate;
                float[] vt = state.kvCacheV[ai][t][kh];
                for (int d = 0; d < hd; d++) out[outOff + d] += w * vt[d];
            }
        }
        return out;
    }

    private float[] stepDenseSwiGlu(int layer, float[] fIn, float[] residual) {
        float[] u = matvec(req("l" + layer + ".ffn_in"), fIn); // [2 * ffnHidden], interleaved (up, gate)
        int hidden = cfg.getFfnHidden();
        float[] g = new float[hidden];
        for (int i = 0; i < hidden; i++) {
            float up = u[2 * i];
            float gate = u[2 * i + 1];
            g[i] = up * siluScalar(gate);
        }
        float[] out = matvec(req("l" + layer + ".ffn_out"), g);
        for (int i = 0; i < out.length; i++) out[i] += residual[i];
        return out;
    }

    private float[] stepLatentMoe(int layer, float[] fIn, float rstd, float[] residual) throws IOException {
        int latent = cfg.getRoutedDim(); // 640
        int numExperts = cfg.getMoeNumExperts(); // 256
        int topK = cfg.getMoeRouterTopK(); // 8
        int expertHidden = cfg.getExpertHidden(); // 2560

        float[] raw = matvec(req("l" + layer + ".ffn_in"), fIn); // [latent + numExperts]
        float[] xLatent = Arrays.copyOfRange(raw, 0, latent);
        float[] bias = reqFloat("l" + layer + ".router_bias");

        // Top-k routing: select by logit - bias, softmax over unbiased logits
        float[] biased = new float[numExperts];
        float[] unbiased = new float[numExperts];
        for (int e = 0; e < numExperts; e++) {
            float lgt = raw[latent + e] * rstd;
            unbiased[e] = lgt;
            biased[e] = lgt - bias[e];
        }
        int[] topIds = new int[topK];
        float[] topLogits = new float[topK];
        for (int k = 0; k < topK; k++) {
            int bestE = 0;
            float bestVal = Float.NEGATIVE_INFINITY;
            for (int e = 0; e < numExperts; e++) {
                if (biased[e] > bestVal) {
                    bestVal = biased[e];
                    bestE = e;
                }
            }
            topIds[k] = bestE;
            topLogits[k] = unbiased[bestE];
            biased[bestE] = Float.NEGATIVE_INFINITY;
        }
        float maxL = Float.NEGATIVE_INFINITY;
        for (float v : topLogits) if (v > maxL) maxL = v;
        float sumW = 0.0f;
        float[] topWeights = new float[topK];
        for (int k = 0; k < topK; k++) {
            topWeights[k] = (float) Math.exp(topLogits[k] - maxL);
            sumW += topWeights[k];
        }
        for (int k = 0; k < topK; k++) topWeights[k] /= sumW;

        // Evaluate ONLY the 8 selected experts on-demand from quantized safetensors (in parallel)
        float[] y = new float[latent];
        if (expertPool != null && topK > 1) {
            @SuppressWarnings("unchecked")
            Future<float[]>[] futures = new Future[topK];
            for (int k = 0; k < topK; k++) {
                final int e = topIds[k];
                final float w = topWeights[k];
                futures[k] = expertPool.submit(() -> {
                    float[] act = new float[expertHidden];
                    float[] partialY = new float[latent];
                    evalExpert(layer, e, xLatent, latent, expertHidden, act, partialY, w);
                    return partialY;
                });
            }
            for (int k = 0; k < topK; k++) {
                try {
                    float[] partialY = futures[k].get();
                    for (int m = 0; m < latent; m++) {
                        y[m] += partialY[m];
                    }
                } catch (InterruptedException ie) {
                    Thread.currentThread().interrupt();
                    throw new IOException("Interrupted during ZONOS3 MoE expert evaluation", ie);
                } catch (ExecutionException ee) {
                    Throwable cause = ee.getCause();
                    if (cause instanceof IOException) {
                        throw (IOException) cause;
                    }
                    throw new IOException("ZONOS3 MoE expert evaluation failed", cause);
                }
            }
        } else {
            float[] act = new float[expertHidden];
            for (int k = 0; k < topK; k++) {
                evalExpert(layer, topIds[k], xLatent, latent, expertHidden, act, y, topWeights[k]);
            }
        }

        // latent_up: [dim, latent]
        float[] out = matvec(req("l" + layer + ".latent_up"), y);
        for (int i = 0; i < out.length; i++) out[i] += residual[i];
        return out;
    }

    private void evalExpert(int layer, int expertId, float[] xLatent, int latent, int expertHidden,
                            float[] actBuf, float[] yAccum, float routeWeight) throws IOException {
        if (precision == Precision.Q8) {
            byte[] w13q = readExpertSliceBytes("l" + layer + ".w13.q", expertId);
            float[] w13s = readExpertSliceFloats("l" + layer + ".w13.s", expertId);
            for (int i = 0; i < expertHidden; i++) {
                int upOff = (2 * i) * latent;
                int gateOff = (2 * i + 1) * latent;
                float upDot = 0.0f, gateDot = 0.0f;
                for (int c = 0; c < latent; c++) {
                    float xv = xLatent[c];
                    upDot += w13q[upOff + c] * xv;
                    gateDot += w13q[gateOff + c] * xv;
                }
                float up = upDot * w13s[2 * i];
                float gate = gateDot * w13s[2 * i + 1];
                actBuf[i] = up * siluScalar(gate);
            }

            byte[] w2q = readExpertSliceBytes("l" + layer + ".w2.q", expertId);
            float[] w2s = readExpertSliceFloats("l" + layer + ".w2.s", expertId);
            for (int m = 0; m < latent; m++) {
                int rowOff = m * expertHidden;
                float dot = 0.0f;
                for (int i = 0; i < expertHidden; i++) {
                    dot += w2q[rowOff + i] * actBuf[i];
                }
                yAccum[m] += routeWeight * dot * w2s[m];
            }
        } else if (precision == Precision.NVFP4) {
            byte[] w13p = readExpertSliceBytes("l" + layer + ".w13.packed", expertId);
            byte[] w13bs = readExpertSliceBytes("l" + layer + ".w13.block_scale", expertId);
            float w13gs = readExpertSliceFloatScalar("l" + layer + ".w13.global_scale", expertId);

            int packedCols13 = latent / 2;
            int scaleCols13 = latent / 16;
            for (int i = 0; i < expertHidden; i++) {
                float up = nvfp4DotRow(w13p, w13bs, 2 * i, packedCols13, scaleCols13, xLatent) * w13gs;
                float gate = nvfp4DotRow(w13p, w13bs, 2 * i + 1, packedCols13, scaleCols13, xLatent) * w13gs;
                actBuf[i] = up * siluScalar(gate);
            }

            byte[] w2p = readExpertSliceBytes("l" + layer + ".w2.packed", expertId);
            byte[] w2bs = readExpertSliceBytes("l" + layer + ".w2.block_scale", expertId);
            float w2gs = readExpertSliceFloatScalar("l" + layer + ".w2.global_scale", expertId);

            int packedCols2 = expertHidden / 2;
            int scaleCols2 = expertHidden / 16;
            for (int m = 0; m < latent; m++) {
                float val = nvfp4DotRow(w2p, w2bs, m, packedCols2, scaleCols2, actBuf) * w2gs;
                yAccum[m] += routeWeight * val;
            }
        } else {
            // BF16 fallback
            float[] w13 = readExpertSliceBf16AsFloats("l" + layer + ".w13", expertId);
            for (int i = 0; i < expertHidden; i++) {
                int upOff = (2 * i) * latent;
                int gateOff = (2 * i + 1) * latent;
                float up = 0.0f, gate = 0.0f;
                for (int c = 0; c < latent; c++) {
                    float xv = xLatent[c];
                    up += w13[upOff + c] * xv;
                    gate += w13[gateOff + c] * xv;
                }
                actBuf[i] = up * siluScalar(gate);
            }
            float[] w2 = readExpertSliceBf16AsFloats("l" + layer + ".w2", expertId);
            for (int m = 0; m < latent; m++) {
                int rowOff = m * expertHidden;
                float dot = 0.0f;
                for (int i = 0; i < expertHidden; i++) dot += w2[rowOff + i] * actBuf[i];
                yAccum[m] += routeWeight * dot;
            }
        }
    }

    private static float nvfp4DotRow(byte[] packed, byte[] blockScale, int row,
                                     int packedCols, int scaleCols, float[] x) {
        int pOff = row * packedCols;
        int sOff = row * scaleCols;
        float total = 0.0f;
        for (int g = 0; g < scaleCols; g++) {
            float scale = FP8_E4M3_LUT[blockScale[sOff + g] & 0xFF];
            int pb = pOff + g * 8;
            int xb = g * 16;
            float groupDot = 0.0f;
            for (int bi = 0; bi < 8; bi++) {
                int u = packed[pb + bi] & 0xFF;
                groupDot += FP4_E2M1_LUT[u & 0xF] * x[xb + 2 * bi];
                groupDot += FP4_E2M1_LUT[(u >>> 4) & 0xF] * x[xb + 2 * bi + 1];
            }
            total += groupDot * scale;
        }
        return total;
    }

    private void readFullyAt(long offset, byte[] buf) throws IOException {
        ByteBuffer bb = ByteBuffer.wrap(buf);
        long pos = offset;
        while (bb.hasRemaining()) {
            int r = expertsChannel.read(bb, pos);
            if (r < 0) {
                throw new EOFException("Unexpected EOF reading ZONOS3 expert tensor at offset " + pos);
            }
            pos += r;
        }
    }

    private byte[] readExpertSliceBytes(String tensorName, int expertId) throws IOException {
        SafeTensorsHeader.TensorInfo info = requireExpertInfo(tensorName);
        long totalLen = info.getDataLength();
        long numExperts = info.getShape()[0];
        int sliceBytes = (int) (totalLen / numExperts);
        byte[] buf = new byte[sliceBytes];
        long offset = expertsDataStart + info.getDataStart() + (long) expertId * sliceBytes;
        readFullyAt(offset, buf);
        return buf;
    }

    private float[] readExpertSliceFloats(String tensorName, int expertId) throws IOException {
        byte[] raw = readExpertSliceBytes(tensorName, expertId);
        int count = raw.length / 4;
        float[] out = new float[count];
        ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(out);
        return out;
    }

    private float readExpertSliceFloatScalar(String tensorName, int expertId) throws IOException {
        SafeTensorsHeader.TensorInfo info = requireExpertInfo(tensorName);
        if (info.getShape().length == 0 || info.getDataLength() == 4) {
            byte[] raw = new byte[4];
            readFullyAt(expertsDataStart + info.getDataStart(), raw);
            return ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).getFloat();
        }
        float[] arr = readExpertSliceFloats(tensorName, expertId);
        return arr[0];
    }

    private float[] readExpertSliceBf16AsFloats(String tensorName, int expertId) throws IOException {
        byte[] raw = readExpertSliceBytes(tensorName, expertId);
        int count = raw.length / 2;
        float[] out = new float[count];
        for (int i = 0; i < count; i++) {
            int bits = ((raw[2 * i + 1] & 0xFF) << 24) | ((raw[2 * i] & 0xFF) << 16);
            out[i] = Float.intBitsToFloat(bits);
        }
        return out;
    }

    private SafeTensorsHeader.TensorInfo requireExpertInfo(String name) {
        SafeTensorsHeader.TensorInfo info = expertsHeader.getTensorInfo(name);
        if (info == null) {
            throw new IllegalStateException("Missing ZONOS3 expert tensor: " + name);
        }
        return info;
    }

    // ---- Block Attention Residuals helpers
    private static void bankStore(float[] x, float[] bankSlot, float[] bankLogitsSlot,
                                  float[] queries, int nQueries, int dim, float eps) {
        System.arraycopy(x, 0, bankSlot, 0, dim);
        float invRms = rmsInv(x, 0, dim, eps);
        for (int q = 0; q < nQueries; q++) {
            int qOff = q * dim;
            float dot = 0.0f;
            for (int i = 0; i < dim; i++) dot += x[i] * queries[qOff + i];
            bankLogitsSlot[q] = dot * invRms;
        }
    }

    static float[] mixNorm(float[] partial, float[][] bank, float[][] bankLogits,
                           float[] queries, int qIdx, int nCompleted,
                           float[] gain, float eps, float[] rstdOut) {
        int dim = partial.length;
        int totalSources = nCompleted + 1;
        float[] logits = new float[totalSources];
        float maxL = Float.NEGATIVE_INFINITY;
        for (int b = 0; b < nCompleted; b++) {
            logits[b] = bankLogits[b][qIdx];
            if (logits[b] > maxL) maxL = logits[b];
        }
        // Partial source logit
        float partialInvRms = rmsInv(partial, 0, dim, eps);
        int qOff = qIdx * dim;
        float pDot = 0.0f;
        for (int i = 0; i < dim; i++) pDot += partial[i] * queries[qOff + i];
        logits[nCompleted] = pDot * partialInvRms;
        if (logits[nCompleted] > maxL) maxL = logits[nCompleted];

        float sumE = 0.0f;
        for (int s = 0; s < totalSources; s++) {
            logits[s] = (float) Math.exp(logits[s] - maxL);
            sumE += logits[s];
        }
        float invSum = 1.0f / sumE;

        float[] mixed = new float[dim];
        for (int b = 0; b < nCompleted; b++) {
            float w = logits[b] * invSum;
            float[] src = bank[b];
            for (int i = 0; i < dim; i++) mixed[i] += w * src[i];
        }
        float pw = logits[nCompleted] * invSum;
        for (int i = 0; i < dim; i++) mixed[i] += pw * partial[i];

        float rstd = rmsInv(mixed, 0, dim, eps);
        for (int i = 0; i < dim; i++) {
            mixed[i] = mixed[i] * rstd * gain[i];
        }
        // MoE router rstd is the RMS factor of the normalized+gained f_in output (zonos3/kernels/attnres.py)
        if (rstdOut != null) {
            rstdOut[0] = rmsInv(mixed, 0, dim, eps);
        }
        return mixed;
    }

    private static void ensureKvCapacity(SessionState state, int ai, int pos) {
        if (pos < state.kvCacheK[ai].length) return;
        int newCap = Math.max(pos + 256, state.kvCacheK[ai].length * 2);
        state.kvCacheK[ai] = Arrays.copyOf(state.kvCacheK[ai], newCap);
        state.kvCacheV[ai] = Arrays.copyOf(state.kvCacheV[ai], newCap);
    }

    private static float[] matvec(INDArray weightOutIn, float[] x) {
        INDArray xVec = Nd4j.create(x, new long[]{x.length, 1}, DataType.FLOAT);
        try {
            INDArray res = weightOutIn.mmul(xVec);
            try {
                return res.data().asFloat();
            } finally {
                res.close();
            }
        } finally {
            xVec.close();
        }
    }

    private static void addRow(float[] flatTable, int rowIdx, int dim, float[] accum) {
        int numRows = flatTable.length / dim;
        int clamped = Math.max(0, Math.min(numRows - 1, rowIdx));
        int off = clamped * dim;
        for (int i = 0; i < dim; i++) {
            accum[i] += flatTable[off + i];
        }
    }

    private static void applyInterleavedRope(float[] src, int base, float scale,
                                             float[] cos, float[] sin, int ropeBase, float[] dst, int hd) {
        int half = hd / 2;
        for (int p = 0; p < half; p++) {
            float c = cos[ropeBase + p];
            float s = sin[ropeBase + p];
            float x0 = src[base + 2 * p] * scale;
            float x1 = src[base + 2 * p + 1] * scale;
            dst[2 * p] = x0 * c - x1 * s;
            dst[2 * p + 1] = x0 * s + x1 * c;
        }
    }

    private static float rmsInv(float[] x, int off, int len, float eps) {
        float ss = 0.0f;
        for (int i = 0; i < len; i++) {
            float v = x[off + i];
            ss += v * v;
        }
        return (float) (1.0 / Math.sqrt(ss / len + eps));
    }

    private static void rmsNormInPlace(float[] x, float eps) {
        float r = rmsInv(x, 0, x.length, eps);
        for (int i = 0; i < x.length; i++) x[i] *= r;
    }

    private static void l2NormSlice(float[] arr, int off, int len, float eps) {
        float ss = 0.0f;
        for (int i = 0; i < len; i++) {
            float v = arr[off + i];
            ss += v * v;
        }
        float inv = (float) (1.0 / Math.sqrt(ss + eps));
        for (int i = 0; i < len; i++) arr[off + i] *= inv;
    }

    private static float sigmoidScalar(float x) {
        return (float) (1.0 / (1.0 + Math.exp(-x)));
    }

    private static float siluScalar(float x) {
        return x * sigmoidScalar(x);
    }

    private static void applySoftcap(float[] logits, float cap) {
        if (cap <= 0.0f) return;
        float invCap = 1.0f / cap;
        for (int i = 0; i < logits.length; i++) {
            logits[i] = cap * (float) Math.tanh(logits[i] * invCap);
        }
    }

    private INDArray req(String name) {
        INDArray w = denseWeights.get(name);
        if (w == null) {
            throw new IllegalStateException("Missing ZONOS3 dense LM tensor: " + name);
        }
        return w;
    }

    private float[] reqFloat(String name) {
        float[] w = hostFloats.get(name);
        if (w == null) {
            throw new IllegalStateException("Missing ZONOS3 host LM tensor: " + name);
        }
        return w;
    }

    @Override
    public void close() throws IOException {
        if (expertPool != null) {
            expertPool.shutdownNow();
        }
        for (INDArray w : denseWeights.values()) {
            try { w.close(); } catch (Exception ignored) { }
        }
        denseWeights.clear();
        hostFloats.clear();
        expertsFile.close();
    }
}
