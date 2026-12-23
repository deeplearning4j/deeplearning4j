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
import org.eclipse.deeplearning4j.safetensors.SafeTensorsReader;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Native ND4J implementation of Zyphra ZONOS3-Small's reference compressor
 * ({@code refcomp.safetensors}): maps 15 Hz {@code [F, 1024]} wave-encoder latents into
 * compressed {@code [ceil(F/x), 2560]} LM prompt embedding rows ({@code x=4} for ASR, {@code x=2} for TTS).
 */
@Slf4j
public class Zonos3Refcomp implements AutoCloseable {

    private final Map<String, INDArray> weights;
    private final int numLayers;
    private final int headDim;
    private final int maxGroupX;
    private final float normEps;

    private Zonos3Refcomp(Map<String, INDArray> weights, int numLayers, int headDim, int maxGroupX, float normEps) {
        this.weights = weights;
        this.numLayers = numLayers;
        this.headDim = headDim;
        this.maxGroupX = maxGroupX;
        this.normEps = normEps;
    }

    public static Zonos3Refcomp load(Path fileOrDir, Zonos3Config cfg) throws IOException {
        Path file = Files.isDirectory(fileOrDir)
                ? fileOrDir.resolve("refcomp.safetensors")
                : fileOrDir;
        if (!Files.isRegularFile(file)) {
            throw new IOException("ZONOS3 refcomp.safetensors not found: " + file);
        }
        log.info("Loading ZONOS3 Refcomp from {}...", file);
        Map<String, INDArray> weights = new LinkedHashMap<>();
        try (SafeTensorsReader reader = SafeTensorsReader.open(file.toFile())) {
            for (String name : reader.getTensorNames()) {
                INDArray raw = reader.readTensor(name);
                if (raw.dataType() != DataType.FLOAT) {
                    INDArray f32 = raw.castTo(DataType.FLOAT);
                    raw.close();
                    weights.put(name, f32);
                } else {
                    weights.put(name, raw);
                }
            }
        }
        int layers = 0;
        while (weights.containsKey("enc.layers." + layers + ".wqkv.weight")) {
            layers++;
        }
        log.info("Loaded ZONOS3 Refcomp ({} tensors, {} encoder layers)", weights.size(), layers);
        return new Zonos3Refcomp(weights, layers, cfg.getRefcompEncHeadDim(), cfg.getRefcompX(), cfg.getNormEps());
    }

    /**
     * Compress a single clip's 15 Hz latents {@code z [F, 1024]} with compression factor {@code groupX}
     * ({@code 4} for ASR, {@code 2} for TTS) into LM embedding override rows {@code [ceil(F/groupX), 2560]}.
     */
    public INDArray compress(INDArray zFL, int groupX) {
        int numFrames = (int) zFL.size(0);
        int dimOut = (int) req("proj.weight").size(0);
        if (numFrames == 0) {
            return Nd4j.zeros(DataType.FLOAT, 0, dimOut);
        }

        int numGroups = (numFrames + groupX - 1) / groupX;
        int[][] frameIndex = buildFrameIndex(numFrames, groupX, maxGroupX);

        // 1. Direct linear projection of grouped latents: proj(group_frames(z, fi, X))
        INDArray groupedZ = groupFrames(zFL, frameIndex, maxGroupX); // [G, X * 1024]
        INDArray directProj = Zac1AudioCodec.linear(groupedZ, req("proj.weight"), weights.get("proj.bias"));
        groupedZ.close();

        // 2. 16-layer bidirectional RoPE transformer encoder
        INDArray encOut = runEncoder(zFL, frameIndex, numFrames);
        directProj.addi(encOut);
        encOut.close();
        return directProj;
    }

    private INDArray runEncoder(INDArray z, int[][] frameIndex, int numFrames) {
        INDArray inNorm = rmsNorm(z, req("enc.in_norm.weight"), normEps);
        INDArray h = Zac1AudioCodec.linear(inNorm, req("enc.w_in.weight"), null);
        inNorm.close();

        int encDim = (int) h.size(1);
        int numHeads = encDim / headDim;
        float[][] rope = Zac1AudioCodec.buildRoPE(numFrames, headDim, 10000.0);

        for (int i = 0; i < numLayers; i++) {
            String p = "enc.layers." + i + ".";
            INDArray a = rmsNorm(h, req(p + "attention_norm.weight"), normEps);
            INDArray qkv = Zac1AudioCodec.linear(a, req(p + "wqkv.weight"), null); // [F, 3 * encDim]
            a.close();

            INDArray tempAbs = Transforms.abs(req(p + "temp"), true);
            INDArray attnOut = bidirectionalRopeAttention(qkv, numHeads, headDim, tempAbs, rope[0], rope[1]);
            qkv.close();
            tempAbs.close();

            INDArray wo = Zac1AudioCodec.linear(attnOut, req(p + "wo.weight"), null);
            attnOut.close();
            h.addi(wo);
            wo.close();

            INDArray fn = rmsNorm(h, req(p + "ffn_norm.weight"), normEps);
            INDArray w13Out = Zac1AudioCodec.linear(fn, req(p + "w13.weight"), null);
            fn.close();

            // Chunk(2, dim=-1): ag * silu(g)
            long half = w13Out.size(1) / 2;
            INDArray ag = w13Out.get(org.nd4j.linalg.indexing.NDArrayIndex.all(),
                    org.nd4j.linalg.indexing.NDArrayIndex.interval(0, half));
            INDArray g = w13Out.get(org.nd4j.linalg.indexing.NDArrayIndex.all(),
                    org.nd4j.linalg.indexing.NDArrayIndex.interval(half, 2 * half));
            INDArray gAct = silu(g);
            INDArray swiglu = ag.mul(gAct);
            gAct.close();
            w13Out.close();

            INDArray w2 = Zac1AudioCodec.linear(swiglu, req(p + "w2.weight"), null);
            swiglu.close();
            h.addi(w2);
            w2.close();
        }

        INDArray outNormed = rmsNorm(h, req("enc.out_norm.weight"), normEps);
        h.close();
        INDArray grouped = groupFrames(outNormed, frameIndex, maxGroupX);
        outNormed.close();

        INDArray p1 = Zac1AudioCodec.linear(grouped, req("enc.proj1.weight"), null);
        grouped.close();
        INDArray p1Act = Zac1AudioCodec.gelu(p1);
        p1.close();
        INDArray p2 = Zac1AudioCodec.linear(p1Act, req("enc.proj2.weight"), null);
        p1Act.close();
        return p2;
    }

    private static INDArray bidirectionalRopeAttention(INDArray qkvF3D, int heads, int headDim,
                                                       INDArray tempAbs, float[] ropeCos, float[] ropeSin) {
        int f = (int) qkvF3D.size(0);
        int d = heads * headDim;
        int stride = 3 * d;
        float[] qkv = Zac1AudioCodec.toRowMajorFloatArray(qkvF3D);
        float[] temps = Zac1AudioCodec.toRowMajorFloatArray(tempAbs);
        int halfHd = headDim / 2;
        float scale = (float) (1.0 / Math.sqrt(headDim));

        float[] q = new float[heads * f * headDim];
        float[] k = new float[heads * f * headDim];
        float[] v = new float[heads * f * headDim];

        for (int pos = 0; pos < f; pos++) {
            int rowBase = pos * stride;
            int ropeBase = pos * halfHd;
            for (int h = 0; h < heads; h++) {
                int dst = (h * f + pos) * headDim;
                int qb = rowBase + h * headDim;
                int kb = rowBase + d + h * headDim;
                int vb = rowBase + 2 * d + h * headDim;

                float qss = 0.0f, kss = 0.0f;
                for (int dd = 0; dd < headDim; dd++) {
                    float qv = qkv[qb + dd];
                    float kv = qkv[kb + dd];
                    qss += qv * qv;
                    kss += kv * kv;
                }
                float qr = (float) (1.0 / Math.sqrt(qss / headDim + 1e-6)) * temps[h];
                float kr = (float) (1.0 / Math.sqrt(kss / headDim + 1e-6));

                for (int p = 0; p < halfHd; p++) {
                    float c = ropeCos[ropeBase + p];
                    float s = ropeSin[ropeBase + p];
                    int i0 = 2 * p, i1 = i0 + 1;
                    float q0 = qkv[qb + i0] * qr, q1 = qkv[qb + i1] * qr;
                    q[dst + i0] = q0 * c - q1 * s;
                    q[dst + i1] = q0 * s + q1 * c;
                    float k0 = qkv[kb + i0] * kr, k1 = qkv[kb + i1] * kr;
                    k[dst + i0] = k0 * c - k1 * s;
                    k[dst + i1] = k0 * s + k1 * c;
                    v[dst + i0] = qkv[vb + i0];
                    v[dst + i1] = qkv[vb + i1];
                }
            }
        }

        float[] out = new float[f * d];
        float[] scores = new float[f];
        for (int h = 0; h < heads; h++) {
            int headOff = h * f * headDim;
            for (int qi = 0; qi < f; qi++) {
                int qOff = headOff + qi * headDim;
                float maxS = Float.NEGATIVE_INFINITY;
                for (int ki = 0; ki < f; ki++) {
                    int kOff = headOff + ki * headDim;
                    float dot = 0.0f;
                    for (int dd = 0; dd < headDim; dd++) dot += q[qOff + dd] * k[kOff + dd];
                    float sc = dot * scale;
                    scores[ki] = sc;
                    if (sc > maxS) maxS = sc;
                }
                float sumE = 0.0f;
                for (int ki = 0; ki < f; ki++) {
                    float e = (float) Math.exp(scores[ki] - maxS);
                    scores[ki] = e;
                    sumE += e;
                }
                float inv = 1.0f / sumE;
                int outOff = qi * d + h * headDim;
                for (int ki = 0; ki < f; ki++) {
                    float w = scores[ki] * inv;
                    int vOff = headOff + ki * headDim;
                    for (int dd = 0; dd < headDim; dd++) out[outOff + dd] += w * v[vOff + dd];
                }
            }
        }
        return Nd4j.create(out, new long[]{f, d}, DataType.FLOAT);
    }

    private static int[][] buildFrameIndex(int numFrames, int x, int maxX) {
        int groups = (numFrames + x - 1) / x;
        int[][] fi = new int[groups][maxX];
        for (int g = 0; g < groups; g++) {
            for (int k = 0; k < maxX; k++) {
                int idx = g * x + k;
                fi[g][k] = (k < x && idx < numFrames) ? idx : -1;
            }
        }
        return fi;
    }

    private static INDArray groupFrames(INDArray srcFD, int[][] frameIndex, int maxX) {
        int groups = frameIndex.length;
        int d = (int) srcFD.size(1);
        float[] src = Zac1AudioCodec.toRowMajorFloatArray(srcFD);
        float[] out = new float[groups * maxX * d];
        for (int g = 0; g < groups; g++) {
            for (int k = 0; k < maxX; k++) {
                int idx = frameIndex[g][k];
                if (idx >= 0) {
                    System.arraycopy(src, idx * d, out, (g * maxX + k) * d, d);
                }
            }
        }
        return Nd4j.create(out, new long[]{groups, (long) maxX * d}, DataType.FLOAT);
    }

    static INDArray rmsNorm(INDArray x, INDArray weight, float eps) {
        INDArray sq = x.mul(x);
        INDArray sqMean = sq.mean(true, -1);
        INDArray sqEps = sqMean.add(eps);
        INDArray rstd = Transforms.pow(sqEps, -0.5, false);
        INDArray normed = x.mul(rstd);
        sq.close();
        sqMean.close();
        if (rstd != sqEps) {
            rstd.close();
        }
        sqEps.close();
        if (weight != null) {
            normed.muliRowVector(weight);
        }
        return normed;
    }

    static INDArray silu(INDArray x) {
        INDArray sig = Transforms.sigmoid(x, true);
        INDArray out = x.mul(sig);
        sig.close();
        return out;
    }

    private INDArray req(String name) {
        INDArray w = weights.get(name);
        if (w == null) {
            throw new IllegalStateException("Missing ZONOS3 refcomp tensor: " + name);
        }
        return w;
    }

    @Override
    public void close() {
        for (INDArray w : weights.values()) {
            try { w.close(); } catch (Exception ignored) { }
        }
        weights.clear();
    }
}
