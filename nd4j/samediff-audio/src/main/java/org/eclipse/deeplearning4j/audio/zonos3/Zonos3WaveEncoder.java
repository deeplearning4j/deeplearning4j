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
import org.eclipse.deeplearning4j.audio.synthesis.AudioResampler;
import org.eclipse.deeplearning4j.safetensors.SafeTensorsReader;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Native ND4J implementation of Zyphra ZONOS3-Small's trained wave encoder
 * ({@code wave_encoder.safetensors}): maps mono 44.1 kHz PCM waveforms directly to
 * 15 Hz {@code [F, 1024]} acoustic latents for ASR, speech translation, audio QA, and
 * voice-reference conditioning.
 */
@Slf4j
public class Zonos3WaveEncoder implements AutoCloseable {

    private static final float LN_EPS = 1e-5f;
    private static final double ROPE_THETA = 10000.0;

    private static final class StageSpec {
        final String prefix;
        final int heads;
        final int layers;
        final int context;
        final int lookahead;
        final int mergeAfter;

        StageSpec(String prefix, int heads, int layers, int context, int lookahead, int mergeAfter) {
            this.prefix = prefix;
            this.heads = heads;
            this.layers = layers;
            this.context = context;
            this.lookahead = lookahead;
            this.mergeAfter = mergeAfter;
        }
    }

    private final int sampleRate;
    private final int internalSampleRate;
    private final int frameSamples;
    private final int internalFrameSamples;
    private final int patchSamples;
    private final List<StageSpec> stages;
    private final Map<String, INDArray> weights;

    private Zonos3WaveEncoder(int sampleRate, int internalSampleRate, int frameSamples,
                              int internalFrameSamples, int patchSamples,
                              List<StageSpec> stages, Map<String, INDArray> weights) {
        this.sampleRate = sampleRate;
        this.internalSampleRate = internalSampleRate;
        this.frameSamples = frameSamples;
        this.internalFrameSamples = internalFrameSamples;
        this.patchSamples = patchSamples;
        this.stages = stages;
        this.weights = weights;
    }

    public static Zonos3WaveEncoder load(Path fileOrDir) throws IOException {
        Path file = Files.isDirectory(fileOrDir)
                ? fileOrDir.resolve("wave_encoder.safetensors")
                : fileOrDir;
        if (!Files.isRegularFile(file)) {
            throw new IOException("ZONOS3 wave_encoder.safetensors not found: " + file);
        }
        log.info("Loading ZONOS3 WaveEncoder from {}...", file);
        Map<String, INDArray> weights = new LinkedHashMap<>();
        int sr = Zonos3Config.SAMPLE_RATE;
        int isr = Zonos3Config.INTERNAL_SAMPLE_RATE;
        int frameSamples = Zonos3Config.SAMPLES_PER_FRAME;
        int internalFrameSamples = Zonos3Config.INTERNAL_SAMPLES_PER_FRAME;
        int patchSamples = 92;
        int lookahead = 4;
        List<StageSpec> stages = new ArrayList<>();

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
            Map<String, String> meta = reader.getHeader().getMetadata();
            if (meta != null && meta.containsKey("layout")) {
                JsonNode layout = new ObjectMapper().readTree(meta.get("layout"));
                sr = layout.path("sample_rate").asInt(sr);
                isr = layout.path("internal_sample_rate").asInt(isr);
                frameSamples = layout.path("frame_samples").asInt(frameSamples);
                internalFrameSamples = layout.path("internal_frame_samples").asInt(internalFrameSamples);
                patchSamples = layout.path("patch_samples").asInt(patchSamples);
                lookahead = layout.path("lookahead").asInt(lookahead);
                for (JsonNode st : layout.path("stages")) {
                    String prefix = st.get("prefix").asText();
                    int layerCount = countLayers(weights, prefix);
                    stages.add(new StageSpec(
                            prefix,
                            st.get("heads").asInt(),
                            layerCount,
                            st.get("context").asInt(),
                            lookahead,
                            st.get("merge_after").asInt(1)
                    ));
                }
            }
        }

        if (stages.isEmpty()) {
            // Default ZONOS3-Small 6-stage layout fallback
            int[] heads = {8, 12, 12, 12, 12, 20};
            int[] ctx = {480, 480, 480, 480, 300, 150};
            for (int i = 0; i < heads.length; i++) {
                String p = "stages." + i;
                int lc = countLayers(weights, p);
                if (lc > 0) {
                    stages.add(new StageSpec(p, heads[i], lc, ctx[i], lookahead, i < 5 ? 2 : 1));
                }
            }
        }
        log.info("Loaded ZONOS3 WaveEncoder ({} tensors, {} stages)", weights.size(), stages.size());
        return new Zonos3WaveEncoder(sr, isr, frameSamples, internalFrameSamples, patchSamples, stages, weights);
    }

    /**
     * Encode mono PCM float32 waveform at {@code inputSampleRateHz} into 15 Hz float32 latents {@code [F, 1024]}.
     */
    public INDArray encode(float[] monoSamples, int inputSampleRateHz) {
        if (monoSamples == null || monoSamples.length == 0) {
            return Nd4j.zeros(DataType.FLOAT, 0, 1024);
        }
        float[] at44k = (inputSampleRateHz == sampleRate)
                ? monoSamples
                : AudioResampler.resample(monoSamples, inputSampleRateHz, sampleRate);

        int frameCount = (at44k.length + frameSamples - 1) / frameSamples;
        if (frameCount == 0) {
            return Nd4j.zeros(DataType.FLOAT, 0, 1024);
        }

        // Pad 1 silent frame before and 2 after (matching zonos3/wave_encoder.py)
        float[] padded = new float[(frameCount + 3) * frameSamples];
        System.arraycopy(at44k, 0, padded, frameSamples, at44k.length);

        float[] internal = AudioResampler.resample(padded, sampleRate, internalSampleRate);
        int start = internalFrameSamples;
        int end = Math.min(internal.length, (frameCount + 1) * internalFrameSamples);
        int needed = frameCount * internalFrameSamples;
        float[] clipped = new float[needed];
        if (end > start) {
            System.arraycopy(internal, start, clipped, 0, Math.min(needed, end - start));
        }

        int numTokens = needed / patchSamples;
        INDArray tokens = Nd4j.create(clipped, new long[]{numTokens, patchSamples}, DataType.FLOAT);

        for (StageSpec stage : stages) {
            INDArray next = runStage(tokens, stage);
            tokens.close();
            tokens = next;
        }
        return tokens;
    }

    private INDArray runStage(INDArray tokens, StageSpec stage) {
        String p = stage.prefix + ".";
        INDArray h = tokens;
        INDArray inProj = weights.get(p + "input_proj.weight");
        boolean ownsH = false;
        if (inProj != null) {
            h = Zac1AudioCodec.linear(h, inProj, weights.get(p + "input_proj.bias"));
            ownsH = true;
        } else {
            h = h.dup();
            ownsH = true;
        }

        int seqLen = (int) h.size(0);
        int width = (int) h.size(1);
        int headDim = width / stage.heads;
        float[][] rope = Zac1AudioCodec.buildRoPE(seqLen, headDim, ROPE_THETA);

        for (int l = 0; l < stage.layers; l++) {
            String lp = p + "layers." + l + ".";
            INDArray n1 = Zac1AudioCodec.layerNorm(h, req(lp + "norm1.weight"), req(lp + "norm1.bias"), LN_EPS);
            INDArray qkv = Zac1AudioCodec.linear(n1, req(lp + "qkv.weight"), null);
            n1.close();

            INDArray attn = bandedLocalAttention(qkv, stage.heads, headDim, stage.context, stage.lookahead, rope[0], rope[1]);
            qkv.close();

            INDArray attnProj = Zac1AudioCodec.linear(attn, req(lp + "attention_out.weight"), null);
            attn.close();
            attnProj.muliRowVector(req(lp + "attention_scale"));
            h.addi(attnProj);
            attnProj.close();

            INDArray n2 = Zac1AudioCodec.layerNorm(h, req(lp + "norm2.weight"), req(lp + "norm2.bias"), LN_EPS);
            INDArray f0 = Zac1AudioCodec.linear(n2, req(lp + "ffn.0.weight"), null);
            n2.close();
            INDArray f0Act = Zac1AudioCodec.gelu(f0);
            f0.close();
            INDArray f3 = Zac1AudioCodec.linear(f0Act, req(lp + "ffn.3.weight"), null);
            f0Act.close();
            f3.muliRowVector(req(lp + "ffn_scale"));
            h.addi(f3);
            f3.close();
        }

        INDArray outProj = weights.get(p + "output_proj.weight");
        if (outProj != null) {
            INDArray proj = Zac1AudioCodec.linear(h, outProj, weights.get(p + "output_proj.bias"));
            if (ownsH) h.close();
            h = proj;
        }

        if (stage.mergeAfter > 1) {
            INDArray merged = mergeTemporalTokens(h, stage.mergeAfter);
            h.close();
            return merged;
        }
        return h;
    }

    /**
     * Exact match of {@code zonos3/wave_encoder.py:WaveStage.forward}:
     * {@code tokens.view(-1, merge_after, C).transpose(1, 2).reshape(-1, merge_after * C)}
     * (channel-major interleaved temporal merge, NOT time-major).
     */
    static INDArray mergeTemporalTokens(INDArray tokens, int mergeAfter) {
        long curT = tokens.size(0);
        long curD = tokens.size(1);
        long newT = curT / mergeAfter;
        INDArray cOrder = (tokens.ordering() == 'c' && !tokens.isView()) ? tokens : tokens.dup('c');
        try {
            INDArray view = cOrder.reshape('c', newT, mergeAfter, curD);
            INDArray permuted = view.permute(0, 2, 1).dup('c');
            try {
                return permuted.reshape('c', newT, curD * mergeAfter).dup('c');
            } finally {
                permuted.close();
            }
        } finally {
            if (cOrder != tokens) cOrder.close();
        }
    }

    private static INDArray bandedLocalAttention(INDArray qkvTD3, int heads, int headDim,
                                                 int context, int lookahead, float[] ropeCos, float[] ropeSin) {
        int t = (int) qkvTD3.size(0);
        int d = heads * headDim;
        int stride = 3 * d;
        float[] qkv = Zac1AudioCodec.toRowMajorFloatArray(qkvTD3);
        float scale = (float) (1.0 / Math.sqrt(headDim));
        int halfHd = headDim / 2;

        float[] q = new float[heads * t * headDim];
        float[] k = new float[heads * t * headDim];
        float[] v = new float[heads * t * headDim];

        for (int pos = 0; pos < t; pos++) {
            int rowBase = pos * stride;
            int ropeBase = pos * halfHd;
            for (int h = 0; h < heads; h++) {
                int dst = (h * t + pos) * headDim;
                int qb = rowBase + h * headDim;
                int kb = rowBase + d + h * headDim;
                int vb = rowBase + 2 * d + h * headDim;
                for (int p = 0; p < halfHd; p++) {
                    float c = ropeCos[ropeBase + p];
                    float s = ropeSin[ropeBase + p];
                    int i0 = 2 * p, i1 = i0 + 1;
                    float qr = qkv[qb + i0], qi = qkv[qb + i1];
                    q[dst + i0] = qr * c - qi * s;
                    q[dst + i1] = qr * s + qi * c;
                    float kr = qkv[kb + i0], ki = qkv[kb + i1];
                    k[dst + i0] = kr * c - ki * s;
                    k[dst + i1] = kr * s + ki * c;
                    v[dst + i0] = qkv[vb + i0];
                    v[dst + i1] = qkv[vb + i1];
                }
            }
        }

        int reachBack = Math.max(0, context - 1);
        float[] out = new float[t * d];
        float[] scores = new float[Math.min(t, context + lookahead + 1)];

        for (int h = 0; h < heads; h++) {
            int headOff = h * t * headDim;
            for (int qi = 0; qi < t; qi++) {
                int lo = Math.max(0, qi - reachBack);
                int hi = Math.min(t - 1, qi + lookahead);
                int winLen = hi - lo + 1;
                int qOff = headOff + qi * headDim;
                float maxS = Float.NEGATIVE_INFINITY;
                for (int j = 0; j < winLen; j++) {
                    int kOff = headOff + (lo + j) * headDim;
                    float dot = 0.0f;
                    for (int dd = 0; dd < headDim; dd++) dot += q[qOff + dd] * k[kOff + dd];
                    float sc = dot * scale;
                    scores[j] = sc;
                    if (sc > maxS) maxS = sc;
                }
                float sumE = 0.0f;
                for (int j = 0; j < winLen; j++) {
                    float e = (float) Math.exp(scores[j] - maxS);
                    scores[j] = e;
                    sumE += e;
                }
                float inv = 1.0f / sumE;
                int outOff = qi * d + h * headDim;
                for (int j = 0; j < winLen; j++) {
                    float w = scores[j] * inv;
                    int vOff = headOff + (lo + j) * headDim;
                    for (int dd = 0; dd < headDim; dd++) out[outOff + dd] += w * v[vOff + dd];
                }
            }
        }
        return Nd4j.create(out, new long[]{t, d}, DataType.FLOAT);
    }

    private static int countLayers(Map<String, INDArray> weights, String prefix) {
        int maxLayer = -1;
        String marker = prefix + ".layers.";
        for (String name : weights.keySet()) {
            if (name.startsWith(marker)) {
                String rest = name.substring(marker.length());
                int dot = rest.indexOf('.');
                if (dot > 0) {
                    try {
                        maxLayer = Math.max(maxLayer, Integer.parseInt(rest.substring(0, dot)));
                    } catch (NumberFormatException ignored) { }
                }
            }
        }
        return maxLayer + 1;
    }

    private INDArray req(String name) {
        INDArray w = weights.get(name);
        if (w == null) {
            throw new IllegalStateException("Missing ZONOS3 wave_encoder tensor: " + name);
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
