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
import org.eclipse.deeplearning4j.audio.codec.NeuralAudioCodec;
import org.eclipse.deeplearning4j.safetensors.SafeTensorsReader;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Native ND4J implementation of Zyphra's ZAC-1 Neural Audio Codec decoder
 * ({@code codec_decoder.safetensors}), implementing {@link NeuralAudioCodec}.
 *
 * <p>Decodes 10 codebooks (1 semantic + 9 residual, vocab 4096) at 15 Hz through:</p>
 * <ol>
 *   <li>Semantic Factorized VQ + 4 causal ConvNeXt blocks + 9 Residual Factorized VQs → {@code [1, 1024, T]}</li>
 *   <li>5 ProjectedTransformer stages with 2× {@code patch_up} upsampling (15→30→60→120→240 Hz)</li>
 *   <li>iSTFT Head: 8 causal ConvNeXt blocks + LayerNorm + dual-resolution iSTFT ({@code fft=736, 2208, hop=184}) + 127-tap FIR mixer</li>
 *   <li>Polyphase sinc resample (44160→44100 Hz, ratio 735/736) × headroom gain</li>
 * </ol>
 * <p>Runs natively on CPU, CUDA, and ARM64/GB10 without Hopper-only kernels.</p>
 */
@Slf4j
public class Zac1AudioCodec implements NeuralAudioCodec {

    public static final int SAMPLE_RATE_HZ = 44100;
    public static final double FRAME_RATE_HZ = 15.0;
    public static final int NUM_CODEBOOKS = 10;
    public static final int CODEBOOK_SIZE = 4096;
    private static final int SEMANTIC_CONVNEXT_DEPTH = 4;
    private static final int ISTFT_HEAD_DEPTH = 8;
    private static final int[] ISTFT_FFT_SIZES = {736, 2208};
    private static final int ISTFT_HOP_SAMPLES = 184;
    private static final double MAX_SPECTRAL_MAG = 100.0;
    private static final float LAYER_NORM_EPS = 1e-5f;
    private static final float CONVNEXT_LN_EPS = 1e-6f;
    private static final double ROPE_THETA = 10000.0;
    private static final int EXTERNAL_RESAMPLE_RATIO = 735;
    private static final int INTERNAL_RESAMPLE_RATIO = 736;

    // 5 decoder transformer stages matching DECODER_TRANSFORMER_STAGES in zonos3/codec/codec.py
    private static final int[][] STAGE_SPECS = {
            // {headCount, layerCount, contextFrames}
            {20, 32, 150},
            {12, 12, 300},
            {12, 12, 480},
            {12, 12, 480},
            {12, 12, 480}
    };

    private final Map<String, INDArray> weights;
    private final float headroomGain;

    private Zac1AudioCodec(Map<String, INDArray> weights, float headroomDb) {
        this.weights = weights;
        this.headroomGain = (float) Math.pow(10.0, -headroomDb / 20.0);
    }

    /**
     * Load ZAC-1 decoder from {@code codec_decoder.safetensors} (or a directory containing it).
     */
    public static Zac1AudioCodec load(Path pathOrDir) throws IOException {
        Path file = Files.isDirectory(pathOrDir)
                ? pathOrDir.resolve("codec_decoder.safetensors")
                : pathOrDir;
        if (!Files.isRegularFile(file)) {
            throw new IOException("ZAC-1 codec_decoder.safetensors not found: " + file);
        }
        log.info("Loading ZAC-1 codec decoder from {}...", file);
        Map<String, INDArray> map = new LinkedHashMap<>();
        float headroomDb = 0.0f;
        try (SafeTensorsReader reader = SafeTensorsReader.open(file.toFile())) {
            Map<String, String> meta = reader.getHeader().getMetadata();
            if (meta != null && meta.containsKey("headroom_db")) {
                headroomDb = Float.parseFloat(meta.get("headroom_db"));
            }
            for (String name : reader.getTensorNames()) {
                INDArray raw = reader.readTensor(name);
                // Keep compute weights in FLOAT32 for cross-backend numerical stability (CPU/CUDA/ARM64)
                if (raw.dataType() != DataType.FLOAT) {
                    INDArray f32 = raw.castTo(DataType.FLOAT);
                    raw.close();
                    map.put(name, f32);
                } else {
                    map.put(name, raw);
                }
            }
        }
        log.info("Loaded ZAC-1 codec decoder ({} tensors, headroomDb={})", map.size(), headroomDb);
        return new Zac1AudioCodec(map, headroomDb);
    }

    @Override
    public int getSampleRateHz() {
        return SAMPLE_RATE_HZ;
    }

    @Override
    public double getFrameRateHz() {
        return FRAME_RATE_HZ;
    }

    @Override
    public int getNumCodebooks() {
        return NUM_CODEBOOKS;
    }

    @Override
    public int getCodebookSize() {
        return CODEBOOK_SIZE;
    }

    @Override
    public int[][] encode(float[] pcmSamples, int sampleRateHz) {
        throw new UnsupportedOperationException(
                "Zac1AudioCodec is decode-only; ZONOS3-Small encodes input audio via Zonos3WaveEncoder.");
    }

    /**
     * Decode {@code codes[T][10]} (15 Hz frames) into mono 44.1 kHz float32 PCM samples.
     */
    @Override
    public float[] decode(int[][] codes) {
        if (codes == null || codes.length == 0) {
            return new float[0];
        }
        int numFrames = codes.length;
        INDArray hidden = decodeQuantizer(codes, numFrames); // [C=1024, T]
        try {
            // 5 ProjectedTransformer stages with 2x patch_up between stages (15 -> 240 Hz)
            for (int s = 0; s < STAGE_SPECS.length; s++) {
                if (s > 0) {
                    INDArray up = patchUp2(hidden);
                    hidden.close();
                    hidden = up;
                }
                INDArray next = runProjectedTransformer(
                        hidden, "transformer_stages." + s + ".", STAGE_SPECS[s][0], STAGE_SPECS[s][1], STAGE_SPECS[s][2]);
                hidden.close();
                hidden = next;
            }

            // iSTFT Head: [768, T*16] -> internal 44160 Hz waveform
            float[] internalWave = runIstftHead(hidden);
            // Polyphase resample 44160 -> 44100 Hz
            float[] externalWave = polyphaseResample(internalWave);
            if (headroomGain != 1.0f) {
                for (int i = 0; i < externalWave.length; i++) {
                    externalWave[i] *= headroomGain;
                }
            }
            return externalWave;
        } finally {
            hidden.close();
        }
    }

    private INDArray decodeQuantizer(int[][] codes, int numFrames) {
        // Semantic codebook 0: Embedding [4096, 8] -> out_proj [768, 8, 1] -> 4 ConvNeXt -> 1x1 conv [1024, 768, 1]
        INDArray sem = lookupAndProject("quantizer.semantic_quantizer.", codes, 0, numFrames); // [768, T]
        try {
            for (int i = 0; i < SEMANTIC_CONVNEXT_DEPTH; i++) {
                INDArray next = convNeXtBlock(sem, "quantizer.semantic_head." + i + ".");
                sem.close();
                sem = next;
            }
            INDArray latent = conv1x1(sem, "quantizer.semantic_head." + SEMANTIC_CONVNEXT_DEPTH + "."); // [1024, T]
            for (int c = 0; c < NUM_CODEBOOKS - 1; c++) {
                INDArray res = lookupAndProject("quantizer.residual_quantizers." + c + ".", codes, c + 1, numFrames);
                latent.addi(res);
                res.close();
            }
            return latent;
        } finally {
            sem.close();
        }
    }

    private INDArray lookupAndProject(String prefix, int[][] codes, int cbIdx, int numFrames) {
        INDArray cb = requireWeight(prefix + "codebook.weight"); // [4096, 8]
        INDArray outW = requireWeight(prefix + "out_proj.weight"); // [C, 8, 1] -> [C, 8]
        INDArray outB = weights.get(prefix + "out_proj.bias"); // [C]

        int[] idx = new int[numFrames];
        for (int t = 0; t < numFrames; t++) {
            int v = codes[t][cbIdx];
            idx[t] = Math.max(0, Math.min(CODEBOOK_SIZE - 1, v));
        }
        INDArray gathered = Nd4j.pullRows(cb, 1, idx); // [T, 8]
        INDArray w2d = outW.reshape(outW.size(0), outW.size(1)); // [C, 8]
        try {
            INDArray rawProj = w2d.mmul(gathered.transpose()); // [C, T] (may be F-order from GEMM)
            INDArray proj = ensureCOrder(rawProj);
            if (outB != null) {
                proj.addiColumnVector(outB);
            }
            return proj;
        } finally {
            gathered.close();
        }
    }

    private INDArray conv1x1(INDArray xCT, String prefix) {
        INDArray w = requireWeight(prefix + "weight"); // [Cout, Cin, 1]
        INDArray b = weights.get(prefix + "bias");
        INDArray w2d = w.reshape(w.size(0), w.size(1));
        INDArray out = ensureCOrder(w2d.mmul(xCT)); // [Cout, T]
        if (b != null) {
            out.addiColumnVector(b);
        }
        return out;
    }

    private INDArray convNeXtBlock(INDArray xCT, String prefix) {
        // 1. Causal depthwise conv1d (kernel=7, groups=C)
        INDArray dwW = requireWeight(prefix + "dwconv.weight"); // [C, 1, K]
        INDArray dwB = weights.get(prefix + "dwconv.bias"); // [C]
        INDArray conv = causalDepthwiseConv1d(xCT, dwW, dwB); // [C, T]
        try {
            // 2. Transpose to [T, C] (C-order!) -> LayerNorm(1e-6) -> pwconv1 -> GELU -> pwconv2 -> transpose back + residual
            INDArray tc = conv.transpose().dup('c');
            try {
                INDArray normed = layerNorm(tc, requireWeight(prefix + "norm.weight"),
                        requireWeight(prefix + "norm.bias"), CONVNEXT_LN_EPS);
                try {
                    INDArray h = linear(normed, requireWeight(prefix + "pwconv1.weight"),
                            weights.get(prefix + "pwconv1.bias"));
                    try {
                        INDArray gelu = gelu(h);
                        try {
                            INDArray pw2 = linear(gelu, requireWeight(prefix + "pwconv2.weight"),
                                    weights.get(prefix + "pwconv2.bias"));
                            try {
                                INDArray pw2T = pw2.transpose().dup('c');
                                try {
                                    return ensureCOrder(xCT.add(pw2T));
                                } finally {
                                    pw2T.close();
                                }
                            } finally {
                                pw2.close();
                            }
                        } finally {
                            gelu.close();
                        }
                    } finally {
                        h.close();
                    }
                } finally {
                    normed.close();
                }
            } finally {
                tc.close();
            }
        } finally {
            conv.close();
        }
    }

    private static INDArray causalDepthwiseConv1d(INDArray xCT, INDArray wC1K, INDArray bias) {
        int c = (int) xCT.size(0);
        int t = (int) xCT.size(1);
        int k = (int) wC1K.size(2);
        float[] xData = toRowMajorFloatArray(xCT);
        float[] wData = toRowMajorFloatArray(wC1K);
        float[] bData = bias != null ? toRowMajorFloatArray(bias) : null;
        float[] out = new float[c * t];

        for (int ch = 0; ch < c; ch++) {
            int xOff = ch * t;
            int wOff = ch * k;
            float bVal = bData != null ? bData[ch] : 0.0f;
            for (int pos = 0; pos < t; pos++) {
                float acc = bVal;
                for (int ki = 0; ki < k; ki++) {
                    int src = pos - (k - 1) + ki;
                    if (src >= 0) {
                        acc += xData[xOff + src] * wData[wOff + ki];
                    }
                }
                out[xOff + pos] = acc;
            }
        }
        return Nd4j.create(out, new long[]{c, t}, DataType.FLOAT);
    }

    static INDArray patchUp2(INDArray xCT) {
        int c = (int) xCT.size(0);
        int t = (int) xCT.size(1);
        int outC = c / 2;
        int outT = t * 2;
        // Must reshape in C-order: [outC, 2, t] -> permute(0, 2, 1) -> [outC, t*2]
        INDArray cOrder = (xCT.ordering() == 'c' && !xCT.isView()) ? xCT : xCT.dup('c');
        try {
            INDArray reshaped = cOrder.reshape('c', outC, 2, t);
            INDArray permuted = reshaped.permute(0, 2, 1).dup('c');
            try {
                return permuted.reshape('c', outC, outT).dup('c');
            } finally {
                permuted.close();
            }
        } finally {
            if (cOrder != xCT) cOrder.close();
        }
    }

    private INDArray runProjectedTransformer(INDArray xCT, String prefix, int heads, int layers, int contextFrames) {
        // [C_in, T] -> [T, C_in] (C-order) -> input_proj -> [T, D]
        INDArray xTC = xCT.transpose().dup('c');
        INDArray h = linear(xTC, requireWeight(prefix + "input_proj.weight"), null);
        xTC.close();
        int seqLen = (int) h.size(0);
        int dModel = (int) h.size(1);
        int headDim = dModel / heads;
        float[][] ropeCosSin = buildRoPE(seqLen, headDim, ROPE_THETA);

        for (int l = 0; l < layers; l++) {
            String lp = prefix + "layers." + l + ".";
            INDArray n1 = layerNorm(h, requireWeight(lp + "norm1.weight"),
                    requireWeight(lp + "norm1.bias"), LAYER_NORM_EPS);
            INDArray qkv = linear(n1, requireWeight(lp + "qkv.weight"), null); // [T, 3*D]
            n1.close();

            INDArray attnOut = causalLocalAttention(qkv, heads, headDim, contextFrames, ropeCosSin[0], ropeCosSin[1]);
            qkv.close();

            INDArray proj = linear(attnOut, requireWeight(lp + "attention_out.weight"), null);
            attnOut.close();
            proj.muliRowVector(requireWeight(lp + "attention_scale"));
            h.addi(proj);
            proj.close();

            INDArray n2 = layerNorm(h, requireWeight(lp + "norm2.weight"),
                    requireWeight(lp + "norm2.bias"), LAYER_NORM_EPS);
            INDArray ffnIn = linear(n2, requireWeight(lp + "ffn_input.weight"), null);
            n2.close();
            INDArray ffnAct = gelu(ffnIn);
            ffnIn.close();
            INDArray ffnOut = linear(ffnAct, requireWeight(lp + "ffn_output.weight"), null);
            ffnAct.close();
            ffnOut.muliRowVector(requireWeight(lp + "ffn_scale"));
            h.addi(ffnOut);
            ffnOut.close();
        }

        INDArray outProjW = weights.get(prefix + "output_proj.weight");
        if (outProjW != null) {
            INDArray projected = linear(h, outProjW, null);
            h.close();
            h = projected;
        }
        INDArray ct = h.transpose().dup('c');
        h.close();
        return ct;
    }

    private static INDArray causalLocalAttention(INDArray qkvTD3, int heads, int headDim,
                                                 int contextFrames, float[] ropeCos, float[] ropeSin) {
        int t = (int) qkvTD3.size(0);
        int d = heads * headDim;
        float[] qkv = toRowMajorFloatArray(qkvTD3);
        int stride = 3 * d;
        float scale = (float) (1.0 / Math.sqrt(headDim));

        // Extract and rotate Q, K, and extract V: [heads, t, headDim]
        float[] q = new float[heads * t * headDim];
        float[] k = new float[heads * t * headDim];
        float[] v = new float[heads * t * headDim];
        int halfHd = headDim / 2;

        for (int pos = 0; pos < t; pos++) {
            int rowBase = pos * stride;
            int ropeBase = pos * halfHd;
            for (int h = 0; h < heads; h++) {
                int dstBase = (h * t + pos) * headDim;
                int qBase = rowBase + h * headDim;
                int kBase = rowBase + d + h * headDim;
                int vBase = rowBase + 2 * d + h * headDim;
                for (int p = 0; p < halfHd; p++) {
                    float c = ropeCos[ropeBase + p];
                    float s = ropeSin[ropeBase + p];
                    int i0 = 2 * p;
                    int i1 = i0 + 1;
                    float qr = qkv[qBase + i0], qi = qkv[qBase + i1];
                    q[dstBase + i0] = qr * c - qi * s;
                    q[dstBase + i1] = qr * s + qi * c;
                    float kr = qkv[kBase + i0], ki = qkv[kBase + i1];
                    k[dstBase + i0] = kr * c - ki * s;
                    k[dstBase + i1] = kr * s + ki * c;
                    v[dstBase + i0] = qkv[vBase + i0];
                    v[dstBase + i1] = qkv[vBase + i1];
                }
            }
        }

        float[] out = new float[t * d];
        float[] scores = new float[Math.min(t, contextFrames)];

        for (int h = 0; h < heads; h++) {
            int headOff = h * t * headDim;
            for (int qi = 0; qi < t; qi++) {
                int lo = Math.max(0, qi - contextFrames + 1);
                int winLen = qi - lo + 1;
                int qOff = headOff + qi * headDim;
                float maxScore = Float.NEGATIVE_INFINITY;
                for (int j = 0; j < winLen; j++) {
                    int kOff = headOff + (lo + j) * headDim;
                    float dot = 0.0f;
                    for (int dd = 0; dd < headDim; dd++) {
                        dot += q[qOff + dd] * k[kOff + dd];
                    }
                    float sc = dot * scale;
                    scores[j] = sc;
                    if (sc > maxScore) maxScore = sc;
                }
                float sumExp = 0.0f;
                for (int j = 0; j < winLen; j++) {
                    float e = (float) Math.exp(scores[j] - maxScore);
                    scores[j] = e;
                    sumExp += e;
                }
                float invSum = 1.0f / sumExp;
                int outOff = qi * d + h * headDim;
                for (int j = 0; j < winLen; j++) {
                    float w = scores[j] * invSum;
                    int vOff = headOff + (lo + j) * headDim;
                    for (int dd = 0; dd < headDim; dd++) {
                        out[outOff + dd] += w * v[vOff + dd];
                    }
                }
            }
        }
        return Nd4j.create(out, new long[]{t, d}, DataType.FLOAT);
    }

    private float[] runIstftHead(INDArray hiddenCT) {
        INDArray x = hiddenCT.dup('c');
        try {
            for (int i = 0; i < ISTFT_HEAD_DEPTH; i++) {
                INDArray next = convNeXtBlock(x, "head.blocks." + i + ".");
                x.close();
                x = next;
            }
            INDArray tc = x.transpose().dup('c');
            INDArray normed = layerNorm(tc, requireWeight("head.norm.weight"),
                    requireWeight("head.norm.bias"), CONVNEXT_LN_EPS);
            tc.close();

            int numHeadFrames = (int) normed.size(0);
            int sampleCount = numHeadFrames * ISTFT_HOP_SAMPLES;
            float[][] branches = new float[ISTFT_FFT_SIZES.length][];
            try {
                for (int b = 0; b < ISTFT_FFT_SIZES.length; b++) {
                    int fftSize = ISTFT_FFT_SIZES[b];
                    INDArray proj = linear(normed, requireWeight("head.outs." + b + ".weight"),
                            weights.get("head.outs." + b + ".bias")); // [T, fftSize + 2]
                    try {
                        branches[b] = inverseStftBranch(toRowMajorFloatArray(proj), numHeadFrames, fftSize, sampleCount);
                    } finally {
                        proj.close();
                    }
                }
            } finally {
                normed.close();
            }

            // FIR branch mixer: Conv1d(2, 1, kernel=127, padding=63, bias=False)
            INDArray mixerW = requireWeight("head.mixer.weight"); // [1, 2, 127]
            float[] mw = toRowMajorFloatArray(mixerW);
            int k = (int) mixerW.size(2);
            int halfK = k / 2;
            float[] mixed = new float[sampleCount];
            for (int i = 0; i < sampleCount; i++) {
                double acc = 0.0;
                for (int b = 0; b < 2; b++) {
                    int wOff = b * k;
                    float[] br = branches[b];
                    for (int ki = 0; ki < k; ki++) {
                        int src = i + ki - halfK;
                        if (src >= 0 && src < sampleCount) {
                            acc += br[src] * mw[wOff + ki];
                        }
                    }
                }
                mixed[i] = (float) acc;
            }
            return mixed;
        } finally {
            x.close();
        }
    }

    private static float[] inverseStftBranch(float[] projData, int numFrames, int fftSize, int sampleCount) {
        int bins = fftSize / 2 + 1;
        int stride = 2 * bins;
        int outLen = fftSize + ISTFT_HOP_SAMPLES * (numFrames - 1);
        double[] overlapped = new double[outLen];
        double[] envelope = new double[outLen];

        // Periodic Hann window
        double[] win = new double[fftSize];
        double[] winSq = new double[fftSize];
        for (int n = 0; n < fftSize; n++) {
            win[n] = 0.5 * (1.0 - Math.cos(2.0 * Math.PI * n / fftSize));
            winSq[n] = win[n] * win[n];
        }

        // Precompute cosine/sine tables for exact IRFFT (supports non-power-of-2 sizes 736 & 2208)
        double[] reSpec = new double[bins];
        double[] imSpec = new double[bins];
        double invN = 1.0 / fftSize;

        for (int f = 0; f < numFrames; f++) {
            int rowOff = f * stride;
            for (int b = 0; b < bins; b++) {
                double mag = Math.min(MAX_SPECTRAL_MAG, Math.exp(projData[rowOff + b]));
                double phase = projData[rowOff + bins + b];
                reSpec[b] = mag * Math.cos(phase);
                imSpec[b] = mag * Math.sin(phase);
            }
            int dstOff = f * ISTFT_HOP_SAMPLES;
            for (int n = 0; n < fftSize; n++) {
                double val = reSpec[0] + (((n & 1) == 0) ? reSpec[bins - 1] : -reSpec[bins - 1]);
                double baseAngle = 2.0 * Math.PI * n / fftSize;
                for (int b = 1; b < bins - 1; b++) {
                    double ang = baseAngle * b;
                    val += 2.0 * (reSpec[b] * Math.cos(ang) - imSpec[b] * Math.sin(ang));
                }
                double sample = val * invN;
                overlapped[dstOff + n] += sample * win[n];
                envelope[dstOff + n] += winSq[n];
            }
        }

        int start = fftSize / 2;
        float[] result = new float[sampleCount];
        for (int i = 0; i < sampleCount; i++) {
            double env = envelope[start + i];
            result[i] = env > 1e-12 ? (float) (overlapped[start + i] / env) : 0.0f;
        }
        return result;
    }

    private float[] polyphaseResample(float[] internalWave) {
        INDArray kernel = weights.get("to_external_kernel"); // [735, 1, taps]
        if (kernel == null) {
            return org.eclipse.deeplearning4j.audio.synthesis.AudioResampler.resample(
                    internalWave, Zonos3Config.INTERNAL_SAMPLE_RATE, SAMPLE_RATE_HZ);
        }
        int outRatio = EXTERNAL_RESAMPLE_RATIO;
        int inRatio = INTERNAL_RESAMPLE_RATIO;
        int taps = (int) kernel.size(2);
        int halfWidth = (taps - inRatio) / 2;
        int n = internalWave.length;
        int outCount = (int) Math.ceil((double) outRatio * n / inRatio);
        float[] kData = toRowMajorFloatArray(kernel);
        int numBlocks = (n + halfWidth * 2 + inRatio - taps) / inRatio + 1;
        float[] res = new float[outCount];

        int writeIdx = 0;
        for (int blk = 0; blk < numBlocks && writeIdx < outCount; blk++) {
            int baseIn = blk * inRatio - halfWidth;
            for (int p = 0; p < outRatio && writeIdx < outCount; p++) {
                int kOff = p * taps;
                double acc = 0.0;
                for (int ti = 0; ti < taps; ti++) {
                    int src = baseIn + ti;
                    if (src >= 0 && src < n) {
                        acc += internalWave[src] * kData[kOff + ti];
                    }
                }
                res[writeIdx++] = (float) acc;
            }
        }
        return res;
    }

    static INDArray ensureCOrder(INDArray arr) {
        if (arr.ordering() == 'c' && !arr.isView()) {
            return arr;
        }
        INDArray copy = arr.dup('c');
        arr.close();
        return copy;
    }

    static float[] toRowMajorFloatArray(INDArray arr) {
        if (arr.ordering() == 'c' && !arr.isView()) {
            return arr.data().asFloat();
        }
        try (INDArray copy = arr.dup('c')) {
            return copy.data().asFloat();
        }
    }

    static INDArray gelu(INDArray x) {
        INDArray copy = x.dup('c');
        INDArray res = Nd4j.nn().gelu(copy);
        if (res != copy) {
            copy.close();
        }
        return res;
    }

    static INDArray linear(INDArray x, INDArray weightOutIn, INDArray bias) {
        INDArray out = ensureCOrder(x.mmul(weightOutIn.transpose()));
        if (bias != null) {
            out.addiRowVector(bias);
        }
        return out;
    }

    static INDArray layerNorm(INDArray x, INDArray weight, INDArray bias, float eps) {
        INDArray mean = x.mean(true, -1);
        INDArray centered = x.sub(mean);
        INDArray sq = centered.mul(centered);
        INDArray var = sq.mean(true, -1);
        INDArray varEps = var.add(eps);
        INDArray denom = Transforms.sqrt(varEps, false);
        INDArray normed = centered.div(denom);
        mean.close();
        centered.close();
        sq.close();
        var.close();
        if (denom != varEps) {
            denom.close();
        }
        varEps.close();
        if (weight != null) normed.muliRowVector(weight);
        if (bias != null) normed.addiRowVector(bias);
        return normed;
    }

    static float[][] buildRoPE(int maxLen, int headDim, double theta) {
        int half = headDim / 2;
        float[] cos = new float[maxLen * half];
        float[] sin = new float[maxLen * half];
        double[] freqs = new double[half];
        for (int i = 0; i < half; i++) {
            freqs[i] = Math.exp(-Math.log(theta) * 2.0 * i / headDim);
        }
        for (int p = 0; p < maxLen; p++) {
            int off = p * half;
            for (int i = 0; i < half; i++) {
                double ang = p * freqs[i];
                cos[off + i] = (float) Math.cos(ang);
                sin[off + i] = (float) Math.sin(ang);
            }
        }
        return new float[][]{cos, sin};
    }

    private INDArray requireWeight(String name) {
        INDArray w = weights.get(name);
        if (w == null) {
            throw new IllegalStateException("Missing ZAC-1 codec weight tensor: " + name);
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
