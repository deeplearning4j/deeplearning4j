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

import lombok.Builder;
import lombok.Getter;
import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Configuration and token table for Zyphra ZONOS3-Small unified Audio-Language Model
 * (TTS, voice cloning, voice design, ASR/STT, speech translation, audio QA).
 */
@Getter
@Builder
public class Zonos3Config {

    // Special token IDs (zonos3/config.py chat format v1)
    public static final int BOS = 2;
    public static final int EOS = 3;
    public static final int BPE_OFFSET = 4;
    public static final int SYSTEM = 40964;
    public static final int USER = 40965;
    public static final int ASSISTANT = 40966;
    public static final int END = 40967;
    public static final int AUDIO = 40968;
    public static final int TTS = 40969;
    public static final int ASR = 40970;
    public static final int GENERATE = 40971;
    public static final int CAPTION = 40972;
    public static final int CHAT = 40973;
    public static final int SPEAKER_BASE = 40974; // speaker:k = 40974 + k (k=1..16)
    public static final int STREAM = 40991;
    public static final int MORE = 40992;
    public static final int EOT = 40993;
    public static final int AHEAD = 40994;
    public static final int SKIP = 40995;
    public static final int PAUSES = 41022;

    // Codec constants
    public static final int SAMPLE_RATE = 44100;
    public static final int INTERNAL_SAMPLE_RATE = 44160;
    public static final int FRAME_RATE = 15;
    public static final int SAMPLES_PER_FRAME = SAMPLE_RATE / FRAME_RATE; // 2940
    public static final int INTERNAL_SAMPLES_PER_FRAME = 2944;

    @Builder.Default private int nLayers = 48;
    @Builder.Default private int dim = 2560;
    @Builder.Default private int headDim = 128;
    @Builder.Default private int nHeads = 32;
    @Builder.Default private int nKvHeads = 4;
    @Builder.Default private double ffnDimMultiplier = 2.0;
    @Builder.Default private int multipleOf = 64;
    @Builder.Default private double moeFfnDimMultiplier = 1.0;
    @Builder.Default private int moeMultipleOf = 64;
    @Builder.Default private float normEps = 1e-5f;
    @Builder.Default private double ropeTheta = 10000.0;
    @Builder.Default private int maxSeqLen = 16384;
    @Builder.Default private int nCodebooks = 10;
    @Builder.Default private int codebookSize = 4096;
    @Builder.Default private int eoaId = 4096;
    @Builder.Default private int audioPadId = 4097;
    @Builder.Default private int contextCodebooks = 2;
    @Builder.Default private int textVocab = 41088;
    @Builder.Default private int blockAttnResBlockSize = 8;
    @Builder.Default private int moeRouterTopK = 8;
    @Builder.Default private int moeNumExperts = 256;
    @Builder.Default private double moeAlpha = 0.25;
    @Builder.Default private int moeStartFromLayer = 1;
    @Builder.Default private float lossSoftcap = 15.0f;
    @Builder.Default private int gdnInnerDim = 1536;
    @Builder.Default private int gdnHeadDim = 128;
    @Builder.Default private int gdnVHeads = 24;
    @Builder.Default private int gdnConvKernel = 4;
    @Builder.Default private int refcompX = 8;
    @Builder.Default private int refcompXTts = 2;
    @Builder.Default private int refcompXAsr = 4;
    @Builder.Default private int refcompLatentDim = 1024;
    @Builder.Default private int refcompEncDim = 1024;
    @Builder.Default private int refcompEncLayers = 16;
    @Builder.Default private int refcompEncHeadDim = 128;
    @Builder.Default private String waveEncoderFile = "wave_encoder.safetensors";

    public static Zonos3Config load(Path configJson) throws IOException {
        if (configJson == null || !Files.isRegularFile(configJson)) {
            return Zonos3Config.builder().build();
        }
        JsonNode root = new ObjectMapper().readTree(configJson.toFile());
        JsonNode m = root.has("model") && root.get("model").isObject() ? root.get("model") : root;

        Zonos3ConfigBuilder b = Zonos3Config.builder();
        if (m.has("n_layers")) b.nLayers(m.get("n_layers").asInt());
        else if (m.has("num_hidden_layers")) b.nLayers(m.get("num_hidden_layers").asInt());

        if (m.has("dim")) b.dim(m.get("dim").asInt());
        else if (m.has("hidden_size")) b.dim(m.get("hidden_size").asInt());

        if (m.has("head_dim")) b.headDim(m.get("head_dim").asInt());
        if (m.has("n_heads")) b.nHeads(m.get("n_heads").asInt());
        else if (m.has("num_attention_heads")) b.nHeads(m.get("num_attention_heads").asInt());

        if (m.has("n_kv_heads")) b.nKvHeads(m.get("n_kv_heads").asInt());
        else if (m.has("num_key_value_heads")) b.nKvHeads(m.get("num_key_value_heads").asInt());

        if (m.has("ffn_dim_multiplier")) b.ffnDimMultiplier(m.get("ffn_dim_multiplier").asDouble());
        if (m.has("multiple_of")) b.multipleOf(m.get("multiple_of").asInt());
        if (m.has("moe_ffn_dim_multiplier")) b.moeFfnDimMultiplier(m.get("moe_ffn_dim_multiplier").asDouble());
        if (m.has("moe_multiple_of")) b.moeMultipleOf(m.get("moe_multiple_of").asInt());
        if (m.has("norm_eps")) b.normEps((float) m.get("norm_eps").asDouble());
        if (m.has("rope_theta")) b.ropeTheta(m.get("rope_theta").asDouble());
        if (m.has("max_seqlen")) b.maxSeqLen(m.get("max_seqlen").asInt());
        if (m.has("n_codebooks")) b.nCodebooks(m.get("n_codebooks").asInt());
        if (m.has("codebook_size")) b.codebookSize(m.get("codebook_size").asInt());
        if (m.has("eoa_id")) b.eoaId(m.get("eoa_id").asInt());
        if (m.has("audio_pad_id")) b.audioPadId(m.get("audio_pad_id").asInt());
        if (m.has("text_vocab")) b.textVocab(m.get("text_vocab").asInt());
        if (m.has("block_attnres_block_size")) b.blockAttnResBlockSize(m.get("block_attnres_block_size").asInt());
        if (m.has("moe_router_topk")) b.moeRouterTopK(m.get("moe_router_topk").asInt());
        if (m.has("moe_n_experts")) b.moeNumExperts(m.get("moe_n_experts").asInt());
        if (m.has("moe_alpha")) b.moeAlpha(m.get("moe_alpha").asDouble());
        if (m.has("moe_start_from_layer")) b.moeStartFromLayer(m.get("moe_start_from_layer").asInt());
        if (m.has("loss_softcap")) b.lossSoftcap((float) m.get("loss_softcap").asDouble());
        if (m.has("gdn_inner_dim")) b.gdnInnerDim(m.get("gdn_inner_dim").asInt());
        if (m.has("gdn_head_dim")) b.gdnHeadDim(m.get("gdn_head_dim").asInt());
        if (m.has("gdn_v_heads")) b.gdnVHeads(m.get("gdn_v_heads").asInt());
        if (m.has("refcomp_x")) b.refcompX(m.get("refcomp_x").asInt());
        if (m.has("refcomp_x_tts")) b.refcompXTts(m.get("refcomp_x_tts").asInt());
        if (m.has("refcomp_x_asr") && !m.get("refcomp_x_asr").isNull()) b.refcompXAsr(m.get("refcomp_x_asr").asInt());
        if (m.has("refcomp_latent_dim")) b.refcompLatentDim(m.get("refcomp_latent_dim").asInt());
        if (m.has("refcomp_enc_dim")) b.refcompEncDim(m.get("refcomp_enc_dim").asInt());
        if (m.has("refcomp_enc_layers")) b.refcompEncLayers(m.get("refcomp_enc_layers").asInt());
        if (m.has("refcomp_enc_head_dim")) b.refcompEncHeadDim(m.get("refcomp_enc_head_dim").asInt());
        if (m.has("wave_encoder") && m.get("wave_encoder").isTextual()) b.waveEncoderFile(m.get("wave_encoder").asText());
        return b.build();
    }

    public boolean isGdn(int layer) {
        return (layer + 1) % 4 != 0;
    }

    public boolean isMoe(int layer) {
        return layer >= moeStartFromLayer && moeNumExperts > 1;
    }

    public int getLayersPerBlock() {
        return Math.max(1, blockAttnResBlockSize / 2);
    }

    public boolean startsBlock(int layer) {
        return layer % getLayersPerBlock() == 0;
    }

    public int bankBeforeAttn(int layer) {
        int b = getLayersPerBlock();
        return (layer % b == 0) ? (layer / b) : (layer / b + 1);
    }

    public int bankBeforeFfn(int layer) {
        return layer / getLayersPerBlock() + 1;
    }

    public int getNumBlocks() {
        int b = getLayersPerBlock();
        return (nLayers + b - 1) / b;
    }

    public int getNumQueries() {
        return 2 * nLayers + 1;
    }

    public int getRoutedDim() {
        return Math.max(1, (int) Math.round(dim * moeAlpha));
    }

    public int getExpertHidden() {
        int h = (int) Math.ceil(dim * moeFfnDimMultiplier);
        return moeMultipleOf * ((h + moeMultipleOf - 1) / moeMultipleOf);
    }

    public int getFfnHidden() {
        int h = (int) (ffnDimMultiplier * dim);
        return multipleOf * ((h + multipleOf - 1) / multipleOf);
    }

    public int getGdnQkHeads() {
        return gdnInnerDim / gdnHeadDim;
    }

    public int getGdnValueDim() {
        return gdnVHeads * gdnHeadDim;
    }

    public int getGdnConvDim() {
        return 2 * gdnInnerDim + getGdnValueDim();
    }

    public int getAudioVocab() {
        return codebookSize + 2;
    }

    public int getTextPad() {
        return textVocab;
    }

    public int getXUser() {
        return refcompXAsr > 0 ? refcompXAsr : refcompX;
    }

    public static int speakerToken(int speakerIndex1Based) {
        return SPEAKER_BASE + Math.max(1, Math.min(16, speakerIndex1Based));
    }
}
