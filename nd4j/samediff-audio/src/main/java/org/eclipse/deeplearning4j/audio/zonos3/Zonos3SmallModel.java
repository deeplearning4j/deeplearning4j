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
import org.eclipse.deeplearning4j.audio.synthesis.AudioChunk;
import org.eclipse.deeplearning4j.audio.synthesis.AudioChunkConsumer;
import org.eclipse.deeplearning4j.audio.synthesis.AudioSynthesisRequest;
import org.eclipse.deeplearning4j.audio.synthesis.GeneratedAudioFile;
import org.eclipse.deeplearning4j.audio.synthesis.PcmWavFileWriter;
import org.eclipse.deeplearning4j.audio.synthesis.StreamingAudioGenerator;
import org.eclipse.deeplearning4j.audio.transcription.AudioChunker;
import org.eclipse.deeplearning4j.audio.transcription.StreamingSpeechTranscriber;
import org.eclipse.deeplearning4j.audio.transcription.TranscriptionRequest;
import org.eclipse.deeplearning4j.audio.transcription.TranscriptionResult;
import org.eclipse.deeplearning4j.audio.transcription.TranscriptionSegment;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Unified native DL4J model for {@code Zyphra/ZONOS3-Small} supporting BOTH:
 * <ul>
 *   <li><b>Text-to-Speech & Voice Design</b> ({@link StreamingAudioGenerator}, 44.1 kHz via ZAC-1)</li>
 *   <li><b>Speech-to-Text (ASR) & Speech Translation</b> ({@link StreamingSpeechTranscriber}, via WaveEncoder + Refcomp)</li>
 * </ul>
 *
 * <p>Components are lazy-loaded on first use (e.g., ASR loads {@code wave_encoder} + {@code refcomp} + {@code lm};
 * TTS loads {@code lm} + {@code codec_decoder}) to minimize memory footprint and startup latency.</p>
 */
@Slf4j
public class Zonos3SmallModel implements StreamingAudioGenerator, StreamingSpeechTranscriber {

    private static final int STREAM_DECODE_CHUNK_FRAMES = 15; // 1 second @ 15 fps

    private final Path artifactDir;
    private final Zonos3Config config;
    private final Zonos3Tokenizer tokenizer;
    private volatile Zonos3Lm lm;
    private volatile Zac1AudioCodec codecDecoder;
    private volatile Zonos3WaveEncoder waveEncoder;
    private volatile Zonos3Refcomp refcomp;

    private Zonos3SmallModel(Path artifactDir, Zonos3Config config, Zonos3Tokenizer tokenizer) {
        this.artifactDir = artifactDir;
        this.config = config;
        this.tokenizer = tokenizer;
    }

    /**
     * Open a ZONOS3-Small artifact directory (either the repo root containing {@code zonos3/}
     * or the {@code zonos3/} directory itself containing {@code config.json}, {@code tokenizer.json},
     * {@code lm_dense.safetensors}, {@code lm_experts_*.safetensors}, {@code codec_decoder.safetensors},
     * {@code wave_encoder.safetensors}, and {@code refcomp.safetensors}).
     */
    public static Zonos3SmallModel fromDirectory(Path modelDir) throws IOException {
        Path resolved = resolveArtifactDir(modelDir);
        Zonos3Config cfg = Zonos3Config.load(resolved.resolve("config.json"));
        Path tokPath = resolved.resolve("tokenizer.json");
        if (!Files.isRegularFile(tokPath)) {
            throw new IOException("ZONOS3 tokenizer.json not found in " + resolved);
        }
        Zonos3Tokenizer tok = Zonos3Tokenizer.fromFile(tokPath);
        log.info("Opened ZONOS3-Small artifact at {} (nLayers={}, dim={}, experts={})",
                resolved, cfg.getNLayers(), cfg.getDim(), cfg.getMoeNumExperts());
        return new Zonos3SmallModel(resolved, cfg, tok);
    }

    private static Path resolveArtifactDir(Path modelDir) throws IOException {
        if (modelDir == null || !Files.exists(modelDir)) {
            throw new IOException("ZONOS3 model directory does not exist: " + modelDir);
        }
        if (Files.isRegularFile(modelDir.resolve("lm_dense.safetensors"))) {
            return modelDir;
        }
        Path sub = modelDir.resolve("zonos3");
        if (Files.isRegularFile(sub.resolve("lm_dense.safetensors"))) {
            return sub;
        }
        throw new IOException("lm_dense.safetensors not found in " + modelDir + " or " + sub);
    }

    private synchronized Zonos3Lm requireLm() throws IOException {
        if (lm == null) lm = Zonos3Lm.load(artifactDir, config);
        return lm;
    }

    private synchronized Zac1AudioCodec requireCodec() throws IOException {
        if (codecDecoder == null) codecDecoder = Zac1AudioCodec.load(artifactDir);
        return codecDecoder;
    }

    private synchronized Zonos3WaveEncoder requireWaveEncoder() throws IOException {
        if (waveEncoder == null) waveEncoder = Zonos3WaveEncoder.load(artifactDir);
        return waveEncoder;
    }

    private synchronized Zonos3Refcomp requireRefcomp() throws IOException {
        if (refcomp == null) refcomp = Zonos3Refcomp.load(artifactDir, config);
        return refcomp;
    }

    // ==================== StreamingAudioGenerator (TTS) ====================

    @Override
    public int getSampleRateHz() {
        return Zonos3Config.SAMPLE_RATE;
    }

    @Override
    public GeneratedAudioFile generate(AudioSynthesisRequest request, Path outputDirectory) throws Exception {
        List<float[]> chunks = new ArrayList<>();
        int[] totalSamples = {0};
        synthesizeStreaming(request, () -> false, chunk -> {
            float[] s = chunk.getSamples();
            chunks.add(s);
            totalSamples[0] += s.length;
        });

        float[] full = new float[totalSamples[0]];
        int pos = 0;
        for (float[] c : chunks) {
            System.arraycopy(c, 0, full, pos, c.length);
            pos += c.length;
        }

        String fileName = "zonos3-" + System.currentTimeMillis() + ".wav";
        Path wavPath;
        try (INDArray arr = Nd4j.createFromArray(full)) {
            PcmWavFileWriter writer = new PcmWavFileWriter(
                    Zonos3Config.SAMPLE_RATE,
                    Math.max(1L, full.length + 1L),
                    PcmWavFileWriter.OutOfRangeBehavior.CLAMP);
            wavPath = writer.write(arr, outputDirectory, fileName);
        }
        return new GeneratedAudioFile(
                wavPath,
                PcmWavFileWriter.MEDIA_TYPE,
                "Zyphra/ZONOS3-Small",
                "1.0",
                "zonos3:" + requireLm().getPrecision().name().toLowerCase(),
                1.0,
                java.util.Map.of(
                        "sample_rate_hz", Zonos3Config.SAMPLE_RATE,
                        "channels", 1,
                        "sample_format", PcmWavFileWriter.SAMPLE_FORMAT,
                        "sample_count", full.length));
    }

    @Override
    public void synthesizeStreaming(AudioSynthesisRequest request,
                                    BooleanSupplier cancelled,
                                    AudioChunkConsumer consumer) throws Exception {
        String text = request != null && request.getText() != null ? request.getText().trim() : "";
        if (text.isEmpty()) {
            throw new IllegalArgumentException("TTS text must not be empty");
        }

        Zonos3Lm model = requireLm();
        Zac1AudioCodec codec = requireCodec();
        int nCb = config.getNCodebooks();
        int eoa = config.getEoaId();
        int audioPad = config.getAudioPadId();
        int textPad = config.getTextPad();

        // Build TTS prompt: <system><tts>[<instructions>]<user><text_ids><assistant><audio>
        List<Integer> promptIds = new ArrayList<>();
        promptIds.add(Zonos3Config.SYSTEM);
        promptIds.add(Zonos3Config.TTS);
        if (request.getVoice() != null && !request.getVoice().isBlank()) {
            for (int id : tokenizer.encodeChatTextIds(" " + request.getVoice().trim())) {
                promptIds.add(id);
            }
        }
        promptIds.add(Zonos3Config.USER);
        for (int id : tokenizer.encodeChatTextIds(text)) {
            promptIds.add(id);
        }
        promptIds.add(Zonos3Config.ASSISTANT);
        promptIds.add(Zonos3Config.AUDIO);

        int maxFrames = Math.max(30, Math.min(900, (int) Math.ceil(text.length() * 1.6) + 45));
        Zonos3Lm.SessionState session = model.newSession(promptIds.size() + maxFrames + nCb + 16);

        float[] lastHidden = null;
        for (int tok : promptIds) {
            if (cancelled != null && cancelled.getAsBoolean()) return;
            lastHidden = model.stepRow(session, textRow(tok, nCb, audioPad), null);
        }

        // Autoregressive 10-codebook delayed audio generation (AudioSpan state machine)
        List<int[]> delayedRows = new ArrayList<>();
        int emittedFrames = 0;
        Integer endFrame = null;
        Random rng = new Random(42L);
        int chunkIndex = 0;

        for (int j = 0; j < maxFrames + nCb; j++) {
            if (cancelled != null && cancelled.getAsBoolean()) break;
            float[][] cbLogits = model.computeAudioLogits(lastHidden);
            int[] sampled = new int[nCb];
            for (int c = 0; c < nCb; c++) {
                if (j < c) {
                    sampled[c] = audioPad;
                } else if (endFrame != null && j >= endFrame + c) {
                    sampled[c] = (j == endFrame + c) ? eoa : audioPad;
                } else {
                    boolean allowEoa = (c == 0 && j > 3);
                    sampled[c] = sampleCodebook(cbLogits[c], allowEoa, eoa, config.getCodebookSize(), 0.7f, 0.9f, rng);
                }
            }
            delayedRows.add(sampled);

            if (endFrame == null && sampled[0] == eoa) {
                endFrame = j;
            }
            if (endFrame == null && j == maxFrames) {
                endFrame = maxFrames;
            }

            // Un-delay completed frames whose codebook 9 is now available
            int readyUpTo = j - (nCb - 1) + 1;
            if (endFrame != null) {
                readyUpTo = Math.min(readyUpTo, endFrame);
            }
            boolean finished = (endFrame != null && j >= endFrame + nCb - 1);

            if (readyUpTo - emittedFrames >= STREAM_DECODE_CHUNK_FRAMES || (finished && readyUpTo > emittedFrames)) {
                int count = readyUpTo - emittedFrames;
                int[][] frameCodes = new int[count][nCb];
                for (int fi = 0; fi < count; fi++) {
                    int f = emittedFrames + fi;
                    for (int c = 0; c < nCb; c++) {
                        int v = delayedRows.get(f + c)[c];
                        frameCodes[fi][c] = Math.max(0, Math.min(config.getCodebookSize() - 1, v));
                    }
                }
                emittedFrames = readyUpTo;
                float[] pcm = codec.decode(frameCodes);
                int idx = chunkIndex++;
                int estTotal = finished ? chunkIndex : Math.max(chunkIndex + 1, (maxFrames + STREAM_DECODE_CHUNK_FRAMES - 1) / STREAM_DECODE_CHUNK_FRAMES);
                consumer.accept(new AudioChunk(pcm, Zonos3Config.SAMPLE_RATE, idx, estTotal, ""));
            }

            if (finished) {
                break;
            }
            lastHidden = model.stepRow(session, audioRow(sampled, textPad), null);
        }
    }

    // ==================== StreamingSpeechTranscriber (ASR / STT) ====================

    @Override
    public int getExpectedSampleRateHz() {
        return Zonos3Config.SAMPLE_RATE;
    }

    @Override
    public TranscriptionResult transcribe(TranscriptionRequest request) throws Exception {
        return transcribeStreaming(request, () -> false, null);
    }

    @Override
    public TranscriptionResult transcribeStreaming(TranscriptionRequest request,
                                                   BooleanSupplier cancelled,
                                                   Consumer<TranscriptionSegment> segmentConsumer) throws Exception {
        float[] samples = AudioChunker.loadAndResample(request, Zonos3Config.SAMPLE_RATE);
        double totalDuration = (double) samples.length / Zonos3Config.SAMPLE_RATE;
        if (samples.length == 0) {
            return TranscriptionResult.builder().text("").durationSeconds(0.0).build();
        }

        Zonos3WaveEncoder wEnc = requireWaveEncoder();
        Zonos3Refcomp rc = requireRefcomp();
        Zonos3Lm model = requireLm();

        int nCb = config.getNCodebooks();
        int audioPad = config.getAudioPadId();
        int xUser = config.getXUser();

        // 1. Encode audio -> 15 Hz latents -> Refcomp LM override rows
        INDArray latents = wEnc.encode(samples, Zonos3Config.SAMPLE_RATE);
        INDArray ctxRows;
        try {
            ctxRows = rc.compress(latents, xUser);
        } finally {
            latents.close();
        }

        int numCtxRows = (int) ctxRows.size(0);
        int dim = (int) ctxRows.size(1);
        float[] ctxFlat = ctxRows.data().asFloat();
        ctxRows.close();

        // 2. Build ASR prompt: <system><asr>[<translate instruction>]<user><audio> Ctx(x_user) <assistant>
        List<Integer> prefixIds = new ArrayList<>();
        prefixIds.add(Zonos3Config.SYSTEM);
        prefixIds.add(Zonos3Config.ASR);
        if ("translate".equalsIgnoreCase(request.getTask())) {
            String targetLang = (request.getLanguage() != null && !request.getLanguage().isBlank())
                    ? request.getLanguage() : "English";
            for (int id : tokenizer.encodeChatTextIds(" Translate the spoken audio into " + targetLang + ".")) {
                prefixIds.add(id);
            }
        }
        prefixIds.add(Zonos3Config.USER);
        prefixIds.add(Zonos3Config.AUDIO);

        int maxNewTokens = 1024;
        Zonos3Lm.SessionState session = model.newSession(prefixIds.size() + numCtxRows + 1 + maxNewTokens);

        for (int tok : prefixIds) {
            if (cancelled != null && cancelled.getAsBoolean()) break;
            model.stepRow(session, textRow(tok, nCb, audioPad), null);
        }
        float[] overrideBuf = new float[dim];
        for (int r = 0; r < numCtxRows; r++) {
            if (cancelled != null && cancelled.getAsBoolean()) break;
            System.arraycopy(ctxFlat, r * dim, overrideBuf, 0, dim);
            model.stepRow(session, padRow(nCb, audioPad, config.getTextPad()), overrideBuf);
        }
        float[] lastHidden = model.stepRow(session, textRow(Zonos3Config.ASSISTANT, nCb, audioPad), null);

        // 3. Greedy text decoding until END (40967)
        List<Integer> emitted = new ArrayList<>();
        for (int step = 0; step < maxNewTokens; step++) {
            if (cancelled != null && cancelled.getAsBoolean()) break;
            float[] logits = model.computeTextLogits(lastHidden);
            int nextTok = argMaxMaskedText(logits, Zonos3Config.END);
            if (nextTok == Zonos3Config.END || nextTok == Zonos3Config.EOS) {
                break;
            }
            emitted.add(nextTok);
            lastHidden = model.stepRow(session, textRow(nextTok, nCb, audioPad), null);
        }

        int[] tokenIds = emitted.stream().mapToInt(Integer::intValue).toArray();
        String text = tokenizer.decodeModelIds(tokenIds).trim();
        TranscriptionResult.TranscriptionResultBuilder rb = TranscriptionResult.builder()
                .text(text)
                .language(request.getLanguage() != null ? request.getLanguage() : "auto")
                .durationSeconds(totalDuration)
                .metadataEntry("architecture", "zonos3-small")
                .metadataEntry("precision", model.getPrecision().name().toLowerCase());
        if (!text.isEmpty()) {
            TranscriptionSegment seg = TranscriptionSegment.builder()
                    .startSeconds(0.0)
                    .endSeconds(totalDuration)
                    .text(text)
                    .tokens(tokenIds)
                    .build();
            rb.segment(seg);
            if (segmentConsumer != null) {
                segmentConsumer.accept(seg);
            }
        }
        return rb.build();
    }

    private static int[] textRow(int token, int nCb, int audioPad) {
        int[] row = new int[nCb + 1];
        Arrays.fill(row, 0, nCb, audioPad);
        row[nCb] = token;
        return row;
    }

    private static int[] audioRow(int[] codes, int textPad) {
        int[] row = new int[codes.length + 1];
        System.arraycopy(codes, 0, row, 0, codes.length);
        row[codes.length] = textPad;
        return row;
    }

    private static int[] padRow(int nCb, int audioPad, int textPad) {
        int[] row = new int[nCb + 1];
        Arrays.fill(row, 0, nCb, audioPad);
        row[nCb] = textPad;
        return row;
    }

    private static int argMaxMaskedText(float[] logits, int stopId) {
        int best = stopId;
        float bestVal = logits[stopId];
        // Valid BPE tokens [BPE_OFFSET+2 .. SYSTEM) + stopId
        for (int i = Zonos3Config.BPE_OFFSET + 2; i < Zonos3Config.SYSTEM && i < logits.length; i++) {
            if (logits[i] > bestVal) {
                bestVal = logits[i];
                best = i;
            }
        }
        return best;
    }

    static int sampleCodebook(float[] logits, boolean allowEoa, int eoaId, int codebookSize,
                              float temperature, float topP, Random rng) {
        int limit = allowEoa ? (eoaId + 1) : codebookSize;
        if (temperature <= 0.05f) {
            int best = 0;
            float max = logits[0];
            for (int i = 1; i < limit; i++) {
                if (logits[i] > max) {
                    max = logits[i];
                    best = i;
                }
            }
            return best;
        }
        float max = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < limit; i++) if (logits[i] > max) max = logits[i];
        float invT = 1.0f / temperature;
        double sum = 0.0;
        double[] probs = new double[limit];
        for (int i = 0; i < limit; i++) {
            double p = Math.exp((logits[i] - max) * invT);
            probs[i] = p;
            sum += p;
        }
        if (topP > 0.0f && topP < 1.0f) {
            // Proper nucleus (top-P) sampling: sort candidates descending by probability so high-index
            // tokens like EOA (4096) are never artificially truncated by index position.
            Integer[] order = new Integer[limit];
            int count = 0;
            double floor = sum * 1e-7;
            for (int i = 0; i < limit; i++) {
                if (probs[i] >= floor) {
                    order[count++] = i;
                }
            }
            if (count == 0) {
                for (int i = 0; i < limit; i++) order[count++] = i;
            }
            Arrays.sort(order, 0, count, (a, b) -> Double.compare(probs[b], probs[a]));
            double target = sum * topP;
            double nucleusMass = 0.0;
            int cut = 0;
            while (cut < count) {
                nucleusMass += probs[order[cut]];
                cut++;
                if (nucleusMass >= target) break;
            }
            double r = rng.nextDouble() * nucleusMass;
            double acc = 0.0;
            for (int k = 0; k < cut; k++) {
                int idx = order[k];
                acc += probs[idx];
                if (acc >= r) return idx;
            }
            return order[cut - 1];
        }
        double r = rng.nextDouble() * sum;
        double acc = 0.0;
        for (int i = 0; i < limit; i++) {
            acc += probs[i];
            if (acc >= r) return i;
        }
        return limit - 1;
    }

    @Override
    public void close() throws Exception {
        if (lm != null) { try { lm.close(); } catch (Exception ignored) { } lm = null; }
        if (codecDecoder != null) { try { codecDecoder.close(); } catch (Exception ignored) { } codecDecoder = null; }
        if (waveEncoder != null) { try { waveEncoder.close(); } catch (Exception ignored) { } waveEncoder = null; }
        if (refcomp != null) { try { refcomp.close(); } catch (Exception ignored) { } refcomp = null; }
        tokenizer.close();
    }
}
