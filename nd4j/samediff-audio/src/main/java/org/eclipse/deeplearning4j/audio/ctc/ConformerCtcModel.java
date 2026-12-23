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

package org.eclipse.deeplearning4j.audio.ctc;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.audio.decoding.CtcDecoder;
import org.eclipse.deeplearning4j.audio.feature.NeMoMelSpectrogram;
import org.eclipse.deeplearning4j.audio.transcription.AudioChunker;
import org.eclipse.deeplearning4j.audio.transcription.StreamingSpeechTranscriber;
import org.eclipse.deeplearning4j.audio.transcription.TranscriptionRequest;
import org.eclipse.deeplearning4j.audio.transcription.TranscriptionResult;
import org.eclipse.deeplearning4j.audio.transcription.TranscriptionSegment;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.samediff.frameworkimport.onnx.importer.OnnxFrameworkImporter;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Generic ONNX CTC Speech-to-Text model supporting mainstream non-Whisper CTC models:
 * <ul>
 *   <li><b>NVIDIA Parakeet CTC / FastConformer CTC</b> (log-mel input {@code [1, 80|128, T]})</li>
 *   <li><b>Wav2Vec2 / HuBERT</b> (raw zero-mean unit-variance 16 kHz waveform {@code [1, N]})</li>
 *   <li><b>SenseVoice / QuartzNet / Conformer-CTC</b></li>
 * </ul>
 * Automatically detects raw-waveform vs mel-spectrogram input from the imported ONNX graph
 * input rank and supports both greedy and prefix-beam CTC decoding.
 */
@Slf4j
public class ConformerCtcModel implements StreamingSpeechTranscriber {

    public enum InputMode {
        RAW_WAVEFORM,
        NEMO_MEL_CHANNEL_FIRST, // [1, nMels, T]
        NEMO_MEL_TIME_FIRST     // [1, T, nMels]
    }

    private final SameDiff model;
    private final CtcDecoder decoder;
    private final NeMoMelSpectrogram melExtractor;
    private final InputMode inputMode;
    private final int sampleRateHz;
    private final String audioInputName;
    private final String lengthInputName;
    private final String logitsOutputName;

    private ConformerCtcModel(SameDiff model,
                              CtcDecoder decoder,
                              NeMoMelSpectrogram melExtractor,
                              InputMode inputMode,
                              int sampleRateHz) {
        this.model = model;
        this.decoder = decoder;
        this.melExtractor = melExtractor;
        this.inputMode = inputMode;
        this.sampleRateHz = sampleRateHz;

        List<String> ins = model.inputs();
        this.audioInputName = pickInput(ins, "input_values", "audio_signal", "features", "x", "input");
        this.lengthInputName = pickOptional(ins, "length", "audio_lengths", "x_lens", "speech_lengths");

        List<String> outs = model.outputs();
        this.logitsOutputName = pickInput(outs, "logits", "logprobs", "outputs", "output");
    }

    /**
     * Load a CTC ONNX model from a directory containing {@code model.onnx} (or
     * {@code model.int8.onnx} / {@code encoder.onnx}) and {@code vocab.txt} /
     * {@code tokens.txt} / {@code tokenizer.json}.
     */
    public static ConformerCtcModel fromDirectory(Path modelDir) throws IOException {
        if (modelDir == null || !Files.isDirectory(modelDir)) {
            throw new IOException("CTC model directory does not exist: " + modelDir);
        }
        Path onnxFile = findFirst(modelDir,
                "model.onnx", "model.int8.onnx", "model_quantized.onnx",
                "encoder-model.onnx", "encoder.onnx");
        Path vocabFile = findFirst(modelDir,
                "vocab.txt", "tokens.txt", "vocab.json", "tokenizer.json");
        if (onnxFile == null) {
            throw new IOException("CTC ONNX model file not found in " + modelDir);
        }
        if (vocabFile == null) {
            throw new IOException("CTC vocabulary file (vocab.txt / tokens.txt / vocab.json / tokenizer.json) not found in " + modelDir);
        }

        String[] vocab = CtcDecoder.loadVocabulary(vocabFile);
        int blankId = CtcDecoder.detectBlankId(vocab);

        OnnxFrameworkImporter importer = new OnnxFrameworkImporter();
        log.info("Loading CTC ONNX model from {}...", onnxFile);
        SameDiff sd = importer.runImport(onnxFile.toAbsolutePath().toString(), Collections.emptyMap(), false, false);

        InputMode mode = detectInputMode(sd);
        int nMels = detectMelBins(sd, modelDir);
        NeMoMelSpectrogram mel = (mode == InputMode.RAW_WAVEFORM) ? null : NeMoMelSpectrogram.forMelBins(nMels);

        log.info("Loaded CTC model (inputMode={}, nMels={}, vocabSize={}, blankId={})",
                mode, nMels, vocab.length, blankId);

        return new ConformerCtcModel(sd, new CtcDecoder(vocab, blankId), mel, mode, 16000);
    }

    @Override
    public int getExpectedSampleRateHz() {
        return sampleRateHz;
    }

    @Override
    public TranscriptionResult transcribe(TranscriptionRequest request) throws Exception {
        return transcribeStreaming(request, () -> false, null);
    }

    @Override
    public TranscriptionResult transcribeStreaming(TranscriptionRequest request,
                                                   BooleanSupplier cancelled,
                                                   Consumer<TranscriptionSegment> segmentConsumer) throws Exception {
        float[] samples = AudioChunker.loadAndResample(request, sampleRateHz);
        double totalDuration = (double) samples.length / sampleRateHz;
        if (samples.length == 0) {
            return TranscriptionResult.builder()
                    .text("")
                    .language(request.getLanguage())
                    .durationSeconds(0.0)
                    .build();
        }

        double maxChunk = request.getChunkLengthSeconds() > 0 ? request.getChunkLengthSeconds() : 30.0;
        double overlap = Math.max(0.0, request.getChunkOverlapSeconds());
        List<AudioChunker.AudioChunkWindow> windows = AudioChunker.split(samples, sampleRateHz, maxChunk, overlap);

        String mergedText = "";
        List<TranscriptionSegment> allSegments = new ArrayList<>();

        for (AudioChunker.AudioChunkWindow window : windows) {
            if (cancelled != null && cancelled.getAsBoolean()) {
                break;
            }
            TranscriptionResult chunkRes = transcribeWindow(
                    window.getSamples(), window.getOffsetSeconds(), request.getBeamSize());
            mergedText = AudioChunker.mergeOverlappingText(mergedText, chunkRes.getText());
            for (TranscriptionSegment seg : chunkRes.getSegments()) {
                allSegments.add(seg);
                if (segmentConsumer != null) {
                    segmentConsumer.accept(seg);
                }
            }
        }

        TranscriptionResult.TranscriptionResultBuilder rb = TranscriptionResult.builder()
                .text(mergedText.trim())
                .language(request.getLanguage() != null ? request.getLanguage() : "en")
                .durationSeconds(totalDuration)
                .metadataEntry("architecture", inputMode == InputMode.RAW_WAVEFORM ? "wav2vec2-ctc" : "conformer-ctc");
        for (TranscriptionSegment seg : allSegments) {
            rb.segment(seg);
        }
        return rb.build();
    }

    private TranscriptionResult transcribeWindow(float[] monoSamples, double timeOffsetSeconds, int beamSize) {
        INDArray inputTensor = null;
        INDArray lengthTensor = null;
        INDArray logits = null;
        try {
            Map<String, INDArray> inputs = new HashMap<>();
            if (inputMode == InputMode.RAW_WAVEFORM) {
                float[] norm = normalizeWaveform(monoSamples);
                inputTensor = Nd4j.create(norm, new long[]{1, norm.length}, DataType.FLOAT);
                inputs.put(audioInputName, inputTensor);
                if (lengthInputName != null) {
                    lengthTensor = Nd4j.createFromArray(new long[]{norm.length});
                    inputs.put(lengthInputName, lengthTensor);
                }
            } else {
                INDArray mel = melExtractor.extractFeatures(monoSamples); // [1, nMels, T]
                if (inputMode == InputMode.NEMO_MEL_TIME_FIRST) {
                    inputTensor = mel.permute(0, 2, 1).dup();
                    mel.close();
                } else {
                    inputTensor = mel;
                }
                inputs.put(audioInputName, inputTensor);
                if (lengthInputName != null) {
                    long frames = inputMode == InputMode.NEMO_MEL_TIME_FIRST ? inputTensor.size(1) : inputTensor.size(2);
                    lengthTensor = Nd4j.createFromArray(new long[]{frames});
                    inputs.put(lengthInputName, lengthTensor);
                }
            }

            Map<String, INDArray> outputs = model.output(inputs, logitsOutputName);
            logits = outputs.get(logitsOutputName);

            // Expected logits shape: [1, T, V]
            int numFrames = (int) logits.size(1);
            int vocabSize = (int) logits.size(2);
            float[] flat = logits.data().asFloat();
            float[][] matrix = new float[numFrames][vocabSize];
            for (int t = 0; t < numFrames; t++) {
                System.arraycopy(flat, t * vocabSize, matrix[t], 0, vocabSize);
            }

            double windowDuration = (double) monoSamples.length / sampleRateHz;
            double frameDuration = numFrames > 0 ? windowDuration / numFrames : 0.02;
            return beamSize > 1
                    ? decoder.decodeBeam(matrix, beamSize, frameDuration, timeOffsetSeconds)
                    : decoder.decodeGreedy(matrix, frameDuration, timeOffsetSeconds);
        } finally {
            if (inputTensor != null) inputTensor.close();
            if (lengthTensor != null) lengthTensor.close();
            if (logits != null) logits.close();
        }
    }

    private static float[] normalizeWaveform(float[] x) {
        if (x.length == 0) return x;
        double sum = 0.0;
        for (float v : x) sum += v;
        double mean = sum / x.length;
        double sq = 0.0;
        for (float v : x) {
            double d = v - mean;
            sq += d * d;
        }
        double std = Math.sqrt(sq / x.length + 1e-7);
        float[] out = new float[x.length];
        for (int i = 0; i < x.length; i++) {
            out[i] = (float) ((x[i] - mean) / std);
        }
        return out;
    }

    private static InputMode detectInputMode(SameDiff sd) {
        String inName = pickInput(sd.inputs(), "input_values", "audio_signal", "features", "x", "input");
        String lower = inName.toLowerCase(Locale.ROOT);
        SDVariable v = sd.getVariable(inName);
        if (lower.contains("input_values") || (v != null && v.getShape() != null && v.getShape().length == 2)) {
            return InputMode.RAW_WAVEFORM;
        }
        if (v != null && v.getShape() != null && v.getShape().length == 3) {
            long d1 = v.getShape()[1];
            long d2 = v.getShape()[2];
            if ((d2 == 80 || d2 == 128 || d2 == 64 || d2 == 560) && d1 <= 0) {
                return InputMode.NEMO_MEL_TIME_FIRST;
            }
        }
        return InputMode.NEMO_MEL_CHANNEL_FIRST;
    }

    private static int detectMelBins(SameDiff sd, Path modelDir) {
        for (String inName : sd.inputs()) {
            SDVariable v = sd.getVariable(inName);
            if (v != null && v.getShape() != null && v.getShape().length == 3) {
                for (int axis = 1; axis <= 2; axis++) {
                    long dim = v.getShape()[axis];
                    if (dim == 80 || dim == 128 || dim == 64) {
                        return (int) dim;
                    }
                }
            }
        }
        String name = modelDir.getFileName().toString().toLowerCase(Locale.ROOT);
        return name.contains("128") || name.contains("v3") ? 128 : 80;
    }

    private static Path findFirst(Path dir, String... names) {
        for (String n : names) {
            Path p = dir.resolve(n);
            if (Files.isRegularFile(p)) return p;
        }
        return null;
    }

    private static String pickInput(List<String> candidates, String... preferred) {
        String m = pickOptional(candidates, preferred);
        if (m != null) return m;
        if (!candidates.isEmpty()) return candidates.get(0);
        throw new IllegalStateException("CTC graph has no inputs/outputs");
    }

    private static String pickOptional(List<String> candidates, String... preferred) {
        for (String p : preferred) {
            for (String c : candidates) {
                if (c.equalsIgnoreCase(p)) return c;
            }
        }
        for (String p : preferred) {
            for (String c : candidates) {
                if (c.toLowerCase(Locale.ROOT).contains(p.toLowerCase(Locale.ROOT))) return c;
            }
        }
        return null;
    }

    @Override
    public void close() {
        try { model.close(); } catch (Exception e) { log.debug("Error closing CTC model", e); }
    }
}
