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

package org.eclipse.deeplearning4j.audio.parakeet;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.audio.decoding.CtcDecoder;
import org.eclipse.deeplearning4j.audio.decoding.TdtDecoder;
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
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.samediff.frameworkimport.onnx.importer.OnnxFrameworkImporter;
import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * NVIDIA Parakeet TDT (v2 / v3) and FastConformer RNN-T Speech-to-Text model
 * backed by SameDiff ONNX import.
 *
 * <p>Supports standard onnx-asr / sherpa-onnx / NeMo ONNX exports containing:</p>
 * <ul>
 *   <li>{@code encoder-model.onnx} (or {@code encoder.onnx} / {@code encoder-model.int8.onnx})</li>
 *   <li>{@code decoder_joint-model.onnx} (or {@code decoder_joint.onnx} / {@code decoder_joint-model.int8.onnx})</li>
 *   <li>{@code vocab.txt}, {@code tokens.txt}, or {@code tokenizer.json}</li>
 *   <li>optional {@code config.json} / {@code nemo128.onnx} metadata</li>
 * </ul>
 * <p>Automatically detects 80-bin (Parakeet TDT v2) vs 128-bin (Parakeet TDT v3) mel features,
 * TDT duration logits ({@code [0, 1, 2, 3, 4]}) vs plain RNN-T, and recurrent LSTM state shapes.</p>
 */
@Slf4j
public class ParakeetTdtModel implements StreamingSpeechTranscriber {

    private static final int DEFAULT_SAMPLE_RATE = 16000;
    private static final int DEFAULT_SUBSAMPLING_FACTOR = 8; // FastConformer 8x -> 80ms per encoder frame

    private final SameDiff encoder;
    private final SameDiff decoderJoint;
    private final NeMoMelSpectrogram melExtractor;
    private final TdtDecoder tdtDecoder;
    private final String[] vocabulary;
    private final int blankId;
    private final int numDurations;
    private final int sampleRateHz;
    private final double frameDurationSeconds;
    private final int lstmLayers;
    private final int lstmHiddenSize;

    // Resolved IO placeholder / output names
    private final String encAudioInput;
    private final String encLengthInput;
    private final String encOutputsName;
    private final String encEncodedLenName;
    private final String decEncoderInput;
    private final String decTargetInput;
    private final String decTargetLenInput;
    private final String decState1Input;
    private final String decState2Input;
    private final String decOutputsName;
    private final String decState1Out;
    private final String decState2Out;

    private ParakeetTdtModel(SameDiff encoder,
                             SameDiff decoderJoint,
                             NeMoMelSpectrogram melExtractor,
                             String[] vocabulary,
                             int blankId,
                             int[] durations,
                             int sampleRateHz,
                             int subsamplingFactor,
                             int lstmLayers,
                             int lstmHiddenSize) {
        this.encoder = encoder;
        this.decoderJoint = decoderJoint;
        this.melExtractor = melExtractor;
        this.vocabulary = vocabulary;
        this.blankId = blankId;
        this.numDurations = durations != null ? durations.length : 0;
        this.tdtDecoder = new TdtDecoder(vocabulary, blankId, durations);
        this.sampleRateHz = sampleRateHz;
        this.frameDurationSeconds = (double) (subsamplingFactor * melExtractor.getHopLength()) / sampleRateHz;
        this.lstmLayers = lstmLayers;
        this.lstmHiddenSize = lstmHiddenSize;

        List<String> encIns = encoder.inputs();
        this.encAudioInput = pickFirstMatching(encIns, "audio_signal", "features", "input_features", "x");
        this.encLengthInput = pickOptionalMatching(encIns, "length", "audio_lengths", "x_lens");

        List<String> encOuts = encoder.outputs();
        this.encOutputsName = pickFirstMatching(encOuts, "outputs", "encoder_out", "encoded", "last_hidden_state");
        this.encEncodedLenName = pickOptionalMatching(encOuts, "encoded_lengths", "encoder_out_lens", "length");

        List<String> decIns = decoderJoint.inputs();
        this.decEncoderInput = pickFirstMatching(decIns, "encoder_outputs", "encoder_out", "enc");
        this.decTargetInput = pickFirstMatching(decIns, "targets", "y", "decoder_input");
        this.decTargetLenInput = pickOptionalMatching(decIns, "target_length", "target_lengths");
        this.decState1Input = pickOptionalMatching(decIns, "input_states_1", "states_1", "h", "state_h");
        this.decState2Input = pickOptionalMatching(decIns, "input_states_2", "states_2", "c", "state_c");

        List<String> decOuts = decoderJoint.outputs();
        this.decOutputsName = pickFirstMatching(decOuts, "outputs", "logits", "joint_out");
        this.decState1Out = pickOptionalMatching(decOuts, "output_states_1", "next_states_1", "next_h");
        this.decState2Out = pickOptionalMatching(decOuts, "output_states_2", "next_states_2", "next_c");
    }

    /**
     * Load a Parakeet TDT / RNN-T model from an ONNX directory.
     */
    public static ParakeetTdtModel fromDirectory(Path modelDir) throws IOException {
        if (modelDir == null || !Files.isDirectory(modelDir)) {
            throw new IOException("Parakeet model directory does not exist: " + modelDir);
        }
        Path encoderFile = findFirstExisting(modelDir,
                "encoder-model.onnx", "encoder.onnx", "encoder-model.int8.onnx", "encoder.int8.onnx");
        Path decoderJointFile = findFirstExisting(modelDir,
                "decoder_joint-model.onnx", "decoder_joint.onnx",
                "decoder_joint-model.int8.onnx", "decoder_joint.int8.onnx");
        Path vocabFile = findFirstExisting(modelDir,
                "vocab.txt", "tokens.txt", "tokenizer.json");

        if (encoderFile == null) {
            throw new IOException("Parakeet encoder ONNX not found in " + modelDir);
        }
        if (decoderJointFile == null) {
            throw new IOException("Parakeet decoder_joint ONNX not found in " + modelDir);
        }
        if (vocabFile == null) {
            throw new IOException("Parakeet vocabulary (vocab.txt / tokens.txt / tokenizer.json) not found in " + modelDir);
        }

        String[] vocab = CtcDecoder.loadVocabulary(vocabFile);
        int blankId = CtcDecoder.detectBlankId(vocab);

        int nMels = detectMelBins(modelDir, 80);
        int subsamplingFactor = DEFAULT_SUBSAMPLING_FACTOR;
        int[] durations = detectDurations(modelDir);

        OnnxFrameworkImporter importer = new OnnxFrameworkImporter();
        log.info("Loading Parakeet encoder from {}...", encoderFile);
        SameDiff encoder = importer.runImport(encoderFile.toAbsolutePath().toString(), Collections.emptyMap(), false, false);

        // Refine nMels from encoder input shape if statically declared (e.g. [batch, 128, time])
        int graphMels = inferMelBinsFromGraph(encoder);
        if (graphMels > 0) {
            nMels = graphMels;
        }

        log.info("Loading Parakeet decoder_joint from {}...", decoderJointFile);
        SameDiff decoderJoint = importer.runImport(decoderJointFile.toAbsolutePath().toString(), Collections.emptyMap(), false, false);

        int[] lstmShape = inferLstmStateShape(decoderJoint);
        int lstmLayers = lstmShape[0];
        int lstmHidden = lstmShape[1];

        log.info("Loaded Parakeet TDT model (nMels={}, vocab={}, blankId={}, durations={}, lstm=[{}, {}])",
                nMels, vocab.length, blankId, Arrays.toString(durations), lstmLayers, lstmHidden);

        return new ParakeetTdtModel(
                encoder,
                decoderJoint,
                NeMoMelSpectrogram.forMelBins(nMels),
                vocab,
                blankId,
                durations,
                DEFAULT_SAMPLE_RATE,
                subsamplingFactor,
                lstmLayers,
                lstmHidden
        );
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
            TranscriptionResult chunkRes = transcribeWindow(window.getSamples(), window.getOffsetSeconds());
            mergedText = AudioChunker.mergeOverlappingText(mergedText, chunkRes.getText());
            for (TranscriptionSegment seg : chunkRes.getSegments()) {
                allSegments.add(seg);
                if (segmentConsumer != null) {
                    segmentConsumer.accept(seg);
                }
            }
        }

        TranscriptionResult.TranscriptionResultBuilder builder = TranscriptionResult.builder()
                .text(mergedText.trim())
                .language(request.getLanguage() != null ? request.getLanguage() : "en")
                .durationSeconds(totalDuration)
                .metadataEntry("architecture", numDurations > 0 ? "parakeet-tdt" : "parakeet-rnnt")
                .metadataEntry("nMels", melExtractor.getNMels());
        for (TranscriptionSegment seg : allSegments) {
            builder.segment(seg);
        }
        return builder.build();
    }

    private TranscriptionResult transcribeWindow(float[] monoSamples, double timeOffsetSeconds) throws Exception {
        INDArray mel = melExtractor.extractFeatures(monoSamples); // [1, nMels, T_mel]
        long melFrames = mel.size(2);
        INDArray melLen = Nd4j.createFromArray(new long[]{melFrames});

        Map<String, INDArray> encInputs = new HashMap<>();
        encInputs.put(encAudioInput, mel);
        if (encLengthInput != null) {
            encInputs.put(encLengthInput, melLen);
        }

        List<String> encReqOuts = new ArrayList<>();
        encReqOuts.add(encOutputsName);
        if (encEncodedLenName != null) {
            encReqOuts.add(encEncodedLenName);
        }

        INDArray encoderOut = null;
        int numEncFrames;
        try {
            Map<String, INDArray> encResults = encoder.output(encInputs, encReqOuts.toArray(new String[0]));
            encoderOut = encResults.get(encOutputsName);
            boolean channelFirst = isEncoderChannelFirst(encoder, encOutputsName, encoderOut);
            if (encEncodedLenName != null && encResults.containsKey(encEncodedLenName)) {
                numEncFrames = (int) encResults.get(encEncodedLenName).getLong(0);
            } else {
                // NeMo FastConformer outputs [B, D, T] (channelFirst=true); some custom exports use [B, T, D].
                numEncFrames = (int) (channelFirst ? encoderOut.size(2) : encoderOut.size(1));
            }
            int encDim = (int) (channelFirst ? encoderOut.size(1) : encoderOut.size(2));
            final INDArray encRef = encoderOut;
            final boolean isChFirst = channelFirst;

            INDArray[] initState = new INDArray[]{
                    Nd4j.zeros(DataType.FLOAT, lstmLayers, 1, lstmHiddenSize),
                    Nd4j.zeros(DataType.FLOAT, lstmLayers, 1, lstmHiddenSize)
            };

            try {
                return tdtDecoder.decode(numEncFrames, initState, (frameIdx, lastToken, state) -> {
                    INDArray frameSlice = isChFirst
                            ? encRef.get(NDArrayIndex.point(0), NDArrayIndex.all(), NDArrayIndex.point(frameIdx))
                                    .reshape(1, encDim, 1)
                            : encRef.get(NDArrayIndex.point(0), NDArrayIndex.point(frameIdx), NDArrayIndex.all())
                                    .reshape(1, 1, encDim);

                    Map<String, INDArray> decInputs = new HashMap<>();
                    decInputs.put(decEncoderInput, frameSlice);
                    decInputs.put(decTargetInput, Nd4j.createFromArray(new int[][]{{lastToken}}).castTo(DataType.INT32));
                    if (decTargetLenInput != null) {
                        decInputs.put(decTargetLenInput, Nd4j.createFromArray(new int[]{1}).castTo(DataType.INT32));
                    }
                    if (decState1Input != null) {
                        decInputs.put(decState1Input, state[0]);
                    }
                    if (decState2Input != null) {
                        decInputs.put(decState2Input, state[1]);
                    }

                    List<String> decReqOuts = new ArrayList<>();
                    decReqOuts.add(decOutputsName);
                    if (decState1Out != null) decReqOuts.add(decState1Out);
                    if (decState2Out != null) decReqOuts.add(decState2Out);

                    Map<String, INDArray> decRes = decoderJoint.output(decInputs, decReqOuts.toArray(new String[0]));
                    INDArray logitsArr = decRes.get(decOutputsName);
                    float[] allLogits = logitsArr.data().asFloat();

                    int tokenLogitCount = Math.min(allLogits.length, vocabulary.length);
                    float[] tokenLogits = Arrays.copyOfRange(allLogits, 0, tokenLogitCount);
                    float[] durLogits = null;
                    if (numDurations > 0 && allLogits.length >= tokenLogitCount + numDurations) {
                        durLogits = Arrays.copyOfRange(allLogits, tokenLogitCount, tokenLogitCount + numDurations);
                    }

                    INDArray[] nextState = new INDArray[]{
                            decState1Out != null && decRes.containsKey(decState1Out) ? decRes.get(decState1Out) : state[0],
                            decState2Out != null && decRes.containsKey(decState2Out) ? decRes.get(decState2Out) : state[1]
                    };
                    return new TdtDecoder.StepOutput<>(tokenLogits, durLogits, nextState);
                }, frameDurationSeconds, timeOffsetSeconds);
            } finally {
                initState[0].close();
                initState[1].close();
            }
        } finally {
            mel.close();
            melLen.close();
            if (encoderOut != null) {
                encoderOut.close();
            }
        }
    }

    private static boolean isEncoderChannelFirst(SameDiff encoder, String outputName, INDArray encOut) {
        if (encOut.rank() != 3) {
            return true;
        }
        SDVariable outVar = encoder.getVariable(outputName);
        if (outVar != null && outVar.getShape() != null && outVar.getShape().length == 3) {
            long d1 = outVar.getShape()[1];
            long d2 = outVar.getShape()[2];
            if (d1 > 0 && d2 <= 0) return true;  // [B, D, -1]
            if (d2 > 0 && d1 <= 0) return false; // [B, -1, D]
        }
        // Default NeMo FastConformer convention: [B, D, T]
        return true;
    }

    private static int detectMelBins(Path modelDir, int defaultBins) {
        Path cfg = modelDir.resolve("config.json");
        if (Files.isRegularFile(cfg)) {
            try {
                JsonNode root = new ObjectMapper().readTree(cfg.toFile());
                if (root.has("features_size")) return root.get("features_size").asInt(defaultBins);
                if (root.has("n_mels")) return root.get("n_mels").asInt(defaultBins);
                if (root.has("preprocessor") && root.get("preprocessor").has("features")) {
                    return root.get("preprocessor").get("features").asInt(defaultBins);
                }
            } catch (IOException ignored) {
                // Fall back to filename heuristic
            }
        }
        String dirName = modelDir.getFileName().toString().toLowerCase(Locale.ROOT);
        if (dirName.contains("v3") || dirName.contains("128") || Files.exists(modelDir.resolve("nemo128.onnx"))) {
            return 128;
        }
        return defaultBins;
    }

    private static int[] detectDurations(Path modelDir) {
        Path cfg = modelDir.resolve("config.json");
        if (Files.isRegularFile(cfg)) {
            try {
                JsonNode root = new ObjectMapper().readTree(cfg.toFile());
                if (root.has("durations") && root.get("durations").isArray()) {
                    JsonNode arr = root.get("durations");
                    int[] d = new int[arr.size()];
                    for (int i = 0; i < arr.size(); i++) d[i] = arr.get(i).asInt();
                    return d;
                }
                String modelType = root.path("model_type").asText("").toLowerCase(Locale.ROOT);
                if (modelType.contains("rnnt") && !modelType.contains("tdt")) {
                    return new int[0];
                }
            } catch (IOException ignored) {
                // Use default TDT durations
            }
        }
        String dirName = modelDir.getFileName().toString().toLowerCase(Locale.ROOT);
        if (dirName.contains("rnnt") && !dirName.contains("tdt")) {
            return new int[0];
        }
        return TdtDecoder.DEFAULT_PARAKEET_TDT_DURATIONS;
    }

    private static int inferMelBinsFromGraph(SameDiff encoder) {
        for (String inName : encoder.inputs()) {
            SDVariable v = encoder.getVariable(inName);
            if (v != null && v.getShape() != null && v.getShape().length == 3) {
                long d1 = v.getShape()[1];
                if (d1 == 80 || d1 == 128 || d1 == 64) {
                    return (int) d1;
                }
            }
        }
        return -1;
    }

    private static int[] inferLstmStateShape(SameDiff decoderJoint) {
        for (String inName : decoderJoint.inputs()) {
            String lower = inName.toLowerCase(Locale.ROOT);
            if (lower.contains("state") || lower.equals("h") || lower.equals("c")) {
                SDVariable v = decoderJoint.getVariable(inName);
                if (v != null && v.getShape() != null && v.getShape().length == 3) {
                    int layers = v.getShape()[0] > 0 ? (int) v.getShape()[0] : 2;
                    int hidden = v.getShape()[2] > 0 ? (int) v.getShape()[2] : 640;
                    return new int[]{layers, hidden};
                }
            }
        }
        return new int[]{2, 640}; // Parakeet 0.6B default: 2-layer 640-dim LSTM
    }

    private static Path findFirstExisting(Path dir, String... names) {
        for (String name : names) {
            Path p = dir.resolve(name);
            if (Files.isRegularFile(p)) return p;
        }
        return null;
    }

    private static String pickFirstMatching(List<String> candidates, String... preferred) {
        String match = pickOptionalMatching(candidates, preferred);
        if (match != null) return match;
        if (!candidates.isEmpty()) return candidates.get(0);
        throw new IllegalStateException("Graph has no inputs/outputs matching " + Arrays.toString(preferred));
    }

    private static String pickOptionalMatching(List<String> candidates, String... preferred) {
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
        try { encoder.close(); } catch (Exception e) { log.debug("Error closing Parakeet encoder", e); }
        try { decoderJoint.close(); } catch (Exception e) { log.debug("Error closing Parakeet decoder_joint", e); }
    }
}
