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

package org.eclipse.deeplearning4j.audio.zipformer;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.audio.decoding.CtcDecoder;
import org.eclipse.deeplearning4j.audio.decoding.RnntDecoder;
import org.eclipse.deeplearning4j.audio.feature.NeMoMelSpectrogram;
import org.eclipse.deeplearning4j.audio.transcription.AudioChunker;
import org.eclipse.deeplearning4j.audio.transcription.StreamingSpeechTranscriber;
import org.eclipse.deeplearning4j.audio.transcription.TranscriptionRequest;
import org.eclipse.deeplearning4j.audio.transcription.TranscriptionResult;
import org.eclipse.deeplearning4j.audio.transcription.TranscriptionSegment;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.ggml.format.GGUFReader;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.samediff.frameworkimport.onnx.importer.OnnxFrameworkImporter;
import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Zipformer-Transducer Speech-to-Text model backed by SameDiff (3-graph stateless RNN-T:
 * {@code encoder}, {@code decoder}, and {@code joiner}).
 *
 * <p>Supports:</p>
 * <ul>
 *   <li>{@code sherpa-onnx} / {@code icefall} / {@code k2} 3-file ONNX directories
 *       ({@code encoder*.onnx} + {@code decoder*.onnx} + {@code joiner*.onnx} +
 *       {@code tokens.txt} / {@code vocab.txt} / {@code tokens.json} / {@code tokenizer.json}),
 *       including multi-variant repositories such as {@code BananaPeelLabs/peel-listen-1} whose
 *       {@code config.json} declares {@code "model_type": "zipformer-transducer"} and {@code versions};</li>
 *   <li>Programmatic SameDiff graph assembly via {@link #fromGraphs} for custom SafeTensors / GGUF
 *       Zipformer-Transducer exports ({@code TelegramMessenger/TinyASR}, {@code amx-community/TinyASR-GGUF});</li>
 *   <li>Embedded {@code audiocpp.embedded_files.*} metadata &amp; vocabulary extraction from
 *       {@code amx-community/TinyASR-GGUF} files via {@link #inspectTinyAsrGguf(Path)}.</li>
 * </ul>
 */
@Slf4j
public class ZipformerTransducerModel implements StreamingSpeechTranscriber {

    public static final int DEFAULT_SAMPLE_RATE = 16000;
    public static final int DEFAULT_MEL_BINS = 80;
    public static final int DEFAULT_SUBSAMPLING_FACTOR = 4; // Zipformer 4x -> 40ms per encoder frame

    public enum DecodingMethod {
        GREEDY,
        MODIFIED_BEAM_SEARCH
    }

    /**
     * Metadata extracted from an {@code amx-community/TinyASR-GGUF} ({@code audiocpp}) container.
     */
    public static final class TinyAsrGgufMetadata {
        private final String family;
        private final String name;
        private final Map<String, String> embeddedFiles;
        private final String[] vocabulary;

        public TinyAsrGgufMetadata(String family, String name,
                                   Map<String, String> embeddedFiles, String[] vocabulary) {
            this.family = family;
            this.name = name;
            this.embeddedFiles = Collections.unmodifiableMap(new LinkedHashMap<>(embeddedFiles));
            this.vocabulary = vocabulary;
        }

        public String getFamily() {
            return family;
        }

        public String getName() {
            return name;
        }

        public Map<String, String> getEmbeddedFiles() {
            return embeddedFiles;
        }

        public String[] getVocabulary() {
            return vocabulary;
        }
    }

    private final SameDiff encoder;
    private final SameDiff decoder;
    private final SameDiff joiner;
    private final NeMoMelSpectrogram melExtractor;
    private final RnntDecoder rnntDecoder;
    private final String[] vocabulary;
    private final int blankId;
    private final int contextSize;
    private final int sampleRateHz;
    private final double frameDurationSeconds;
    private final DecodingMethod decodingMethod;
    private final int maxActivePaths;
    private final double defaultChunkSeconds;

    // Resolved IO names
    private final String encInputName;
    private final String encLensInputName;
    private final String encOutputName;
    private final String encLensOutputName;
    private final boolean encInputTimeFirst;
    private final boolean encOutputChannelFirst;

    private final String decInputName;
    private final String decOutputName;
    private final DataType decInputDtype;

    private final String joinerEncInputName;
    private final String joinerDecInputName;
    private final String joinerOutputName;

    private ZipformerTransducerModel(SameDiff encoder,
                                     SameDiff decoder,
                                     SameDiff joiner,
                                     NeMoMelSpectrogram melExtractor,
                                     String[] vocabulary,
                                     int blankId,
                                     int contextSize,
                                     int sampleRateHz,
                                     int subsamplingFactor,
                                     DecodingMethod decodingMethod,
                                     int maxActivePaths,
                                     double defaultChunkSeconds) {
        this.encoder = encoder;
        this.decoder = decoder;
        this.joiner = joiner;
        this.melExtractor = melExtractor;
        this.vocabulary = vocabulary;
        this.blankId = blankId;
        this.contextSize = Math.max(1, contextSize);
        this.sampleRateHz = sampleRateHz;
        this.frameDurationSeconds = (melExtractor.getHopLength() * (double) subsamplingFactor) / sampleRateHz;
        this.decodingMethod = decodingMethod != null ? decodingMethod : DecodingMethod.MODIFIED_BEAM_SEARCH;
        this.maxActivePaths = Math.max(1, maxActivePaths);
        this.defaultChunkSeconds = defaultChunkSeconds > 0 ? defaultChunkSeconds : 30.0;
        this.rnntDecoder = new RnntDecoder(vocabulary, blankId, this.contextSize, RnntDecoder.DEFAULT_MAX_SYMBOLS_PER_STEP);

        List<String> encIns = encoder.inputs();
        this.encInputName = pickFirstMatching(encIns, "x", "audio_signal", "speech", "input_features", "features");
        this.encLensInputName = pickOptionalMatching(encIns, "x_lens", "length", "speech_lengths", "x_length");
        List<String> encOuts = encoder.outputs();
        this.encOutputName = pickFirstMatching(encOuts, "encoder_out", "outputs", "enc_out");
        this.encLensOutputName = pickOptionalMatching(encOuts, "encoder_out_lens", "encoded_lengths", "encoder_out_length");
        this.encInputTimeFirst = isEncoderInputTimeFirst(encoder, encInputName, melExtractor.getNMels());
        this.encOutputChannelFirst = false;

        List<String> decIns = decoder.inputs();
        this.decInputName = pickFirstMatching(decIns, "y", "targets", "decoder_input", "tokens");
        List<String> decOuts = decoder.outputs();
        this.decOutputName = pickFirstMatching(decOuts, "decoder_out", "outputs", "dec_out");
        SDVariable decInVar = decoder.getVariable(decInputName);
        this.decInputDtype = (decInVar != null && decInVar.dataType() != null && decInVar.dataType().isIntType())
                ? decInVar.dataType() : DataType.INT64;

        List<String> joinIns = joiner.inputs();
        this.joinerEncInputName = pickFirstMatching(joinIns, "encoder_out", "enc_out", "encoder");
        this.joinerDecInputName = pickFirstMatchingExcluding(joinIns, joinerEncInputName,
                "decoder_out", "dec_out", "decoder");
        List<String> joinOuts = joiner.outputs();
        this.joinerOutputName = pickFirstMatching(joinOuts, "logit", "logits", "outputs", "joint_out");
    }

    /**
     * Construct a {@link ZipformerTransducerModel} directly from SameDiff encoder, decoder, and joiner graphs.
     */
    public static ZipformerTransducerModel fromGraphs(SameDiff encoder,
                                                      SameDiff decoder,
                                                      SameDiff joiner,
                                                      String[] vocabulary,
                                                      int blankId,
                                                      int nMels,
                                                      int contextSize,
                                                      int subsamplingFactor,
                                                      DecodingMethod decodingMethod,
                                                      int maxActivePaths) {
        int resolvedMels = nMels > 0 ? nMels : DEFAULT_MEL_BINS;
        int resolvedCtx = contextSize > 0 ? contextSize : inferContextSize(decoder);
        int resolvedSub = subsamplingFactor > 0 ? subsamplingFactor : DEFAULT_SUBSAMPLING_FACTOR;
        return new ZipformerTransducerModel(
                encoder,
                decoder,
                joiner,
                NeMoMelSpectrogram.forMelBins(resolvedMels),
                vocabulary,
                blankId,
                resolvedCtx,
                DEFAULT_SAMPLE_RATE,
                resolvedSub,
                decodingMethod,
                maxActivePaths,
                30.0
        );
    }

    /**
     * Load a Zipformer-Transducer model from a directory (standard {@code sherpa-onnx} 3-file ONNX
     * layout or multi-variant {@code config.json} directory such as {@code BananaPeelLabs/peel-listen-1}).
     */
    public static ZipformerTransducerModel fromDirectory(Path modelDir) throws IOException {
        return fromDirectory(modelDir, null);
    }

    /**
     * Load a Zipformer-Transducer model from a directory, optionally selecting a named variant from
     * {@code config.json} {@code versions} (e.g. {@code "46mb"} or {@code "71mb"}).
     */
    public static ZipformerTransducerModel fromDirectory(Path modelDir, String variant) throws IOException {
        if (modelDir == null || !Files.isDirectory(modelDir)) {
            throw new IOException("Zipformer-Transducer model directory does not exist: " + modelDir);
        }

        DecodingMethod decodingMethod = DecodingMethod.MODIFIED_BEAM_SEARCH;
        int maxActivePaths = RnntDecoder.DEFAULT_MAX_ACTIVE_PATHS;
        int sampleRate = DEFAULT_SAMPLE_RATE;
        int nMels = DEFAULT_MEL_BINS;
        int subsamplingFactor = DEFAULT_SUBSAMPLING_FACTOR;
        double maxChunkSeconds = 30.0;

        Path encoderFile = null;
        Path decoderFile = null;
        Path joinerFile = null;
        Path vocabFile = null;

        Path cfgFile = modelDir.resolve("config.json");
        if (Files.isRegularFile(cfgFile)) {
            JsonNode cfg = new ObjectMapper().readTree(cfgFile.toFile());
            String dm = cfg.path("decoding_method").asText("");
            if ("greedy_search".equalsIgnoreCase(dm) || "greedy".equalsIgnoreCase(dm)) {
                decodingMethod = DecodingMethod.GREEDY;
            }
            if (cfg.has("max_active_paths")) {
                maxActivePaths = Math.max(1, cfg.path("max_active_paths").asInt(maxActivePaths));
            }
            if (cfg.has("sample_rate")) {
                sampleRate = cfg.path("sample_rate").asInt(sampleRate);
            }
            if (cfg.has("num_mel_bins")) {
                nMels = cfg.path("num_mel_bins").asInt(nMels);
            }
            if (cfg.has("subsampling_factor")) {
                subsamplingFactor = cfg.path("subsampling_factor").asInt(subsamplingFactor);
            }
            if (cfg.has("max_seconds_per_piece")) {
                maxChunkSeconds = cfg.path("max_seconds_per_piece").asDouble(maxChunkSeconds);
            }

            JsonNode versions = cfg.get("versions");
            if (versions != null && versions.isObject() && versions.size() > 0) {
                JsonNode selected = (variant != null && versions.has(variant))
                        ? versions.get(variant)
                        : versions.elements().next();
                if (selected != null && selected.isObject()) {
                    encoderFile = resolveIfPresent(modelDir, selected.path("encoder").asText(null));
                    decoderFile = resolveIfPresent(modelDir, selected.path("decoder").asText(null));
                    joinerFile = resolveIfPresent(modelDir, selected.path("joiner").asText(null));
                    vocabFile = resolveIfPresent(modelDir, selected.path("tokens").asText(null));
                }
            }
        }

        if (encoderFile == null) {
            encoderFile = findMatchingOnnx(modelDir, "encoder");
        }
        if (decoderFile == null) {
            decoderFile = findMatchingOnnx(modelDir, "decoder");
        }
        if (joinerFile == null) {
            joinerFile = findMatchingOnnx(modelDir, "joiner");
        }
        if (vocabFile == null) {
            vocabFile = findFirstExisting(modelDir, "tokens.txt", "tokens.json", "vocab.txt", "tokenizer.json");
        }

        if (encoderFile == null || decoderFile == null || joinerFile == null) {
            throw new IOException("Zipformer-Transducer requires encoder/decoder/joiner ONNX files in " + modelDir
                    + " (found encoder=" + encoderFile + ", decoder=" + decoderFile + ", joiner=" + joinerFile + ")");
        }
        if (vocabFile == null) {
            throw new IOException("Zipformer-Transducer vocabulary (tokens.txt / tokens.json / vocab.txt / tokenizer.json) "
                    + "not found in " + modelDir);
        }

        String[] vocab = loadVocabulary(vocabFile);
        int blankId = CtcDecoder.detectBlankId(vocab);

        OnnxFrameworkImporter importer = new OnnxFrameworkImporter();
        log.info("Loading Zipformer-Transducer encoder from {}...", encoderFile);
        SameDiff encoder = importer.runImport(encoderFile.toAbsolutePath().toString(), Collections.emptyMap(), false, false);
        log.info("Loading Zipformer-Transducer decoder from {}...", decoderFile);
        SameDiff decoder = importer.runImport(decoderFile.toAbsolutePath().toString(), Collections.emptyMap(), false, false);
        log.info("Loading Zipformer-Transducer joiner from {}...", joinerFile);
        SameDiff joiner = importer.runImport(joinerFile.toAbsolutePath().toString(), Collections.emptyMap(), false, false);

        int contextSize = inferContextSize(decoder);
        log.info("Loaded Zipformer-Transducer (nMels={}, vocab={}, blankId={}, contextSize={}, decoding={}, maxActivePaths={})",
                nMels, vocab.length, blankId, contextSize, decodingMethod, maxActivePaths);

        return new ZipformerTransducerModel(
                encoder,
                decoder,
                joiner,
                NeMoMelSpectrogram.forMelBins(nMels),
                vocab,
                blankId,
                contextSize,
                sampleRate,
                subsamplingFactor,
                decodingMethod,
                maxActivePaths,
                maxChunkSeconds
        );
    }

    /**
     * Inspect an {@code amx-community/TinyASR-GGUF} ({@code general.architecture = "audiocpp"},
     * {@code audiocpp.model_spec.family = "tinyasr"}) file without loading tensor weights, extracting
     * embedded {@code config.json}, {@code tokens.json}, and vocabulary tokens.
     */
    public static TinyAsrGgufMetadata inspectTinyAsrGguf(Path ggufPath) throws IOException {
        if (ggufPath == null || !Files.isRegularFile(ggufPath)) {
            throw new IOException("TinyASR GGUF file does not exist: " + ggufPath);
        }
        try (GGUFReader reader = new GGUFReader(ggufPath.toFile())) {
            reader.readHeader();
            GGMLMetadata meta = reader.getMetadata();
            Map<String, Object> raw = meta != null && meta.getRawMetadata() != null
                    ? meta.getRawMetadata() : Map.of();
            String family = raw.get("audiocpp.model_spec.family") != null
                    ? raw.get("audiocpp.model_spec.family").toString() : "";
            String name = raw.get("general.name") != null
                    ? raw.get("general.name").toString() : ggufPath.getFileName().toString();
            Map<String, String> embedded = extractEmbeddedFiles(raw);
            String[] vocab = new String[0];
            if (embedded.containsKey("tokens.json")) {
                vocab = parseTokensJson(embedded.get("tokens.json"));
            }
            return new TinyAsrGgufMetadata(family, name, embedded, vocab);
        } catch (Exception e) {
            if (e instanceof IOException) {
                throw (IOException) e;
            }
            throw new IOException("Failed to inspect TinyASR GGUF header: " + ggufPath, e);
        }
    }

    /**
     * Probe whether a GGUF file is an {@code audiocpp} {@code tinyasr} Zipformer-Transducer package.
     */
    public static boolean isTinyAsrGguf(Path ggufPath) {
        if (ggufPath == null || !Files.isRegularFile(ggufPath)) {
            return false;
        }
        try (GGUFReader reader = new GGUFReader(ggufPath.toFile())) {
            reader.readHeader();
            GGMLMetadata meta = reader.getMetadata();
            if (meta == null) {
                return false;
            }
            String arch = meta.getArchitecture();
            Map<String, Object> raw = meta.getRawMetadata();
            if ("audiocpp".equalsIgnoreCase(arch) && raw != null) {
                Object family = raw.get("audiocpp.model_spec.family");
                if (family != null && "tinyasr".equalsIgnoreCase(family.toString().trim())) {
                    return true;
                }
            }
            return "tinyasr".equalsIgnoreCase(arch) || "zipformer".equalsIgnoreCase(arch);
        } catch (Exception ignored) {
            return false;
        }
    }

    /**
     * Load vocabulary from {@code tokens.txt}, {@code vocab.txt}, {@code tokenizer.json}, or
     * TinyASR-style {@code tokens.json}.
     */
    public static String[] loadVocabulary(Path vocabFile) throws IOException {
        String lower = vocabFile.getFileName().toString().toLowerCase(Locale.ROOT);
        if (lower.endsWith("tokens.json")) {
            return parseTokensJson(Files.readString(vocabFile, StandardCharsets.UTF_8));
        }
        return CtcDecoder.loadVocabulary(vocabFile);
    }

    public static String[] parseTokensJson(String json) throws IOException {
        JsonNode root = new ObjectMapper().readTree(json);
        if (root.isArray()) {
            String[] vocab = new String[root.size()];
            for (int i = 0; i < root.size(); i++) {
                vocab[i] = root.get(i).asText("");
            }
            return vocab;
        }
        if (root.isObject()) {
            if (root.has("tokens") && root.get("tokens").isArray()) {
                JsonNode arr = root.get("tokens");
                String[] vocab = new String[arr.size()];
                for (int i = 0; i < arr.size(); i++) {
                    vocab[i] = arr.get(i).asText("");
                }
                return vocab;
            }
            int maxId = -1;
            Map<Integer, String> byId = new HashMap<>();
            Iterator<Map.Entry<String, JsonNode>> fields = root.fields();
            while (fields.hasNext()) {
                Map.Entry<String, JsonNode> e = fields.next();
                try {
                    int id = Integer.parseInt(e.getKey());
                    byId.put(id, e.getValue().asText(""));
                    if (id > maxId) maxId = id;
                } catch (NumberFormatException ignored) {
                    if (e.getValue().isInt()) {
                        int id = e.getValue().asInt();
                        byId.put(id, e.getKey());
                        if (id > maxId) maxId = id;
                    }
                }
            }
            if (maxId >= 0) {
                String[] vocab = new String[maxId + 1];
                for (int i = 0; i <= maxId; i++) {
                    vocab[i] = byId.getOrDefault(i, "");
                }
                return vocab;
            }
        }
        throw new IOException("Unsupported tokens.json structure");
    }

    @Override
    public int getExpectedSampleRateHz() {
        return sampleRateHz;
    }

    public DecodingMethod getDecodingMethod() {
        return decodingMethod;
    }

    public int getMaxActivePaths() {
        return maxActivePaths;
    }

    public int getContextSize() {
        return contextSize;
    }

    public String[] getVocabulary() {
        return vocabulary.clone();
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
                    .metadataEntry("architecture", "zipformer-transducer")
                    .build();
        }

        double maxChunk = request.getChunkLengthSeconds() > 0
                ? request.getChunkLengthSeconds() : defaultChunkSeconds;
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
                .metadataEntry("architecture", "zipformer-transducer")
                .metadataEntry("decodingMethod", decodingMethod.name().toLowerCase(Locale.ROOT))
                .metadataEntry("nMels", melExtractor.getNMels());
        for (TranscriptionSegment seg : allSegments) {
            builder.segment(seg);
        }
        return builder.build();
    }

    private TranscriptionResult transcribeWindow(float[] monoSamples, double timeOffsetSeconds) throws Exception {
        INDArray melNct = melExtractor.extractFeatures(monoSamples); // [1, nMels, T_mel]
        long melFrames = melNct.size(2);
        INDArray encInput = encInputTimeFirst ? melNct.permute(0, 2, 1).dup('c') : melNct;
        INDArray melLens = Nd4j.createFromArray(new long[]{melFrames}).castTo(DataType.INT64);

        Map<String, INDArray> encInputs = new HashMap<>();
        encInputs.put(encInputName, encInput);
        if (encLensInputName != null) {
            encInputs.put(encLensInputName, melLens);
        }

        List<String> encOuts = new ArrayList<>();
        encOuts.add(encOutputName);
        if (encLensOutputName != null) {
            encOuts.add(encLensOutputName);
        }

        INDArray encoderOut = null;
        try {
            Map<String, INDArray> encResults = encoder.output(encInputs, encOuts.toArray(new String[0]));
            encoderOut = encResults.get(encOutputName);
            boolean chFirst = inferEncoderOutputChannelFirst(encoderOut);
            int numEncFrames;
            if (encLensOutputName != null && encResults.containsKey(encLensOutputName)) {
                numEncFrames = (int) encResults.get(encLensOutputName).getLong(0);
            } else {
                numEncFrames = (int) (chFirst ? encoderOut.size(2) : encoderOut.size(1));
            }
            int encDim = (int) (chFirst ? encoderOut.size(1) : encoderOut.size(2));
            final INDArray encRef = encoderOut;

            RnntDecoder.DecoderPredictor<INDArray> predictor = context -> {
                long[] ctxLong = new long[context.length];
                for (int i = 0; i < context.length; i++) {
                    ctxLong[i] = context[i];
                }
                INDArray y = Nd4j.createFromArray(ctxLong).reshape('c', 1, context.length).castTo(decInputDtype);
                Map<String, INDArray> decIn = Collections.singletonMap(decInputName, y);
                try {
                    Map<String, INDArray> decRes = decoder.output(decIn, decOutputName);
                    INDArray rawOut = decRes.get(decOutputName);
                    return rawOut.rank() == 2 ? rawOut.dup('c') : rawOut.reshape('c', 1, rawOut.length()).dup('c');
                } finally {
                    y.close();
                }
            };

            RnntDecoder.JoinerScorer<INDArray> joinerScorer = (frameIdx, decOut) -> {
                INDArray frame = chFirst
                        ? encRef.get(NDArrayIndex.point(0), NDArrayIndex.all(), NDArrayIndex.point(frameIdx))
                                .reshape('c', 1, encDim)
                        : encRef.get(NDArrayIndex.point(0), NDArrayIndex.point(frameIdx), NDArrayIndex.all())
                                .reshape('c', 1, encDim);
                Map<String, INDArray> jIn = new HashMap<>();
                jIn.put(joinerEncInputName, frame);
                jIn.put(joinerDecInputName, decOut);
                Map<String, INDArray> jRes = joiner.output(jIn, joinerOutputName);
                INDArray logitsArr = jRes.get(joinerOutputName);
                return logitsArr.castTo(DataType.FLOAT).reshape(logitsArr.length()).toFloatVector();
            };

            if (decodingMethod == DecodingMethod.MODIFIED_BEAM_SEARCH) {
                return rnntDecoder.decodeModifiedBeamSearch(
                        numEncFrames, predictor, joinerScorer, maxActivePaths, frameDurationSeconds, timeOffsetSeconds);
            }
            return rnntDecoder.decodeGreedy(
                    numEncFrames, predictor, joinerScorer, frameDurationSeconds, timeOffsetSeconds);
        } finally {
            if (encInput != melNct && !encInput.wasClosed()) {
                encInput.close();
            }
            if (!melNct.wasClosed()) {
                melNct.close();
            }
            if (!melLens.wasClosed()) {
                melLens.close();
            }
        }
    }

    @Override
    public void close() {
        // SameDiff graphs are garbage-collected / workspace-managed
    }

    private boolean inferEncoderOutputChannelFirst(INDArray encoderOut) {
        if (encOutputChannelFirst) {
            return true;
        }
        return encoderOut.rank() == 3 && encoderOut.size(1) > encoderOut.size(2) && encoderOut.size(1) >= 256
                && encoderOut.size(2) < 64;
    }

    private static boolean isEncoderInputTimeFirst(SameDiff encoder, String inputName, int nMels) {
        SDVariable var = encoder.getVariable(inputName);
        if (var != null && var.getShape() != null && var.getShape().length == 3) {
            long d1 = var.getShape()[1];
            long d2 = var.getShape()[2];
            if (d2 == nMels && d1 != nMels) {
                return true;
            }
            if (d1 == nMels && d2 != nMels) {
                return false;
            }
        }
        // k2 / sherpa-onnx Zipformer default is [batch, time, nMels]
        return true;
    }

    private static int inferContextSize(SameDiff decoder) {
        for (String name : decoder.inputs()) {
            SDVariable v = decoder.getVariable(name);
            if (v != null && v.getShape() != null && v.getShape().length == 2 && v.getShape()[1] > 0) {
                return (int) v.getShape()[1];
            }
        }
        return RnntDecoder.DEFAULT_CONTEXT_SIZE;
    }

    private static Map<String, String> extractEmbeddedFiles(Map<String, Object> raw) {
        Map<String, String> out = new LinkedHashMap<>();
        Object namesObj = raw.get("audiocpp.embedded_files.names");
        Object offsetsObj = raw.get("audiocpp.embedded_files.offsets");
        Object dataObj = raw.get("audiocpp.embedded_files.data");
        if (!(namesObj instanceof List) || offsetsObj == null || dataObj == null) {
            return out;
        }
        List<?> names = (List<?>) namesObj;
        long[] offsets = toLongArray(offsetsObj);
        byte[] bytes = toByteArray(dataObj);
        if (offsets == null || bytes == null || offsets.length < names.size() + 1) {
            return out;
        }
        for (int i = 0; i < names.size(); i++) {
            int start = (int) offsets[i];
            int end = (int) offsets[i + 1];
            if (start >= 0 && end >= start && end <= bytes.length) {
                out.put(names.get(i).toString(), new String(bytes, start, end - start, StandardCharsets.UTF_8));
            }
        }
        return out;
    }

    private static long[] toLongArray(Object obj) {
        if (obj instanceof long[]) {
            return (long[]) obj;
        }
        if (obj instanceof int[]) {
            int[] a = (int[]) obj;
            long[] r = new long[a.length];
            for (int i = 0; i < a.length; i++) r[i] = a[i];
            return r;
        }
        if (obj instanceof List) {
            List<?> l = (List<?>) obj;
            long[] r = new long[l.size()];
            for (int i = 0; i < l.size(); i++) {
                r[i] = ((Number) l.get(i)).longValue();
            }
            return r;
        }
        return null;
    }

    private static byte[] toByteArray(Object obj) {
        if (obj instanceof byte[]) {
            return (byte[]) obj;
        }
        if (obj instanceof List) {
            List<?> l = (List<?>) obj;
            byte[] r = new byte[l.size()];
            for (int i = 0; i < l.size(); i++) {
                r[i] = ((Number) l.get(i)).byteValue();
            }
            return r;
        }
        return null;
    }

    private static Path resolveIfPresent(Path dir, String rel) {
        if (rel == null || rel.isBlank()) {
            return null;
        }
        Path p = dir.resolve(rel);
        return Files.isRegularFile(p) ? p : null;
    }

    private static Path findMatchingOnnx(Path dir, String role) throws IOException {
        Path direct = findFirstExisting(dir,
                role + ".onnx", role + ".int8.onnx",
                role + "-model.onnx", role + "-model.int8.onnx");
        if (direct != null) {
            return direct;
        }
        try (var stream = Files.list(dir)) {
            return stream
                    .filter(Files::isRegularFile)
                    .filter(p -> {
                        String n = p.getFileName().toString().toLowerCase(Locale.ROOT);
                        return n.startsWith(role) && n.endsWith(".onnx") && !n.contains("decoder_joint");
                    })
                    .sorted()
                    .findFirst()
                    .orElse(null);
        }
    }

    private static Path findFirstExisting(Path dir, String... names) {
        for (String n : names) {
            Path p = dir.resolve(n);
            if (Files.isRegularFile(p)) {
                return p;
            }
        }
        return null;
    }

    private static String pickFirstMatching(List<String> available, String... preferred) {
        for (String p : preferred) {
            for (String a : available) {
                if (a.equalsIgnoreCase(p)) {
                    return a;
                }
            }
        }
        for (String p : preferred) {
            for (String a : available) {
                if (a.toLowerCase(Locale.ROOT).contains(p.toLowerCase(Locale.ROOT))) {
                    return a;
                }
            }
        }
        return available.isEmpty() ? preferred[0] : available.get(0);
    }

    private static String pickFirstMatchingExcluding(List<String> available, String exclude, String... preferred) {
        List<String> filtered = new ArrayList<>();
        for (String a : available) {
            if (!a.equals(exclude)) {
                filtered.add(a);
            }
        }
        return pickFirstMatching(filtered, preferred);
    }

    private static String pickOptionalMatching(List<String> available, String... preferred) {
        for (String p : preferred) {
            for (String a : available) {
                if (a.equalsIgnoreCase(p)) {
                    return a;
                }
            }
        }
        for (String p : preferred) {
            for (String a : available) {
                if (a.toLowerCase(Locale.ROOT).contains(p.toLowerCase(Locale.ROOT))) {
                    return a;
                }
            }
        }
        return null;
    }
}
