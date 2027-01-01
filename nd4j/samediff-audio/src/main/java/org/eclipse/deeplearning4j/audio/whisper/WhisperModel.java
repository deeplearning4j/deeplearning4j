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

package org.eclipse.deeplearning4j.audio.whisper;

import lombok.Builder;
import lombok.Getter;
import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.audio.feature.WhisperMelSpectrogram;
import org.eclipse.deeplearning4j.audio.io.AudioLoader;
import org.eclipse.deeplearning4j.audio.transcription.AudioChunker;
import org.eclipse.deeplearning4j.audio.transcription.StreamingSpeechTranscriber;
import org.eclipse.deeplearning4j.audio.transcription.TranscriptionRequest;
import org.eclipse.deeplearning4j.audio.transcription.TranscriptionResult;
import org.eclipse.deeplearning4j.audio.transcription.TranscriptionSegment;
import org.eclipse.deeplearning4j.audio.transform.AudioPreprocessor;
import org.eclipse.deeplearning4j.llm.generation.DecodeOptions;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipeline;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig;
import org.eclipse.deeplearning4j.llm.generation.GenerationResult;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KvCacheStrategy;
import org.eclipse.deeplearning4j.llm.generation.ModelIOConfig;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.convert.GGMLToSameDiffConverter;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.samediff.frameworkimport.onnx.importer.OnnxFrameworkImporter;

import java.io.Closeable;
import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Main Whisper speech recognition model.
 * <p>
 * Uses {@link GenerationPipeline} for efficient
 * autoregressive decoding with static KV cache and optional CUDA graph replay.
 * <p>
 * Usage:
 * <pre>
 * WhisperModel model = WhisperModel.fromOnnx(modelDir);
 * WhisperDecoderResult result = model.transcribe(new File("audio.wav"));
 * System.out.println(result.getText());
 * model.close();
 * </pre>
 */
@Slf4j
@Getter
public class WhisperModel implements Closeable, StreamingSpeechTranscriber {

    private final SameDiff encoder;
    private final SameDiff decoder;
    private final WhisperTokenizer tokenizer;
    private final WhisperConfig config;
    private final WhisperMelSpectrogram melSpectrogram;

    private KvCacheStrategy kvCacheStrategy = KvCacheStrategy.STATIC;
    // minNewTokens: standard Whisper early-EOT suppression — greedy decode on
    // marginal audio otherwise ends after a word or two.
    private SamplingConfig samplingConfig = SamplingConfig.greedy().toBuilder().minNewTokens(8).build();
    private int maxTokens = 448;
    private volatile GenerationPipeline cachedPipeline;

    @Builder
    private WhisperModel(SameDiff encoder, SameDiff decoder,
                         WhisperTokenizer tokenizer, WhisperConfig config,
                         WhisperMelSpectrogram melSpectrogram,
                         KvCacheStrategy kvCacheStrategy, SamplingConfig samplingConfig,
                         int maxTokens) {
        this.encoder = encoder;
        this.decoder = decoder;
        this.tokenizer = tokenizer;
        this.config = config;
        this.melSpectrogram = melSpectrogram != null ? melSpectrogram : new WhisperMelSpectrogram(config);
        this.kvCacheStrategy = kvCacheStrategy != null ? kvCacheStrategy : KvCacheStrategy.STATIC;
        this.samplingConfig = samplingConfig != null ? samplingConfig
                : SamplingConfig.greedy().toBuilder().minNewTokens(8).build();
        this.maxTokens = maxTokens > 0 ? maxTokens : 448;
    }

    /**
     * Configure maximum number of tokens to decode per 30-second window (clamped by
     * {@code config.getMaxTargetPositions()}).
     */
    public WhisperModel maxTokens(int maxTokens) {
        if (maxTokens > 0) {
            this.maxTokens = maxTokens;
        }
        return this;
    }

    /**
     * Load a Whisper model from an ONNX model directory.
     */
    public static WhisperModel fromOnnx(File modelDir) throws IOException {
        return fromOnnx(modelDir, null);
    }

    /**
     * Load a Whisper model from an ONNX model directory with a specific config.
     */
    public static WhisperModel fromOnnx(File modelDir, WhisperConfig config) throws IOException {
        File encoderFile = new File(modelDir, "encoder_model.onnx");
        // Autoregressive decode REQUIRES a decoder with past_key_values inputs.
        // decoder_model.onnx is the NO-past variant: it accepts only the current
        // token, so every decode step ran without history — the model restarted
        // each step and emitted <|startoftranscript|><|en|> loops after the first
        // word. Prefer the merged export (past inputs + use_cache branch, the same
        // single-graph pattern the generation pipeline runs for SmolDocling), then
        // the explicit with-past decoder.
        File decoderFile = new File(modelDir, "decoder_model_merged.onnx");
        if (!decoderFile.exists()) {
            decoderFile = new File(modelDir, "decoder_with_past_model.onnx");
        }
        if (!decoderFile.exists()) {
            decoderFile = new File(modelDir, "decoder_model.onnx");
            log.warn("Neither decoder_model_merged.onnx nor decoder_with_past_model.onnx found "
                    + "in {} — falling back to decoder_model.onnx, which has NO past_key_values "
                    + "inputs; multi-token decoding will not carry history.", modelDir);
        }
        File tokenizerFile = new File(modelDir, "tokenizer.json");

        if (!encoderFile.exists()) {
            throw new IOException("encoder_model.onnx not found in " + modelDir);
        }

        OnnxFrameworkImporter importer = new OnnxFrameworkImporter();

        log.info("Loading Whisper encoder from {}...", encoderFile);
        SameDiff encoder = importer.runImport(encoderFile.getAbsolutePath(), Collections.emptyMap(), false, false);

        log.info("Loading Whisper decoder from {}...", decoderFile);
        // KNOWN OPEN BUG: importing whisper's decoder_model_merged.onnx currently fails
        // with "Variable 'input_ids' required by node '/model/decoder/Shape' does not
        // exist" — ImportGraph does not materialize the graph input before the first
        // topologically-sorted node consumes it (suggestDynamicVariables does not help;
        // SmolDocling's merged decoder imports fine, so it is graph-shape-specific).
        // Until fixed, fall back through the decoder variants ON IMPORT FAILURE, not
        // just absence, so the pipeline degrades with a loud warning instead of dying.
        SameDiff decoder = null;
        // decoder_with_past_model.onnx is deliberately NOT a candidate: it imports
        // fine but REQUIRES past inputs on every call — including step 0, where the
        // cross-attention (encoder) pasts cannot exist yet. It only works in the
        // two-graph ORT scheme (plain decoder for step 0, with-past for steps 1+),
        // which this single-decoder pipeline does not implement. The merged graph is
        // the single-graph answer once its import bug is fixed.
        File[] decoderCandidates = {
                decoderFile,
                new File(modelDir, "decoder_model.onnx")
        };
        for (File candidate : decoderCandidates) {
            if (decoder != null || !candidate.exists()) continue;
            try {
                decoder = importer.runImport(candidate.getAbsolutePath(), Collections.emptyMap(), false, false);
                decoderFile = candidate;
            } catch (Exception e) {
                // Full stack at WARN: a decoder-variant import failure changes decode
                // semantics (fallbacks may not carry history) — it must be debuggable
                // from the default log without a rerun.
                log.warn("Failed to import {}; trying next decoder variant",
                        candidate.getName(), e);
            }
        }
        if (decoder == null) {
            throw new IOException("No Whisper decoder variant could be imported from " + modelDir);
        }
        if (decoderFile.getName().equals("decoder_model.onnx")) {
            log.warn("Decoding with decoder_model.onnx (NO past_key_values inputs): decode "
                    + "steps carry no history and multi-token transcripts will degenerate. "
                    + "Fix the merged-decoder import to enable correct autoregressive decode.");
        }

        WhisperTokenizer tokenizer = null;
        if (tokenizerFile.exists()) {
            tokenizer = WhisperTokenizer.fromFile(tokenizerFile);
        } else {
            log.warn("tokenizer.json not found in {}. Tokenizer will not be available.", modelDir);
        }

        if (config == null) {
            config = detectConfig(modelDir);
        }

        return WhisperModel.builder()
                .encoder(encoder)
                .decoder(decoder)
                .tokenizer(tokenizer)
                .config(config)
                .build();
    }

    /**
     * Load a Whisper model from a GGML file (whisper.cpp format).
     */
    public static WhisperModel fromGgml(File ggmlFile) throws IOException {
        return fromGgml(ggmlFile, null);
    }

    /**
     * Load a Whisper model from a GGML file with a specific config.
     */
    public static WhisperModel fromGgml(File ggmlFile, WhisperConfig config) throws IOException {
        log.info("Loading Whisper model from GGML file: {}", ggmlFile);

        SameDiff fullModel;
        try {
            GGMLToSameDiffConverter converter = new GGMLToSameDiffConverter(ConversionOptions.forInference());
            fullModel = converter.convert(ggmlFile);
        } catch (org.nd4j.ggml.GGMLImportException e) {
            throw new IOException("Failed to load GGML model: " + ggmlFile, e);
        }

        if (config == null) {
            config = detectConfigFromGgmlName(ggmlFile.getName());
        }

        WhisperTokenizer tokenizer = resolveGgmlTokenizer(ggmlFile);

        return WhisperModel.builder()
                .encoder(fullModel)
                .decoder(fullModel)
                .tokenizer(tokenizer)
                .config(config)
                .build();
    }

    private static WhisperTokenizer resolveGgmlTokenizer(File ggmlFile) {
        List<File> candidates = new ArrayList<>();
        File parent = ggmlFile.getParentFile();
        if (parent != null) {
            candidates.add(new File(parent, "tokenizer.json"));
            candidates.add(new File(parent, "whisper-tokenizer.json"));
        }
        String home = System.getProperty("user.home", "");
        if (!home.isEmpty()) {
            candidates.add(new File(home, ".kompile/models/tokenizers/whisper/tokenizer.json"));
            candidates.add(new File(home, ".cache/samediff/whisper/tokenizer.json"));
        }
        for (File candidate : candidates) {
            if (candidate.isFile()) {
                try {
                    log.info("Loaded Whisper tokenizer for GGML model from {}", candidate);
                    return WhisperTokenizer.fromFile(candidate);
                } catch (IOException e) {
                    log.warn("Failed to load Whisper tokenizer from {}", candidate, e);
                }
            }
        }
        log.warn("No tokenizer.json found adjacent to GGML model {}. Place tokenizer.json beside the GGML file for transcription.", ggmlFile);
        return null;
    }

    /**
     * Download and load a Whisper model.
     */
    public static WhisperModel fromDownload(WhisperModelDownloader.WhisperModelSize size,
                                             WhisperModelDownloader.WhisperModelFormat format) throws IOException {
        WhisperModelDownloader downloader = new WhisperModelDownloader();
        WhisperModelDownloader.DownloadResult result = downloader.download(size, format);

        if (format == WhisperModelDownloader.WhisperModelFormat.ONNX) {
            return fromOnnx(result.getModelDir(), result.getConfig());
        } else {
            File ggmlFile = new File(result.getModelDir(),
                    "ggml-" + size.getHuggingFaceName() + ".bin");
            return fromGgml(ggmlFile, result.getConfig());
        }
    }

    @Override
    public int getExpectedSampleRateHz() {
        return config != null ? config.getSampleRate() : 16000;
    }

    @Override
    public TranscriptionResult transcribe(TranscriptionRequest request) throws Exception {
        return transcribeStreaming(request, () -> false, null);
    }

    @Override
    public TranscriptionResult transcribeStreaming(TranscriptionRequest request,
                                                   BooleanSupplier cancelled,
                                                   Consumer<TranscriptionSegment> segmentConsumer) throws Exception {
        int sr = getExpectedSampleRateHz();
        float[] samples = AudioChunker.loadAndResample(request, sr);
        double totalDuration = (double) samples.length / sr;
        if (samples.length == 0) {
            return TranscriptionResult.builder()
                    .text("")
                    .language(request.getLanguage())
                    .durationSeconds(0.0)
                    .build();
        }

        double maxChunk = Math.min(30.0, request.getChunkLengthSeconds() > 0 ? request.getChunkLengthSeconds() : 30.0);
        double overlap = Math.max(0.0, Math.min(5.0, request.getChunkOverlapSeconds()));
        List<AudioChunker.AudioChunkWindow> windows = AudioChunker.split(samples, sr, maxChunk, overlap);

        String mergedText = "";
        String detectedLanguage = request.getLanguage();
        List<TranscriptionSegment> allSegments = new ArrayList<>();

        for (AudioChunker.AudioChunkWindow window : windows) {
            if (cancelled != null && cancelled.getAsBoolean()) {
                break;
            }
            INDArray chunkArr = Nd4j.create(window.getSamples(), new long[]{window.getSamples().length}, DataType.FLOAT);
            WhisperDecoderResult decRes;
            try {
                decRes = transcribe(chunkArr, sr,
                        request.getLanguage(),
                        request.getTask() != null ? request.getTask() : "transcribe",
                        request.isTimestamps());
            } finally {
                chunkArr.close();
            }
            if (detectedLanguage == null && decRes.getLanguage() != null) {
                detectedLanguage = decRes.getLanguage();
            }
            mergedText = AudioChunker.mergeOverlappingText(mergedText, decRes.getText());
            if (decRes.getSegments() != null && !decRes.getSegments().isEmpty()) {
                for (WhisperDecoderResult.Segment s : decRes.getSegments()) {
                    TranscriptionSegment seg = TranscriptionSegment.builder()
                            .startSeconds(window.getOffsetSeconds() + s.getStart())
                            .endSeconds(window.getOffsetSeconds() + s.getEnd())
                            .text(s.getText())
                            .tokens(s.getTokens())
                            .build();
                    allSegments.add(seg);
                    if (segmentConsumer != null) {
                        segmentConsumer.accept(seg);
                    }
                }
            } else if (decRes.getText() != null && !decRes.getText().isBlank()) {
                TranscriptionSegment seg = TranscriptionSegment.builder()
                        .startSeconds(window.getOffsetSeconds())
                        .endSeconds(window.getOffsetSeconds() + window.getDurationSeconds())
                        .text(decRes.getText().trim())
                        .build();
                allSegments.add(seg);
                if (segmentConsumer != null) {
                    segmentConsumer.accept(seg);
                }
            }
        }

        TranscriptionResult.TranscriptionResultBuilder rb = TranscriptionResult.builder()
                .text(mergedText.trim())
                .language(detectedLanguage != null ? detectedLanguage : "en")
                .durationSeconds(totalDuration)
                .metadataEntry("architecture", "whisper");
        for (TranscriptionSegment seg : allSegments) {
            rb.segment(seg);
        }
        return rb.build();
    }

    /**
     * Transcribe an audio file.
     */
    public WhisperDecoderResult transcribe(File audioFile) throws IOException {
        return transcribe(audioFile, "en", "transcribe", false);
    }

    /**
     * Transcribe an audio file with language and task options.
     */
    public WhisperDecoderResult transcribe(File audioFile, String language,
                                            String task, boolean timestamps) throws IOException {
        INDArray melFeatures = melSpectrogram.extractFeaturesFromFile(audioFile);
        logMelEnergyProfile(melFeatures);
        return transcribeMel(melFeatures, language, task, timestamps);
    }

    /**
     * Mel time-axis energy profile: mean |mel| per tenth of the 30s window. A
     * transcript whose OPENING is right but drifts into fluent hallucination is the
     * signature of content ending prematurely (audio truncated / mel mis-filled) —
     * this one line tells whether the encoder ever saw the later audio.
     */
    private static void logMelEnergyProfile(INDArray mel) {
        long frames = mel.shape()[2];
        int blocks = 10;
        long per = frames / blocks;
        StringBuilder sb = new StringBuilder();
        for (int b = 0; b < blocks; b++) {
            INDArray block = mel.get(org.nd4j.linalg.indexing.NDArrayIndex.all(),
                    org.nd4j.linalg.indexing.NDArrayIndex.all(),
                    org.nd4j.linalg.indexing.NDArrayIndex.interval(b * per, (b + 1) * per));
            sb.append(String.format(" %.2f", block.amean().getDouble(0)));
        }
        log.info("Mel energy profile ({} frames, {} blocks):{}", frames, blocks, sb);
    }

    /**
     * Transcribe from raw audio samples.
     */
    public WhisperDecoderResult transcribe(INDArray audio, int sampleRate) throws IOException {
        return transcribe(audio, sampleRate, "en", "transcribe", false);
    }

    /**
     * Transcribe from raw audio samples with options.
     */
    public WhisperDecoderResult transcribe(INDArray audio, int sampleRate,
                                            String language, String task, boolean timestamps) throws IOException {
        if (sampleRate != config.getSampleRate()) {
            AudioPreprocessor preprocessor = AudioPreprocessor.builder()
                    .targetSampleRate(config.getSampleRate())
                    .normalize(false)
                    .applyPreEmphasis(false)
                    .build();
            audio = preprocessor.process(audio, sampleRate);
        }

        INDArray melFeatures = melSpectrogram.extractFeatures(audio);
        return transcribeMel(melFeatures, language, task, timestamps);
    }

    /**
     * Transcribe from pre-computed mel spectrogram features.
     */
    public WhisperDecoderResult transcribeMel(INDArray melFeatures) throws IOException {
        return transcribeMel(melFeatures, "en", "transcribe", false);
    }

    /**
     * Transcribe from pre-computed mel spectrogram features using GenerationPipeline.
     *
     * <p>Pipeline:
     * <ol>
     *   <li>Run encoder on mel features → encoder hidden states</li>
     *   <li>Build prompt tokens (SOT + language + task)</li>
     *   <li>Build prefill embeddings from prompt tokens</li>
     *   <li>Create GenerationPipeline with encoderDecoder=true</li>
     *   <li>Decode → GenerationResult → WhisperDecoderResult</li>
     * </ol>
     */
    public WhisperDecoderResult transcribeMel(INDArray melFeatures, String language,
                                               String task, boolean timestamps) throws IOException {
        // Step 1: Run encoder
        log.debug("Running Whisper encoder...");
        Map<String, INDArray> encoderPlaceholders = new HashMap<>();
        // Auto-detect encoder input name
        List<String> encoderInputNames = encoder.inputs();
        String encoderInputName = encoderInputNames.isEmpty() ? "input_features" : encoderInputNames.get(0);
        encoderPlaceholders.put(encoderInputName, melFeatures);

        // Find encoder output name (typically "last_hidden_state")
        String[] encoderOutputNames = encoder.outputs().toArray(new String[0]);
        Map<String, INDArray> encoderOutput = encoder.output(encoderPlaceholders, encoderOutputNames);
        INDArray encoderHidden = encoderOutput.values().iterator().next();
        log.debug("Encoder output shape: {}", Arrays.toString(encoderHidden.shape()));

        if (tokenizer == null) {
            throw new IllegalStateException("WhisperTokenizer is not loaded; ensure tokenizer.json exists in the model directory.");
        }

        // Step 2: Create prompt tokens
        int[] promptTokens = tokenizer.createPromptTokens(language, task, timestamps);

        // Step 3: Build prefill embeddings from prompt tokens
        // For encoder-decoder models, the prompt tokens need to be embedded via the decoder's
        // token embedding table. We'll use input_ids mode for prefill.
        INDArray prefillInputIds = Nd4j.createFromArray(promptTokens)
                .reshape(1, promptTokens.length)
                .castTo(DataType.INT64);

        // Build prefill embeddings: embed prompt tokens via decoder's embedding
        // For the initial approach, we construct embeddings from the decoder's weight table
        INDArray prefillEmbeddings = buildPrefillEmbeddings(encoderHidden, prefillInputIds);

        // Step 4: Reuse cached GenerationPipeline (avoids re-creating KV cache & DSP plans per chunk)
        GenerationPipeline pipeline = getOrCreatePipeline((int) encoderHidden.size(2));

        // Step 5: Decode. The encoder output feeds the decoder's cross-attention
        // input (encoder_hidden_states) — supplied per-call via DecodeOptions; the
        // ioConfig above only declares the input NAME.
        int maxTargetPos = config != null && config.getMaxTargetPositions() > 0 ? config.getMaxTargetPositions() : 448;
        int effectiveMaxTokens = Math.min(maxTokens, Math.max(1, maxTargetPos - promptTokens.length));
        log.debug("Running Whisper decoder via GenerationPipeline (encoder-decoder mode, maxNewTokens={})...", effectiveMaxTokens);
        DecodeOptions decodeOptions = DecodeOptions.builder()
                .encoderOutputs(encoderHidden)
                .build();
        GenerationResult genResult = pipeline.generate(prefillEmbeddings, promptTokens, effectiveMaxTokens, decodeOptions);

        // Step 6: Build result
        int[] decodedTokens = genResult.getTokenIds();
        if (log.isInfoEnabled() && decodedTokens.length > 0) {
            int show = Math.min(40, decodedTokens.length);
            log.info("Whisper decode: {} tokens; first {}: {}", decodedTokens.length, show,
                    java.util.Arrays.toString(java.util.Arrays.copyOf(decodedTokens, show)));
        }
        String text = tokenizer.decodeSkippingSpecial(decodedTokens);

        WhisperDecoderResult.WhisperDecoderResultBuilder resultBuilder = WhisperDecoderResult.builder()
                .text(text.trim())
                .language(language != null ? language : detectLanguage(encoderHidden));

        if (timestamps && decodedTokens.length > 0) {
            resultBuilder.segments(parseTimestampSegments(decodedTokens));
        }

        return resultBuilder.build();
    }

    /**
     * Find the encoder hidden states input name in the decoder model.
     */
    private String findEncoderHiddenInputName() {
        for (String input : decoder.inputs()) {
            if (input.contains("encoder_hidden") || input.contains("encoder_output")) {
                return input;
            }
        }
        return "encoder_hidden_states";
    }

    /**
     * Build prefill embeddings from encoder output and prompt tokens.
     * Uses the decoder's own embedding weights for prompt tokens.
     */
    private INDArray buildPrefillEmbeddings(INDArray encoderHidden, INDArray promptInputIds) {
        // For Whisper ONNX, the decoder takes input_ids + encoder_hidden_states.
        // During prefill, we pass prompt token IDs to the decoder which embeds them internally.
        // The "prefill embeddings" here are a dummy that the decode loop uses for shape inference.
        // The actual embedding happens inside the decoder graph.
        //
        // Create a dummy embedding with the right shape: [1, promptLen, hiddenSize]
        long promptLen = promptInputIds.size(1);
        long hiddenSize = encoderHidden.size(2);
        return Nd4j.zeros(DataType.FLOAT, 1, promptLen, hiddenSize);
    }

    /**
     * Detect the language of the audio from encoder output.
     */
    private String detectLanguage(INDArray encoderOutput) {
        if (tokenizer != null && tokenizer.isEnglishOnly()) {
            return "en";
        }
        int sotId = tokenizer != null ? tokenizer.getBosTokenId() : WhisperTokenizer.SOT;
        Map<String, INDArray> placeholders = new HashMap<>();
        placeholders.put(findEncoderHiddenInputName(), encoderOutput);
        placeholders.put("input_ids",
                Nd4j.createFromArray(new int[]{sotId})
                        .reshape(1, 1)
                        .castTo(DataType.INT64));

        Map<String, INDArray> output = decoder.output(placeholders, "logits");
        INDArray logits = output.get("logits");
        INDArray langLogits = logits.get(
                NDArrayIndex.point(0),
                NDArrayIndex.point(0),
                NDArrayIndex.interval(
                        WhisperTokenizer.LANGUAGE_TOKEN_START,
                        WhisperTokenizer.LANGUAGE_TOKEN_END + 1)
        );

        int langIdx = Nd4j.argMax(langLogits, -1).getInt(0);
        int langToken = WhisperTokenizer.LANGUAGE_TOKEN_START + langIdx;
        String detected = WhisperTokenizer.getLanguageCode(langToken);
        log.debug("Detected language: {}", detected);
        return detected != null ? detected : "en";
    }

    /**
     * Parse timestamp segments from decoded tokens.
     */
    private List<WhisperDecoderResult.Segment> parseTimestampSegments(int[] tokens) {
        List<WhisperDecoderResult.Segment> segments = new ArrayList<>();
        List<Integer> currentTokens = new ArrayList<>();
        double segmentStart = 0.0;
        int eotId = tokenizer != null ? tokenizer.getEosTokenId() : WhisperTokenizer.EOT;

        for (int token : tokens) {
            boolean isTs = tokenizer != null ? tokenizer.isTimestamp(token) : WhisperTokenizer.isTimestampToken(token);
            if (isTs) {
                double time = tokenizer != null ? tokenizer.toTimestampSeconds(token) : WhisperTokenizer.timestampToSeconds(token);

                if (currentTokens.isEmpty()) {
                    segmentStart = time;
                } else {
                    int[] segTokens = currentTokens.stream().mapToInt(Integer::intValue).toArray();
                    String segText = tokenizer.decodeSkippingSpecial(segTokens);

                    segments.add(WhisperDecoderResult.Segment.builder()
                            .start(segmentStart)
                            .end(time)
                            .text(segText.trim())
                            .tokens(segTokens)
                            .build());

                    currentTokens.clear();
                    segmentStart = time;
                }
            } else if (token != eotId) {
                currentTokens.add(token);
            }
        }

        if (!currentTokens.isEmpty()) {
            int[] segTokens = currentTokens.stream().mapToInt(Integer::intValue).toArray();
            String segText = tokenizer.decodeSkippingSpecial(segTokens);
            segments.add(WhisperDecoderResult.Segment.builder()
                    .start(segmentStart)
                    .end(30.0)
                    .text(segText.trim())
                    .tokens(segTokens)
                    .build());
        }

        return segments;
    }

    private static WhisperConfig detectConfig(File modelDir) {
        String name = modelDir.getName().toLowerCase();
        if (name.contains("turbo")) return WhisperConfig.turbo();
        if (name.contains("large-v3")) return WhisperConfig.largeV3();
        if (name.contains("large-v2")) return WhisperConfig.largeV2();
        if (name.contains("medium")) return WhisperConfig.medium();
        if (name.contains("small")) return WhisperConfig.small();
        if (name.contains("base")) return WhisperConfig.base();
        if (name.contains("tiny")) return WhisperConfig.tiny();
        log.warn("Could not detect Whisper model size from directory name: {}. Defaulting to base.", name);
        return WhisperConfig.base();
    }

    private static WhisperConfig detectConfigFromGgmlName(String fileName) {
        String name = fileName.toLowerCase();
        if (name.contains("turbo")) return WhisperConfig.turbo();
        if (name.contains("large-v3")) return WhisperConfig.largeV3();
        if (name.contains("large-v2")) return WhisperConfig.largeV2();
        if (name.contains("large")) return WhisperConfig.largeV2();
        if (name.contains("medium")) return WhisperConfig.medium();
        if (name.contains("small")) return WhisperConfig.small();
        if (name.contains("base")) return WhisperConfig.base();
        if (name.contains("tiny")) return WhisperConfig.tiny();
        log.warn("Could not detect Whisper model size from filename: {}. Defaulting to base.", fileName);
        return WhisperConfig.base();
    }

    private GenerationPipeline getOrCreatePipeline(int hiddenSize) throws IOException {
        GenerationPipeline existing = this.cachedPipeline;
        if (existing != null) {
            return existing;
        }
        synchronized (this) {
            if (this.cachedPipeline == null) {
                Set<Integer> stopTokens = new HashSet<>();
                stopTokens.add(tokenizer != null ? tokenizer.getEosTokenId() : WhisperTokenizer.EOT);
                this.cachedPipeline = GenerationPipeline.create(
                        GenerationPipelineConfig.builder()
                                .decoder(decoder)
                                .embedTokens(decoder)
                                .tokenizer(tokenizer)
                                .samplingConfig(samplingConfig)
                                .maxNewTokens(maxTokens)
                                .kvCacheStrategy(kvCacheStrategy)
                                .additionalStopTokenIds(stopTokens)
                                .hiddenSize(hiddenSize)
                                .ioConfig(ModelIOConfig.builder()
                                        .encoderDecoder(true)
                                        .encoderHiddenStatesName(findEncoderHiddenInputName())
                                        .build())
                                .build());
            }
            return this.cachedPipeline;
        }
    }

    @Override
    public void close() {
        if (cachedPipeline != null) {
            try { cachedPipeline.close(); } catch (Exception e) { log.debug("Error closing cached pipeline", e); }
            cachedPipeline = null;
        }
        if (encoder != null) {
            try { encoder.close(); } catch (Exception e) { log.debug("Error closing encoder", e); }
        }
        if (decoder != null && decoder != encoder) {
            try { decoder.close(); } catch (Exception e) { log.debug("Error closing decoder", e); }
        }
    }
}
