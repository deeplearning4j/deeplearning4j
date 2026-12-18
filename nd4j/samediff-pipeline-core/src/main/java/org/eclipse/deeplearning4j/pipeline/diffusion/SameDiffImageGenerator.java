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

package org.eclipse.deeplearning4j.pipeline.diffusion;

import org.eclipse.deeplearning4j.pipeline.Pipeline;
import org.eclipse.deeplearning4j.pipeline.media.GeneratedMediaArtifact;
import org.eclipse.deeplearning4j.pipeline.media.ImageFileWriter;
import org.eclipse.deeplearning4j.pipeline.media.MediaGenerationRequest;
import org.eclipse.deeplearning4j.pipeline.media.MediaGenerator;
import org.eclipse.deeplearning4j.pipeline.media.MediaModality;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.rng.Random;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Executable image generator backed by SameDiff graphs.
 *
 * <p>Supports two execution modes:</p>
 * <ul>
 *   <li><b>Single-graph mode</b> ({@code numInferenceSteps == 0} or no scheduler/VAE split):
 *       invokes one end-to-end SameDiff graph with latent noise and/or prompt conditioning
 *       to directly produce an image tensor {@code [B, C, H, W]} or {@code [B, H, W, C]}.</li>
 *   <li><b>Latent diffusion / flow-matching mode</b>: encodes prompts via {@code textEncoder}
 *       (optional), runs iterative denoising through {@code denoiser} (UNet/DiT) driven by a
 *       {@link NoiseScheduler} with optional Classifier-Free Guidance, and decodes latents
 *       through {@code vaeDecoder} (optional) before writing PNG/JPEG via {@link ImageFileWriter}.</li>
 * </ul>
 */
public final class SameDiffImageGenerator implements MediaGenerator {

    private final SameDiff denoiser;
    private final SameDiff textEncoder;
    private final SameDiff vaeDecoder;
    private final NoiseScheduler scheduler;
    private final PromptEncoder promptEncoder;

    private final String textEncoderInputName;
    private final String textEncoderOutputName;
    private final String latentInputName;
    private final String timestepInputName;
    private final String conditioningInputName;
    private final String denoiserOutputName;
    private final String vaeInputName;
    private final String vaeOutputName;

    private final int defaultWidth;
    private final int defaultHeight;
    private final int latentChannels;
    private final int vaeScaleFactor;
    private final float vaeScalingFactor;
    private final float vaeShiftFactor;
    private final int defaultSteps;
    private final double defaultGuidanceScale;
    private final boolean singleShotMode;
    private final DataType latentDataType;
    private final DataType timestepDataType;

    private final ImageFileWriter.Format defaultFormat;
    private final ImageFileWriter.TensorLayout tensorLayout;
    private final ImageFileWriter.ValueRange valueRange;
    private final ImageFileWriter.OutOfRangeBehavior outOfRangeBehavior;

    private final String modelId;
    private final String modelVersion;
    private final String configurationVersion;
    private final double defaultConfidence;
    private final Map<String, Object> baseMetadata;
    private final boolean closeGraphsOnClose;

    private SameDiffImageGenerator(Builder b) {
        this.denoiser = Objects.requireNonNull(b.denoiser, "denoiser (or single-shot image graph) is required");
        this.textEncoder = b.textEncoder;
        this.vaeDecoder = b.vaeDecoder;
        this.singleShotMode = b.singleShotMode;
        this.scheduler = b.scheduler != null ? b.scheduler : (singleShotMode ? null : new DdimScheduler(null));
        this.promptEncoder = b.promptEncoder != null
                ? b.promptEncoder
                : PromptEncoder.utf8Bytes(b.maxPromptTokens, b.promptTokenDataType);

        this.textEncoderInputName = b.textEncoderInputName;
        this.textEncoderOutputName = b.textEncoderOutputName;
        this.latentInputName = b.latentInputName;
        this.timestepInputName = b.timestepInputName;
        this.conditioningInputName = b.conditioningInputName;
        this.denoiserOutputName = b.denoiserOutputName;
        this.vaeInputName = b.vaeInputName;
        this.vaeOutputName = b.vaeOutputName;

        this.defaultWidth = b.defaultWidth;
        this.defaultHeight = b.defaultHeight;
        this.latentChannels = b.latentChannels;
        this.vaeScaleFactor = b.vaeScaleFactor;
        this.vaeScalingFactor = b.vaeScalingFactor;
        this.vaeShiftFactor = b.vaeShiftFactor;
        this.defaultSteps = b.defaultSteps;
        this.defaultGuidanceScale = b.defaultGuidanceScale;
        this.latentDataType = b.latentDataType;
        this.timestepDataType = b.timestepDataType;

        this.defaultFormat = b.defaultFormat;
        this.tensorLayout = b.tensorLayout;
        this.valueRange = b.valueRange;
        this.outOfRangeBehavior = b.outOfRangeBehavior;

        this.modelId = b.modelId;
        this.modelVersion = b.modelVersion;
        this.configurationVersion = b.configurationVersion;
        this.defaultConfidence = b.defaultConfidence;
        this.baseMetadata = b.baseMetadata == null ? Map.of() : Map.copyOf(b.baseMetadata);
        this.closeGraphsOnClose = b.closeGraphsOnClose;
    }

    public static Builder builder() {
        return new Builder();
    }

    public static Builder fromPipeline(Pipeline pipeline) {
        Objects.requireNonNull(pipeline, "pipeline");
        Builder builder = builder();
        SameDiff unet = pipeline.getUnet();
        if (unet != null) {
            builder.denoiser(unet);
        }
        SameDiff textEnc = pipeline.getTextEncoder();
        if (textEnc != null) {
            builder.textEncoder(textEnc);
        }
        SameDiff vae = pipeline.getComponent("vae_decoder");
        if (vae == null) {
            vae = pipeline.getVae();
        }
        if (vae != null) {
            builder.vaeDecoder(vae);
        }
        if (pipeline.getManifest() != null && pipeline.getManifest().getSchedulerConfig() != null) {
            builder.scheduler(NoiseSchedulerFactory.create(pipeline.getManifest().getSchedulerConfig()));
        }
        return builder;
    }

    @Override
    public MediaModality modality() {
        return MediaModality.IMAGE;
    }

    @Override
    public GeneratedMediaArtifact generate(MediaGenerationRequest request, Path outputDirectory) throws Exception {
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(outputDirectory, "outputDirectory");
        List<GeneratedMediaArtifact> batch = generateBatch(List.of(request), outputDirectory);
        return batch.get(0);
    }

    @Override
    public List<GeneratedMediaArtifact> generateBatch(List<MediaGenerationRequest> requests,
                                                      Path outputDirectory) throws Exception {
        Objects.requireNonNull(requests, "requests");
        Objects.requireNonNull(outputDirectory, "outputDirectory");
        if (requests.isEmpty()) {
            return List.of();
        }
        if (requests.size() == 1 || !canBatchTogether(requests)) {
            List<GeneratedMediaArtifact> results = new ArrayList<>(requests.size());
            for (MediaGenerationRequest req : requests) {
                results.add(runGroup(List.of(req), outputDirectory).get(0));
            }
            return results;
        }
        return runGroup(requests, outputDirectory);
    }

    private boolean canBatchTogether(List<MediaGenerationRequest> requests) {
        MediaGenerationRequest first = requests.get(0);
        int w = resolveWidth(first);
        int h = resolveHeight(first);
        int steps = resolveSteps(first);
        double cfg = resolveGuidanceScale(first);
        for (int i = 1; i < requests.size(); i++) {
            MediaGenerationRequest req = requests.get(i);
            if (resolveWidth(req) != w || resolveHeight(req) != h
                    || resolveSteps(req) != steps
                    || Double.compare(resolveGuidanceScale(req), cfg) != 0) {
                return false;
            }
        }
        return true;
    }

    private List<GeneratedMediaArtifact> runGroup(List<MediaGenerationRequest> requests,
                                                  Path outputDirectory) throws Exception {
        int batchSize = requests.size();
        int width = resolveWidth(requests.get(0));
        int height = resolveHeight(requests.get(0));
        int steps = resolveSteps(requests.get(0));
        double guidanceScale = resolveGuidanceScale(requests.get(0));

        long[] seeds = new long[batchSize];
        for (int i = 0; i < batchSize; i++) {
            seeds[i] = requests.get(i).getSeed() != null
                    ? requests.get(i).getSeed()
                    : requests.get(i).getRunId().getMostSignificantBits();
        }

        INDArray conditioning = null;
        INDArray uncondConditioning = null;
        INDArray latents = null;
        INDArray decodedImages = null;

        try {
            if (hasVariable(denoiser, conditioningInputName)) {
                conditioning = encodePromptsBatch(requests, false);
                if (!singleShotMode && guidanceScale > 1.0d) {
                    uncondConditioning = encodePromptsBatch(requests, true);
                }
            }

            if (singleShotMode) {
                if (hasVariable(denoiser, latentInputName)) {
                    latents = createInitialLatents(batchSize, width, height, seeds, 1.0f);
                }
                Map<String, INDArray> inputs = new LinkedHashMap<>();
                if (latents != null) {
                    inputs.put(latentInputName, latents);
                }
                if (conditioning != null) {
                    inputs.put(conditioningInputName, conditioning);
                }
                Map<String, INDArray> outputs = denoiser.output(inputs, denoiserOutputName);
                INDArray raw = Objects.requireNonNull(
                        outputs.get(denoiserOutputName),
                        "Image graph returned no output for '" + denoiserOutputName + "'");
                decodedImages = vaeDecoder != null ? runVaeDecode(raw) : raw.dup();
                raw.close();
            } else {
                float[] timesteps = scheduler.setTimesteps(steps);
                latents = createInitialLatents(batchSize, width, height, seeds, scheduler.initialNoiseSigma());
                for (int stepIdx = 0; stepIdx < timesteps.length; stepIdx++) {
                    INDArray scaled = scheduler.scaleModelInput(latents, stepIdx);
                    INDArray modelPred = null;
                    try {
                        if (uncondConditioning != null && guidanceScale > 1.0d) {
                            INDArray uncondPred = runDenoiserStep(scaled, timesteps[stepIdx], uncondConditioning);
                            INDArray condPred = runDenoiserStep(scaled, timesteps[stepIdx], conditioning);
                            try {
                                INDArray diff = condPred.sub(uncondPred);
                                try {
                                    modelPred = uncondPred.add(diff.mul(guidanceScale));
                                } finally {
                                    diff.close();
                                }
                            } finally {
                                uncondPred.close();
                                condPred.close();
                            }
                        } else {
                            modelPred = runDenoiserStep(scaled, timesteps[stepIdx], conditioning);
                        }
                        INDArray nextLatents = scheduler.step(modelPred, stepIdx, latents);
                        latents.close();
                        latents = nextLatents;
                    } finally {
                        if (scaled != null && scaled != latents) {
                            scaled.close();
                        }
                        if (modelPred != null) {
                            modelPred.close();
                        }
                    }
                }
                decodedImages = vaeDecoder != null ? runVaeDecode(latents) : latents.dup();
            }

            List<GeneratedMediaArtifact> artifacts = new ArrayList<>(batchSize);
            for (int i = 0; i < batchSize; i++) {
                MediaGenerationRequest req = requests.get(i);
                ImageFileWriter.Format format = req.getOutputFormat().isEmpty()
                        ? defaultFormat
                        : ImageFileWriter.Format.fromString(req.getOutputFormat());
                ImageFileWriter writer = new ImageFileWriter(
                        format, tensorLayout, valueRange, outOfRangeBehavior, 8192);
                INDArray itemTensor = (decodedImages.rank() == 4 && batchSize > 1)
                        ? decodedImages.slice(i, 0).dup('c')
                        : (decodedImages.rank() == 4 ? decodedImages.slice(0, 0).dup('c') : decodedImages.dup('c'));
                try {
                    String fileName = req.getRunId() + format.extension();
                    Path completed = writer.write(itemTensor, outputDirectory, fileName);

                    Map<String, Object> metadata = new LinkedHashMap<>(baseMetadata);
                    metadata.put("generator", singleShotMode ? "samediff_image_single" : "samediff_image_diffusion");
                    metadata.put("width", width);
                    metadata.put("height", height);
                    metadata.put("seed", seeds[i]);
                    metadata.put("numInferenceSteps", singleShotMode ? 1 : steps);
                    metadata.put("guidanceScale", guidanceScale);
                    metadata.put("format", format.imageIoName());
                    if (scheduler != null && scheduler.config() != null && scheduler.config().getSchedulerClass() != null) {
                        metadata.put("scheduler", scheduler.config().getSchedulerClass());
                    }

                    artifacts.add(new GeneratedMediaArtifact(
                            completed,
                            MediaModality.IMAGE,
                            format.mediaType(),
                            modelId,
                            modelVersion,
                            configurationVersion,
                            defaultConfidence,
                            metadata));
                } finally {
                    itemTensor.close();
                }
            }
            return artifacts;
        } finally {
            closeQuietly(conditioning);
            closeQuietly(uncondConditioning);
            closeQuietly(latents);
            closeQuietly(decodedImages);
        }
    }

    private INDArray encodePromptsBatch(List<MediaGenerationRequest> requests, boolean negative) throws Exception {
        List<INDArray> encoded = new ArrayList<>(requests.size());
        try {
            for (MediaGenerationRequest req : requests) {
                String text = negative ? req.getNegativePrompt() : req.getPrompt();
                INDArray tokensOrEmbeds = promptEncoder.encode(text);
                if (textEncoder != null) {
                    try {
                        Map<String, INDArray> out = textEncoder.output(
                                Map.of(textEncoderInputName, tokensOrEmbeds), textEncoderOutputName);
                        INDArray hidden = Objects.requireNonNull(
                                out.get(textEncoderOutputName),
                                "Text encoder returned no output for '" + textEncoderOutputName + "'");
                        encoded.add(hidden.dup());
                        hidden.close();
                    } finally {
                        tokensOrEmbeds.close();
                    }
                } else {
                    encoded.add(tokensOrEmbeds);
                }
            }
            if (encoded.size() == 1) {
                return encoded.get(0);
            }
            INDArray stacked = Nd4j.concat(0, encoded.toArray(new INDArray[0]));
            for (INDArray arr : encoded) {
                arr.close();
            }
            return stacked;
        } catch (Exception | Error failure) {
            for (INDArray arr : encoded) {
                closeQuietly(arr);
            }
            throw failure;
        }
    }

    private INDArray createInitialLatents(int batchSize, int width, int height, long[] seeds, float initSigma) {
        int latentH = vaeDecoder != null ? Math.max(1, height / vaeScaleFactor) : height;
        int latentW = vaeDecoder != null ? Math.max(1, width / vaeScaleFactor) : width;
        List<INDArray> slices = new ArrayList<>(batchSize);
        try {
            for (int i = 0; i < batchSize; i++) {
                Random rng = Nd4j.getRandomFactory().getNewRandomInstance(seeds[i]);
                INDArray noise = Nd4j.randn(rng, 1, latentChannels, latentH, latentW);
                if (noise.dataType() != latentDataType) {
                    INDArray cast = noise.castTo(latentDataType);
                    noise.close();
                    noise = cast;
                }
                if (initSigma != 1.0f) {
                    noise.muli(initSigma);
                }
                slices.add(noise);
            }
            if (slices.size() == 1) {
                return slices.get(0);
            }
            INDArray stacked = Nd4j.concat(0, slices.toArray(new INDArray[0]));
            for (INDArray s : slices) {
                s.close();
            }
            return stacked;
        } catch (RuntimeException | Error failure) {
            for (INDArray s : slices) {
                closeQuietly(s);
            }
            throw failure;
        }
    }

    private INDArray runDenoiserStep(INDArray sample, float timestep, INDArray conditioning) {
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put(latentInputName, sample);
        INDArray timestepTensor = null;
        try {
            if (hasVariable(denoiser, timestepInputName)) {
                timestepTensor = Nd4j.createFromArray(new float[]{timestep}).castTo(timestepDataType);
                inputs.put(timestepInputName, timestepTensor);
            }
            if (conditioning != null && hasVariable(denoiser, conditioningInputName)) {
                inputs.put(conditioningInputName, conditioning);
            }
            Map<String, INDArray> outputs = denoiser.output(inputs, denoiserOutputName);
            INDArray pred = Objects.requireNonNull(
                    outputs.get(denoiserOutputName),
                    "Denoiser returned no output for '" + denoiserOutputName + "'");
            INDArray result = pred.dup();
            pred.close();
            return result;
        } finally {
            closeQuietly(timestepTensor);
        }
    }

    private INDArray runVaeDecode(INDArray latents) {
        INDArray scaled = latents.div(vaeScalingFactor);
        if (vaeShiftFactor != 0.0f) {
            scaled.addi(vaeShiftFactor);
        }
        try {
            Map<String, INDArray> out = vaeDecoder.output(Map.of(vaeInputName, scaled), vaeOutputName);
            INDArray decoded = Objects.requireNonNull(
                    out.get(vaeOutputName),
                    "VAE decoder returned no output for '" + vaeOutputName + "'");
            INDArray result = decoded.dup();
            decoded.close();
            return result;
        } finally {
            scaled.close();
        }
    }

    private int resolveWidth(MediaGenerationRequest req) {
        return req.getWidth() != null ? req.getWidth() : defaultWidth;
    }

    private int resolveHeight(MediaGenerationRequest req) {
        return req.getHeight() != null ? req.getHeight() : defaultHeight;
    }

    private int resolveSteps(MediaGenerationRequest req) {
        if (singleShotMode) {
            return 1;
        }
        return req.getNumInferenceSteps() != null ? req.getNumInferenceSteps() : defaultSteps;
    }

    private double resolveGuidanceScale(MediaGenerationRequest req) {
        return req.getGuidanceScale() != null ? req.getGuidanceScale() : defaultGuidanceScale;
    }

    private static boolean hasVariable(SameDiff sd, String name) {
        return sd != null && name != null && !name.isBlank() && sd.hasVariable(name);
    }

    private static void closeQuietly(INDArray array) {
        if (array != null && !array.wasClosed()) {
            array.close();
        }
    }

    @Override
    public void close() {
        if (!closeGraphsOnClose) {
            return;
        }
        if (denoiser != null) denoiser.close();
        if (textEncoder != null) textEncoder.close();
        if (vaeDecoder != null) vaeDecoder.close();
    }

    public static final class Builder {
        private SameDiff denoiser;
        private SameDiff textEncoder;
        private SameDiff vaeDecoder;
        private NoiseScheduler scheduler;
        private PromptEncoder promptEncoder;

        private String textEncoderInputName = "input_ids";
        private String textEncoderOutputName = "last_hidden_state";
        private String latentInputName = "sample";
        private String timestepInputName = "timestep";
        private String conditioningInputName = "encoder_hidden_states";
        private String denoiserOutputName = "out_sample";
        private String vaeInputName = "latent_sample";
        private String vaeOutputName = "sample";

        private int defaultWidth = 512;
        private int defaultHeight = 512;
        private int latentChannels = 4;
        private int vaeScaleFactor = 8;
        private float vaeScalingFactor = 0.18215f;
        private float vaeShiftFactor = 0.0f;
        private int defaultSteps = 20;
        private double defaultGuidanceScale = 7.5d;
        private boolean singleShotMode = false;
        private int maxPromptTokens = 77;
        private DataType promptTokenDataType = DataType.INT64;
        private DataType latentDataType = DataType.FLOAT;
        private DataType timestepDataType = DataType.FLOAT;

        private ImageFileWriter.Format defaultFormat = ImageFileWriter.Format.PNG;
        private ImageFileWriter.TensorLayout tensorLayout = ImageFileWriter.TensorLayout.AUTO;
        private ImageFileWriter.ValueRange valueRange = ImageFileWriter.ValueRange.AUTO;
        private ImageFileWriter.OutOfRangeBehavior outOfRangeBehavior = ImageFileWriter.OutOfRangeBehavior.CLAMP;

        private String modelId = "samediff-image-generator";
        private String modelVersion = "1";
        private String configurationVersion = "v1";
        private double defaultConfidence = 1.0d;
        private Map<String, Object> baseMetadata = Map.of();
        private boolean closeGraphsOnClose = true;

        public Builder denoiser(SameDiff denoiser) { this.denoiser = denoiser; return this; }
        public Builder textEncoder(SameDiff textEncoder) { this.textEncoder = textEncoder; return this; }
        public Builder vaeDecoder(SameDiff vaeDecoder) { this.vaeDecoder = vaeDecoder; return this; }
        public Builder scheduler(NoiseScheduler scheduler) { this.scheduler = scheduler; return this; }
        public Builder promptEncoder(PromptEncoder promptEncoder) { this.promptEncoder = promptEncoder; return this; }
        public Builder textEncoderInputName(String name) { this.textEncoderInputName = name; return this; }
        public Builder textEncoderOutputName(String name) { this.textEncoderOutputName = name; return this; }
        public Builder latentInputName(String name) { this.latentInputName = name; return this; }
        public Builder timestepInputName(String name) { this.timestepInputName = name; return this; }
        public Builder conditioningInputName(String name) { this.conditioningInputName = name; return this; }
        public Builder denoiserOutputName(String name) { this.denoiserOutputName = name; return this; }
        public Builder vaeInputName(String name) { this.vaeInputName = name; return this; }
        public Builder vaeOutputName(String name) { this.vaeOutputName = name; return this; }
        public Builder defaultWidth(int w) { this.defaultWidth = w; return this; }
        public Builder defaultHeight(int h) { this.defaultHeight = h; return this; }
        public Builder latentChannels(int c) { this.latentChannels = c; return this; }
        public Builder vaeScaleFactor(int s) { this.vaeScaleFactor = s; return this; }
        public Builder vaeScalingFactor(float s) { this.vaeScalingFactor = s; return this; }
        public Builder vaeShiftFactor(float s) { this.vaeShiftFactor = s; return this; }
        public Builder defaultSteps(int steps) { this.defaultSteps = steps; return this; }
        public Builder defaultGuidanceScale(double scale) { this.defaultGuidanceScale = scale; return this; }
        public Builder singleShotMode(boolean singleShot) { this.singleShotMode = singleShot; return this; }
        public Builder maxPromptTokens(int tokens) { this.maxPromptTokens = tokens; return this; }
        public Builder promptTokenDataType(DataType dtype) { this.promptTokenDataType = dtype; return this; }
        public Builder latentDataType(DataType dtype) { this.latentDataType = dtype; return this; }
        public Builder timestepDataType(DataType dtype) { this.timestepDataType = dtype; return this; }
        public Builder defaultFormat(ImageFileWriter.Format format) { this.defaultFormat = format; return this; }
        public Builder tensorLayout(ImageFileWriter.TensorLayout layout) { this.tensorLayout = layout; return this; }
        public Builder valueRange(ImageFileWriter.ValueRange range) { this.valueRange = range; return this; }
        public Builder outOfRangeBehavior(ImageFileWriter.OutOfRangeBehavior b) { this.outOfRangeBehavior = b; return this; }
        public Builder modelId(String id) { this.modelId = id; return this; }
        public Builder modelVersion(String version) { this.modelVersion = version; return this; }
        public Builder configurationVersion(String version) { this.configurationVersion = version; return this; }
        public Builder defaultConfidence(double confidence) { this.defaultConfidence = confidence; return this; }
        public Builder baseMetadata(Map<String, Object> metadata) { this.baseMetadata = metadata; return this; }
        public Builder closeGraphsOnClose(boolean close) { this.closeGraphsOnClose = close; return this; }

        public SameDiffImageGenerator build() {
            return new SameDiffImageGenerator(this);
        }
    }
}
