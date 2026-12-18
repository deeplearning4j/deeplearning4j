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
import org.eclipse.deeplearning4j.pipeline.media.VideoFileWriter;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.rng.Random;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

/**
 * Executable video generator backed by SameDiff graphs.
 *
 * <p>Supports single-graph end-to-end video models as well as multi-component
 * video diffusion / flow-matching pipelines ({@code textEncoder} + spatio-temporal
 * {@code denoiser} + {@code vaeDecoder} + {@link NoiseScheduler} + Classifier-Free Guidance).
 * Materializes completed {@code .avi} (pure-Java MJPEG) or {@code .mp4} (via ffmpeg) files
 * via {@link VideoFileWriter}.</p>
 */
public final class SameDiffVideoGenerator implements MediaGenerator {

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
    private final int defaultNumFrames;
    private final double defaultFps;
    private final int latentChannels;
    private final int spatialScaleFactor;
    private final int temporalScaleFactor;
    private final boolean channelsFirstLatent; // true: [B, C, T, H, W], false: [B, T, C, H, W]
    private final float vaeScalingFactor;
    private final float vaeShiftFactor;
    private final int defaultSteps;
    private final double defaultGuidanceScale;
    private final boolean singleShotMode;
    private final DataType latentDataType;
    private final DataType timestepDataType;

    private final VideoFileWriter.Format defaultFormat;
    private final ImageFileWriter.TensorLayout frameLayout;
    private final ImageFileWriter.ValueRange valueRange;

    private final String modelId;
    private final String modelVersion;
    private final String configurationVersion;
    private final double defaultConfidence;
    private final Map<String, Object> baseMetadata;
    private final boolean closeGraphsOnClose;

    private SameDiffVideoGenerator(Builder b) {
        this.denoiser = Objects.requireNonNull(b.denoiser, "denoiser (or single-shot video graph) is required");
        this.textEncoder = b.textEncoder;
        this.vaeDecoder = b.vaeDecoder;
        this.singleShotMode = b.singleShotMode;
        this.scheduler = b.scheduler != null
                ? b.scheduler
                : (singleShotMode ? null : new FlowMatchEulerScheduler(null));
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
        this.defaultNumFrames = b.defaultNumFrames;
        this.defaultFps = b.defaultFps;
        this.latentChannels = b.latentChannels;
        this.spatialScaleFactor = b.spatialScaleFactor;
        this.temporalScaleFactor = b.temporalScaleFactor;
        this.channelsFirstLatent = b.channelsFirstLatent;
        this.vaeScalingFactor = b.vaeScalingFactor;
        this.vaeShiftFactor = b.vaeShiftFactor;
        this.defaultSteps = b.defaultSteps;
        this.defaultGuidanceScale = b.defaultGuidanceScale;
        this.latentDataType = b.latentDataType;
        this.timestepDataType = b.timestepDataType;

        this.defaultFormat = b.defaultFormat;
        this.frameLayout = b.frameLayout;
        this.valueRange = b.valueRange;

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
        return MediaModality.VIDEO;
    }

    @Override
    public GeneratedMediaArtifact generate(MediaGenerationRequest request, Path outputDirectory) throws Exception {
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(outputDirectory, "outputDirectory");

        int width = request.getWidth() != null ? request.getWidth() : defaultWidth;
        int height = request.getHeight() != null ? request.getHeight() : defaultHeight;
        int numFrames = request.getNumFrames() != null ? request.getNumFrames() : defaultNumFrames;
        double fps = request.getFps() != null ? request.getFps() : defaultFps;
        int steps = singleShotMode ? 1 : (request.getNumInferenceSteps() != null
                ? request.getNumInferenceSteps() : defaultSteps);
        double guidanceScale = request.getGuidanceScale() != null
                ? request.getGuidanceScale() : defaultGuidanceScale;
        long seed = request.getSeed() != null
                ? request.getSeed() : request.getRunId().getMostSignificantBits();

        INDArray conditioning = null;
        INDArray uncondConditioning = null;
        INDArray latents = null;
        INDArray decodedVideo = null;

        try {
            if (hasVariable(denoiser, conditioningInputName)) {
                conditioning = encodePrompt(request.getPrompt());
                if (!singleShotMode && guidanceScale > 1.0d) {
                    uncondConditioning = encodePrompt(request.getNegativePrompt());
                }
            }

            if (singleShotMode) {
                if (hasVariable(denoiser, latentInputName)) {
                    latents = createInitialLatents(numFrames, width, height, seed, 1.0f);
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
                        "Video graph returned no output for '" + denoiserOutputName + "'");
                decodedVideo = vaeDecoder != null ? runVaeDecode(raw) : raw.dup();
                raw.close();
            } else {
                float[] timesteps = scheduler.setTimesteps(steps);
                latents = createInitialLatents(numFrames, width, height, seed, scheduler.initialNoiseSigma());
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
                decodedVideo = vaeDecoder != null ? runVaeDecode(latents) : latents.dup();
            }

            VideoFileWriter.Format format = request.getOutputFormat().isEmpty()
                    ? defaultFormat
                    : VideoFileWriter.Format.fromString(request.getOutputFormat());
            ImageFileWriter frameConverter = new ImageFileWriter(
                    ImageFileWriter.Format.JPEG,
                    frameLayout,
                    valueRange,
                    ImageFileWriter.OutOfRangeBehavior.CLAMP,
                    4096);
            VideoFileWriter writer = new VideoFileWriter(format, fps, Math.max(1024, numFrames), frameConverter);
            Path completed = writer.write(decodedVideo, outputDirectory, request.getRunId() + format.extension());

            Map<String, Object> metadata = new LinkedHashMap<>(baseMetadata);
            metadata.put("generator", singleShotMode ? "samediff_video_single" : "samediff_video_diffusion");
            metadata.put("width", width);
            metadata.put("height", height);
            metadata.put("numFrames", numFrames);
            metadata.put("fps", fps);
            metadata.put("durationSeconds", numFrames / fps);
            metadata.put("seed", seed);
            metadata.put("numInferenceSteps", steps);
            metadata.put("guidanceScale", guidanceScale);
            metadata.put("format", format.id());
            if (scheduler != null && scheduler.config() != null && scheduler.config().getSchedulerClass() != null) {
                metadata.put("scheduler", scheduler.config().getSchedulerClass());
            }

            return new GeneratedMediaArtifact(
                    completed,
                    MediaModality.VIDEO,
                    format.mediaType(),
                    modelId,
                    modelVersion,
                    configurationVersion,
                    defaultConfidence,
                    metadata);
        } finally {
            closeQuietly(conditioning);
            closeQuietly(uncondConditioning);
            closeQuietly(latents);
            closeQuietly(decodedVideo);
        }
    }

    private INDArray encodePrompt(String text) throws Exception {
        INDArray tokensOrEmbeds = promptEncoder.encode(text);
        if (textEncoder == null) {
            return tokensOrEmbeds;
        }
        try {
            Map<String, INDArray> out = textEncoder.output(
                    Map.of(textEncoderInputName, tokensOrEmbeds), textEncoderOutputName);
            INDArray hidden = Objects.requireNonNull(
                    out.get(textEncoderOutputName),
                    "Text encoder returned no output for '" + textEncoderOutputName + "'");
            INDArray result = hidden.dup();
            hidden.close();
            return result;
        } finally {
            tokensOrEmbeds.close();
        }
    }

    private INDArray createInitialLatents(int numFrames, int width, int height, long seed, float initSigma) {
        int latentT = vaeDecoder != null ? Math.max(1, (numFrames - 1) / temporalScaleFactor + 1) : numFrames;
        int latentH = vaeDecoder != null ? Math.max(1, height / spatialScaleFactor) : height;
        int latentW = vaeDecoder != null ? Math.max(1, width / spatialScaleFactor) : width;
        long[] shape = channelsFirstLatent
                ? new long[]{1, latentChannels, latentT, latentH, latentW}
                : new long[]{1, latentT, latentChannels, latentH, latentW};
        Random rng = Nd4j.getRandomFactory().getNewRandomInstance(seed);
        INDArray noise = Nd4j.randn(rng, shape);
        if (noise.dataType() != latentDataType) {
            INDArray cast = noise.castTo(latentDataType);
            noise.close();
            noise = cast;
        }
        if (initSigma != 1.0f) {
            noise.muli(initSigma);
        }
        return noise;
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
                    "Video denoiser returned no output for '" + denoiserOutputName + "'");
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
                    "Video VAE decoder returned no output for '" + vaeOutputName + "'");
            INDArray result = decoded.dup();
            decoded.close();
            return result;
        } finally {
            scaled.close();
        }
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

        private int defaultWidth = 256;
        private int defaultHeight = 256;
        private int defaultNumFrames = 16;
        private double defaultFps = 8.0d;
        private int latentChannels = 4;
        private int spatialScaleFactor = 8;
        private int temporalScaleFactor = 4;
        private boolean channelsFirstLatent = true;
        private float vaeScalingFactor = 0.18215f;
        private float vaeShiftFactor = 0.0f;
        private int defaultSteps = 20;
        private double defaultGuidanceScale = 6.0d;
        private boolean singleShotMode = false;
        private int maxPromptTokens = 77;
        private DataType promptTokenDataType = DataType.INT64;
        private DataType latentDataType = DataType.FLOAT;
        private DataType timestepDataType = DataType.FLOAT;

        private VideoFileWriter.Format defaultFormat = VideoFileWriter.Format.AVI_MJPEG;
        private ImageFileWriter.TensorLayout frameLayout = ImageFileWriter.TensorLayout.AUTO;
        private ImageFileWriter.ValueRange valueRange = ImageFileWriter.ValueRange.AUTO;

        private String modelId = "samediff-video-generator";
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
        public Builder defaultNumFrames(int frames) { this.defaultNumFrames = frames; return this; }
        public Builder defaultFps(double fps) { this.defaultFps = fps; return this; }
        public Builder latentChannels(int c) { this.latentChannels = c; return this; }
        public Builder spatialScaleFactor(int s) { this.spatialScaleFactor = s; return this; }
        public Builder temporalScaleFactor(int s) { this.temporalScaleFactor = s; return this; }
        public Builder channelsFirstLatent(boolean cf) { this.channelsFirstLatent = cf; return this; }
        public Builder vaeScalingFactor(float s) { this.vaeScalingFactor = s; return this; }
        public Builder vaeShiftFactor(float s) { this.vaeShiftFactor = s; return this; }
        public Builder defaultSteps(int steps) { this.defaultSteps = steps; return this; }
        public Builder defaultGuidanceScale(double scale) { this.defaultGuidanceScale = scale; return this; }
        public Builder singleShotMode(boolean singleShot) { this.singleShotMode = singleShot; return this; }
        public Builder maxPromptTokens(int tokens) { this.maxPromptTokens = tokens; return this; }
        public Builder promptTokenDataType(DataType dtype) { this.promptTokenDataType = dtype; return this; }
        public Builder latentDataType(DataType dtype) { this.latentDataType = dtype; return this; }
        public Builder timestepDataType(DataType dtype) { this.timestepDataType = dtype; return this; }
        public Builder defaultFormat(VideoFileWriter.Format format) { this.defaultFormat = format; return this; }
        public Builder frameLayout(ImageFileWriter.TensorLayout layout) { this.frameLayout = layout; return this; }
        public Builder valueRange(ImageFileWriter.ValueRange range) { this.valueRange = range; return this; }
        public Builder modelId(String id) { this.modelId = id; return this; }
        public Builder modelVersion(String version) { this.modelVersion = version; return this; }
        public Builder configurationVersion(String version) { this.configurationVersion = version; return this; }
        public Builder defaultConfidence(double confidence) { this.defaultConfidence = confidence; return this; }
        public Builder baseMetadata(Map<String, Object> metadata) { this.baseMetadata = metadata; return this; }
        public Builder closeGraphsOnClose(boolean close) { this.closeGraphsOnClose = close; return this; }

        public SameDiffVideoGenerator build() {
            return new SameDiffVideoGenerator(this);
        }
    }
}
