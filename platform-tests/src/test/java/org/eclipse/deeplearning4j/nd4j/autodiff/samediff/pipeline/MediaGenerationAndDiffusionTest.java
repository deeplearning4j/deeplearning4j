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

package org.eclipse.deeplearning4j.nd4j.autodiff.samediff.pipeline;

import org.eclipse.deeplearning4j.audio.synthesis.AudioMediaGenerator;
import org.eclipse.deeplearning4j.audio.synthesis.GeneratedAudioFile;
import org.eclipse.deeplearning4j.audio.synthesis.PcmWavFileWriter;
import org.eclipse.deeplearning4j.pipeline.SchedulerConfig;
import org.eclipse.deeplearning4j.pipeline.diffusion.DdimScheduler;
import org.eclipse.deeplearning4j.pipeline.diffusion.EulerDiscreteScheduler;
import org.eclipse.deeplearning4j.pipeline.diffusion.FlowMatchEulerScheduler;
import org.eclipse.deeplearning4j.pipeline.diffusion.NoiseScheduler;
import org.eclipse.deeplearning4j.pipeline.diffusion.NoiseSchedulerFactory;
import org.eclipse.deeplearning4j.pipeline.diffusion.SameDiffImageGenerator;
import org.eclipse.deeplearning4j.pipeline.diffusion.SameDiffVideoGenerator;
import org.eclipse.deeplearning4j.pipeline.media.GeneratedMediaArtifact;
import org.eclipse.deeplearning4j.pipeline.media.ImageFileWriter;
import org.eclipse.deeplearning4j.pipeline.media.MediaGenerationRequest;
import org.eclipse.deeplearning4j.pipeline.media.MediaModality;
import org.eclipse.deeplearning4j.pipeline.media.VideoFileWriter;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

@NativeTag
@Tag(TagNames.SAMEDIFF)
public class MediaGenerationAndDiffusionTest {

    @TempDir
    Path tempDir;

    @Test
    public void testImageFileWriterPngAndJpeg() throws Exception {
        try (INDArray chw = Nd4j.linspace(DataType.FLOAT, 0.0, 1.0, 3 * 16 * 16).reshape(3, 16, 16)) {
            ImageFileWriter pngWriter = new ImageFileWriter();
            Path pngPath = pngWriter.write(chw, tempDir, "sample.png");
            assertTrue(Files.isRegularFile(pngPath));
            BufferedImage img = ImageIO.read(pngPath.toFile());
            assertNotNull(img);
            assertEquals(16, img.getWidth());
            assertEquals(16, img.getHeight());

            ImageFileWriter jpgWriter = new ImageFileWriter(
                    ImageFileWriter.Format.JPEG,
                    ImageFileWriter.TensorLayout.NCHW,
                    ImageFileWriter.ValueRange.ZERO_TO_ONE,
                    ImageFileWriter.OutOfRangeBehavior.CLAMP,
                    2048);
            Path jpgPath = jpgWriter.write(chw, tempDir, "sample.jpg");
            assertTrue(Files.isRegularFile(jpgPath));
            BufferedImage jpg = ImageIO.read(jpgPath.toFile());
            assertNotNull(jpg);
            assertEquals(16, jpg.getWidth());
        }
    }

    @Test
    public void testImageFileWriterRejectsNaNAndPathTraversal() {
        try (INDArray bad = Nd4j.zeros(DataType.FLOAT, 3, 4, 4)) {
            bad.putScalar(new int[]{0, 0, 0}, Float.NaN);
            ImageFileWriter writer = new ImageFileWriter();
            assertThrows(IllegalArgumentException.class, () -> writer.write(bad, tempDir, "bad.png"));
        }
        try (INDArray ok = Nd4j.zeros(DataType.FLOAT, 3, 4, 4)) {
            ImageFileWriter writer = new ImageFileWriter();
            assertThrows(IllegalArgumentException.class, () -> writer.write(ok, tempDir, "../escape.png"));
        }
    }

    @Test
    public void testVideoFileWriterMjpegAvi() throws Exception {
        try (INDArray video = Nd4j.rand(DataType.FLOAT, 1, 3, 4, 16, 16)) {
            VideoFileWriter writer = new VideoFileWriter(VideoFileWriter.Format.AVI_MJPEG, 8.0d);
            Path avi = writer.write(video, tempDir, "clip.avi");
            assertTrue(Files.isRegularFile(avi));
            byte[] bytes = Files.readAllBytes(avi);
            assertTrue(bytes.length > 200);
            assertEquals("RIFF", new String(bytes, 0, 4, StandardCharsets.US_ASCII));
            assertEquals("AVI ", new String(bytes, 8, 4, StandardCharsets.US_ASCII));
        }
    }

    @Test
    public void testSchedulersProduceFiniteDenoisedUpdates() {
        NoiseScheduler ddim = NoiseSchedulerFactory.create(SchedulerConfig.builder()
                .schedulerClass("DDIMScheduler").numTrainTimesteps(1000).build());
        NoiseScheduler euler = NoiseSchedulerFactory.create(SchedulerConfig.builder()
                .schedulerClass("EulerDiscreteScheduler").numTrainTimesteps(1000).build());
        NoiseScheduler flow = NoiseSchedulerFactory.create(SchedulerConfig.builder()
                .schedulerClass("FlowMatchEulerDiscreteScheduler").numTrainTimesteps(1000).build());

        assertInstanceOf(DdimScheduler.class, ddim);
        assertInstanceOf(EulerDiscreteScheduler.class, euler);
        assertInstanceOf(FlowMatchEulerScheduler.class, flow);

        for (NoiseScheduler scheduler : List.of(ddim, euler, flow)) {
            float[] steps = scheduler.setTimesteps(4);
            assertEquals(4, steps.length);
            try (INDArray sample = Nd4j.ones(DataType.FLOAT, 1, 4, 4, 4);
                 INDArray noisePred = Nd4j.zeros(DataType.FLOAT, 1, 4, 4, 4);
                 INDArray scaled = scheduler.scaleModelInput(sample, 0);
                 INDArray next = scheduler.step(noisePred, 0, sample)) {
                assertArrayEquals(sample.shape(), scaled.shape());
                assertArrayEquals(sample.shape(), next.shape());
                assertTrue(Double.isFinite(next.meanNumber().doubleValue()));
            }
        }
    }

    @Test
    public void testSameDiffImageGeneratorDiffusionAndBatch() throws Exception {
        // Minimal diffusion denoiser: out_sample = sample * 0.5
        SameDiff denoiser = SameDiff.create();
        SDVariable sampleVar = denoiser.placeHolder("sample", DataType.FLOAT, -1, 3, 8, 8);
        SDVariable timestepVar = denoiser.placeHolder("timestep", DataType.FLOAT, 1);
        denoiser.math.mul(sampleVar, 0.5).add(timestepVar.mul(0.0)).rename("out_sample");

        // Minimal identity VAE decoder
        SameDiff vae = SameDiff.create();
        SDVariable latentVar = vae.placeHolder("latent_sample", DataType.FLOAT, -1, 3, 8, 8);
        vae.math.tanh(latentVar).rename("sample");

        try (SameDiffImageGenerator generator = SameDiffImageGenerator.builder()
                .denoiser(denoiser)
                .vaeDecoder(vae)
                .scheduler(new FlowMatchEulerScheduler(null))
                .latentChannels(3)
                .vaeScaleFactor(1)
                .vaeScalingFactor(1.0f)
                .defaultWidth(8)
                .defaultHeight(8)
                .defaultSteps(3)
                .defaultGuidanceScale(1.0d)
                .modelId("test-image-diff")
                .build()) {
            List<MediaGenerationRequest> batch = List.of(
                    MediaGenerationRequest.builder().prompt("red sunset").seed(42L).build(),
                    MediaGenerationRequest.builder().prompt("blue ocean").seed(43L).build());
            List<GeneratedMediaArtifact> artifacts = generator.generateBatch(batch, tempDir);
            assertEquals(2, artifacts.size());
            for (GeneratedMediaArtifact artifact : artifacts) {
                assertEquals(MediaModality.IMAGE, artifact.getModality());
                assertEquals("image/png", artifact.getMediaType());
                assertTrue(Files.isRegularFile(artifact.getCompletedFile()));
                BufferedImage img = ImageIO.read(artifact.getCompletedFile().toFile());
                assertNotNull(img);
                assertEquals(8, img.getWidth());
                assertEquals(8, img.getHeight());
            }
        }
    }

    @Test
    public void testSameDiffVideoGeneratorDiffusion() throws Exception {
        SameDiff denoiser = SameDiff.create();
        SDVariable sampleVar = denoiser.placeHolder("sample", DataType.FLOAT, 1, 3, 4, 8, 8);
        SDVariable timestepVar = denoiser.placeHolder("timestep", DataType.FLOAT, 1);
        denoiser.math.mul(sampleVar, 0.5).add(timestepVar.mul(0.0)).rename("out_sample");

        SameDiff vae = SameDiff.create();
        SDVariable latentVar = vae.placeHolder("latent_sample", DataType.FLOAT, 1, 3, 4, 8, 8);
        vae.math.tanh(latentVar).rename("sample");

        try (SameDiffVideoGenerator generator = SameDiffVideoGenerator.builder()
                .denoiser(denoiser)
                .vaeDecoder(vae)
                .scheduler(new FlowMatchEulerScheduler(null))
                .latentChannels(3)
                .spatialScaleFactor(1)
                .temporalScaleFactor(1)
                .vaeScalingFactor(1.0f)
                .defaultWidth(8)
                .defaultHeight(8)
                .defaultNumFrames(4)
                .defaultFps(8.0d)
                .defaultSteps(2)
                .defaultGuidanceScale(1.0d)
                .modelId("test-video-diff")
                .build()) {
            GeneratedMediaArtifact artifact = generator.generate(
                    MediaGenerationRequest.builder().prompt("waves crashing").seed(7L).build(),
                    tempDir);
            assertEquals(MediaModality.VIDEO, artifact.getModality());
            assertEquals("video/x-msvideo", artifact.getMediaType());
            assertTrue(Files.isRegularFile(artifact.getCompletedFile()));
            assertEquals(4, artifact.getMetadata().get("numFrames"));
        }
    }

    @Test
    public void testAudioMediaGeneratorAdapter() throws Exception {
        PcmWavFileWriter wavWriter = new PcmWavFileWriter(16000, 16000);
        try (AudioMediaGenerator generator = new AudioMediaGenerator((req, outDir) -> {
            try (INDArray wave = Nd4j.zeros(DataType.FLOAT, 1600)) {
                Path wav = wavWriter.write(wave, outDir, req.getRunId() + ".wav");
                return new GeneratedAudioFile(wav, PcmWavFileWriter.MEDIA_TYPE,
                        "test-tts", "1", "cfg-1", 1.0d, Map.of("sampleRateHz", 16000));
            }
        })) {
            assertEquals(MediaModality.AUDIO, generator.modality());
            GeneratedMediaArtifact artifact = generator.generate(
                    MediaGenerationRequest.builder().prompt("hello world").voice("default").build(),
                    tempDir);
            assertEquals(MediaModality.AUDIO, artifact.getModality());
            assertEquals("audio/wav", artifact.getMediaType());
            assertTrue(Files.isRegularFile(artifact.getCompletedFile()));
        }
    }
}
