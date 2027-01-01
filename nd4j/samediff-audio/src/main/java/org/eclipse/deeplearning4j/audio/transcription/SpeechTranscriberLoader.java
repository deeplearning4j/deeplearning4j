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

package org.eclipse.deeplearning4j.audio.transcription;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.audio.ctc.ConformerCtcModel;
import org.eclipse.deeplearning4j.audio.moonshine.MoonshineModel;
import org.eclipse.deeplearning4j.audio.parakeet.ParakeetTdtModel;
import org.eclipse.deeplearning4j.audio.whisper.WhisperModel;
import org.eclipse.deeplearning4j.audio.zipformer.ZipformerTransducerModel;
import org.eclipse.deeplearning4j.audio.zonos3.Zonos3SmallModel;
import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;

/**
 * Auto-detecting loader for local Speech-to-Text (STT) models in {@code samediff-audio}.
 *
 * <p>Supports:</p>
 * <ul>
 *   <li>NVIDIA Parakeet TDT / RNN-T ONNX directories ({@code encoder-model.onnx} + {@code decoder_joint-model.onnx})</li>
 *   <li>Moonshine ONNX directories ({@code encoder_model.onnx} + {@code decoder_model*.onnx})</li>
 *   <li>Whisper ONNX directories and GGML/GGUF files</li>
 *   <li>Conformer-CTC / Parakeet-CTC / Wav2Vec2 / HuBERT / SenseVoice ONNX directories</li>
 * </ul>
 */
@Slf4j
public final class SpeechTranscriberLoader {

    private SpeechTranscriberLoader() {
    }

    public static StreamingSpeechTranscriber load(Path modelPath) throws IOException {
        if (modelPath == null || !Files.exists(modelPath)) {
            throw new IOException("STT model path does not exist: " + modelPath);
        }

        if (Files.isRegularFile(modelPath)) {
            String lower = modelPath.getFileName().toString().toLowerCase(Locale.ROOT);
            if (lower.endsWith(".gguf") || lower.endsWith(".ggml") || lower.endsWith(".bin")) {
                if (lower.endsWith(".gguf") && ZipformerTransducerModel.isTinyAsrGguf(modelPath)) {
                    throw new IOException("Detected TinyASR Zipformer-Transducer GGUF at " + modelPath
                            + "; inspect metadata/vocab via ZipformerTransducerModel.inspectTinyAsrGguf or load "
                            + "ONNX/SafeTensors graphs via ZipformerTransducerModel.fromDirectory / fromGraphs.");
                }
                return WhisperModel.fromGgml(modelPath.toFile());
            }
            // If pointed directly at an ONNX file inside a model directory, inspect the parent directory
            if (lower.endsWith(".onnx") && modelPath.getParent() != null) {
                return loadDirectory(modelPath.getParent());
            }
            throw new IOException("Unsupported STT model file: " + modelPath);
        }

        return loadDirectory(modelPath);
    }

    public static String detectArchitecture(Path modelDir) {
        if (modelDir == null || !Files.exists(modelDir)) {
            return "unknown";
        }
        if (Files.isRegularFile(modelDir)) {
            String lower = modelDir.getFileName().toString().toLowerCase(Locale.ROOT);
            if (lower.endsWith(".gguf") && ZipformerTransducerModel.isTinyAsrGguf(modelDir)) {
                return "zipformer-transducer";
            }
            if (lower.endsWith(".gguf") || lower.endsWith(".ggml") || lower.endsWith(".bin")) {
                return "whisper-ggml";
            }
            modelDir = modelDir.getParent();
            if (modelDir == null) return "unknown";
        }

        // Check config.json model_type if present
        Path cfg = modelDir.resolve("config.json");
        String modelType = "";
        if (Files.isRegularFile(cfg)) {
            try {
                JsonNode root = new ObjectMapper().readTree(cfg.toFile());
                modelType = root.path("model_type").asText("").toLowerCase(Locale.ROOT);
                if (modelType.contains("zipformer") || modelType.contains("tinyasr")) {
                    return "zipformer-transducer";
                }
                if (root.has("model") && root.get("model").has("wave_encoder")) {
                    return "zonos3";
                }
            } catch (IOException ignored) {
                // Fall back to file-layout heuristics
            }
        }
        if (Files.isRegularFile(modelDir.resolve("lm_dense.safetensors"))
                || Files.isRegularFile(modelDir.resolve("zonos3").resolve("lm_dense.safetensors"))) {
            return "zonos3";
        }

        // Zipformer-Transducer 3-file sherpa-onnx layout (encoder + decoder + joiner)
        if (hasAny(modelDir, "joiner.onnx", "joiner.int8.onnx", "joiner-model.onnx", "joiner-model.int8.onnx")
                || hasFileMatchingPrefixAndSuffix(modelDir, "joiner", ".onnx")) {
            return "zipformer-transducer";
        }

        // Parakeet TDT / RNN-T transducer layout
        if (hasAny(modelDir, "decoder_joint-model.onnx", "decoder_joint.onnx",
                "decoder_joint-model.int8.onnx", "decoder_joint.int8.onnx")) {
            return "parakeet-tdt";
        }

        // Encoder + Decoder layout: Moonshine vs Whisper
        boolean hasEncDec = hasAny(modelDir, "encoder_model.onnx", "encoder_model_quantized.onnx")
                && hasAny(modelDir, "decoder_model_merged.onnx", "decoder_model.onnx",
                        "decoder_with_past_model.onnx", "decoder_model_merged_quantized.onnx");
        if (hasEncDec) {
            String dirName = modelDir.getFileName() != null
                    ? modelDir.getFileName().toString().toLowerCase(Locale.ROOT) : "";
            if (modelType.contains("moonshine") || dirName.contains("moonshine")) {
                return "moonshine";
            }
            return "whisper";
        }

        // Single-graph CTC layout (Parakeet CTC, Wav2Vec2, HuBERT, SenseVoice)
        if (hasAny(modelDir, "model.onnx", "model.int8.onnx", "model_quantized.onnx",
                "encoder-model.onnx", "encoder.onnx")
                && hasAny(modelDir, "vocab.txt", "tokens.txt", "vocab.json", "tokenizer.json")) {
            return "conformer-ctc";
        }

        return "unknown";
    }

    private static StreamingSpeechTranscriber loadDirectory(Path modelDir) throws IOException {
        String arch = detectArchitecture(modelDir);
        log.info("Detected STT architecture '{}' for {}", arch, modelDir);
        switch (arch) {
            case "zipformer-transducer":
                return ZipformerTransducerModel.fromDirectory(modelDir);
            case "parakeet-tdt":
                return ParakeetTdtModel.fromDirectory(modelDir);
            case "moonshine":
                return MoonshineModel.fromDirectory(modelDir);
            case "whisper":
                return WhisperModel.fromOnnx(modelDir.toFile());
            case "conformer-ctc":
                return ConformerCtcModel.fromDirectory(modelDir);
            case "zonos3":
                return Zonos3SmallModel.fromDirectory(modelDir);
            default:
                throw new IOException("Could not detect supported STT architecture in " + modelDir
                        + " (supported: whisper, parakeet-tdt, zipformer-transducer, conformer-ctc, wav2vec2, moonshine, zonos3)");
        }
    }

    private static boolean hasFileMatchingPrefixAndSuffix(Path dir, String prefix, String suffix) {
        try (var stream = Files.list(dir)) {
            return stream.filter(Files::isRegularFile)
                    .anyMatch(p -> {
                        String n = p.getFileName().toString().toLowerCase(Locale.ROOT);
                        return n.startsWith(prefix) && n.endsWith(suffix);
                    });
        } catch (IOException ignored) {
            return false;
        }
    }

    private static boolean hasAny(Path dir, String... names) {
        for (String n : names) {
            if (Files.isRegularFile(dir.resolve(n))) return true;
        }
        return false;
    }
}
