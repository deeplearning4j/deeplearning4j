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

package org.eclipse.deeplearning4j.audio.training;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.audio.io.AudioLoader;
import org.eclipse.deeplearning4j.audio.synthesis.AudioResampler;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.curation.io.FineTuneDatasetLoader;
import org.nd4j.linalg.factory.Nd4j;

import javax.sound.sampled.AudioFormat;
import javax.sound.sampled.AudioInputStream;
import javax.sound.sampled.AudioSystem;
import java.io.ByteArrayInputStream;
import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Loads standard Audio-to-Text (ASR) fine-tuning datasets into {@link AsrTrainingExample} objects:
 * <ul>
 *   <li><b>NeMo / Whisper JSONL manifests</b> ({@code audio_filepath}, {@code text}, {@code duration}, {@code language})</li>
 *   <li><b>LibriSpeech directories</b> ({@code *.trans.txt} + audio files)</li>
 *   <li><b>Mozilla Common Voice TSV</b> ({@code path}, {@code sentence}, {@code locale})</li>
 *   <li><b>HuggingFace Audio Parquet</b> ({@code audio: {bytes, path}} + {@code text}/{@code sentence}/{@code transcription})</li>
 *   <li><b>WebDataset {@code .tar}/{@code .tar.gz}</b> ({@code key.wav} + {@code key.txt}/{@code key.json})</li>
 * </ul>
 * Automatically resamples loaded waveforms to {@code targetSampleRate} via {@link AudioResampler}.
 */
@Slf4j
public final class AsrDatasetLoader {

    private AsrDatasetLoader() {}

    /**
     * Loads ASR examples from a manifest file (JSONL, JSON, CSV/TSV, Parquet, WebDataset)
     * or a LibriSpeech-style directory containing {@code *.trans.txt} files.
     */
    public static List<AsrTrainingExample> load(File source, int targetSampleRate) throws IOException {
        return load(source, source.isDirectory() ? source : source.getParentFile(), targetSampleRate);
    }

    /** Loads ASR examples with an explicit audio root directory for resolving relative paths. */
    public static List<AsrTrainingExample> load(File source, File audioRootDir, int targetSampleRate)
            throws IOException {
        if (source.isDirectory()) {
            return loadLibriSpeechDirectory(source, targetSampleRate);
        }
        List<Map<String, Object>> records = FineTuneDatasetLoader.loadRecords(source);
        File baseDir = audioRootDir != null ? audioRootDir : source.getParentFile();
        List<AsrTrainingExample> examples = new ArrayList<>(records.size());

        for (Map<String, Object> rec : records) {
            String text = firstString(rec, "text", "sentence", "transcript", "transcription", "normalized_text");
            if (text == null || text.trim().isEmpty()) {
                continue;
            }
            AudioPayload payload = extractAudio(rec, baseDir);
            if (payload == null) {
                continue;
            }
            INDArray waveform = resampleIfNeeded(payload.waveform, payload.sampleRate, targetSampleRate);
            String lang = firstString(rec, "language", "locale", "lang");
            String task = firstString(rec, "task");
            examples.add(AsrTrainingExample.builder()
                    .audioWaveform(waveform)
                    .transcript(text.trim())
                    .sampleRate(targetSampleRate)
                    .language(lang)
                    .task(task != null ? task : "transcribe")
                    .durationSec(waveform.length() / (double) targetSampleRate)
                    .build());
        }
        return examples;
    }

    /** Loads a LibriSpeech-layout directory tree ({@code <utt-id> <TRANSCRIPT>} in {@code *.trans.txt}). */
    public static List<AsrTrainingExample> loadLibriSpeechDirectory(File rootDir, int targetSampleRate)
            throws IOException {
        List<AsrTrainingExample> examples = new ArrayList<>();
        List<File> transFiles = new ArrayList<>();
        findTranscriptFiles(rootDir, transFiles);
        for (File transFile : transFiles) {
            File dir = transFile.getParentFile();
            List<String> lines = Files.readAllLines(transFile.toPath(), StandardCharsets.UTF_8);
            for (String line : lines) {
                String trimmed = line.trim();
                if (trimmed.isEmpty()) {
                    continue;
                }
                int space = trimmed.indexOf(' ');
                if (space <= 0) {
                    continue;
                }
                String uttId = trimmed.substring(0, space).trim();
                String transcript = trimmed.substring(space + 1).trim();
                File audioFile = resolveUtteranceFile(dir, uttId);
                if (audioFile == null) {
                    continue;
                }
                INDArray wav = AudioLoader.loadWav(audioFile);
                int sr = AudioLoader.getSampleRate(audioFile);
                INDArray resampled = resampleIfNeeded(wav, sr, targetSampleRate);
                examples.add(AsrTrainingExample.builder()
                        .audioWaveform(resampled)
                        .transcript(transcript)
                        .sampleRate(targetSampleRate)
                        .durationSec(resampled.length() / (double) targetSampleRate)
                        .build());
            }
        }
        return examples;
    }

    private static void findTranscriptFiles(File dir, List<File> out) {
        File[] children = dir.listFiles();
        if (children == null) {
            return;
        }
        for (File f : children) {
            if (f.isDirectory()) {
                findTranscriptFiles(f, out);
            } else if (f.getName().toLowerCase(Locale.ROOT).endsWith(".trans.txt")) {
                out.add(f);
            }
        }
    }

    private static File resolveUtteranceFile(File dir, String uttId) {
        for (String ext : new String[]{".wav", ".flac", ".ogg"}) {
            File candidate = new File(dir, uttId + ext);
            if (candidate.isFile()) {
                return candidate;
            }
        }
        return null;
    }

    static final class AudioPayload {
        final INDArray waveform;
        final int sampleRate;

        AudioPayload(INDArray waveform, int sampleRate) {
            this.waveform = waveform;
            this.sampleRate = sampleRate;
        }
    }

    @SuppressWarnings("unchecked")
    static AudioPayload extractAudio(Map<String, Object> rec, File baseDir) throws IOException {
        Object bytesObj = rec.get("audio_bytes");
        if (bytesObj instanceof byte[]) {
            return decodeWavBytes((byte[]) bytesObj);
        }
        Object audioObj = rec.get("audio");
        if (audioObj instanceof Map) {
            Map<String, Object> audioMap = (Map<String, Object>) audioObj;
            if (audioMap.get("bytes") instanceof byte[]) {
                return decodeWavBytes((byte[]) audioMap.get("bytes"));
            }
            if (audioMap.get("path") instanceof String) {
                return loadAudioPath((String) audioMap.get("path"), baseDir);
            }
        } else if (audioObj instanceof byte[]) {
            return decodeWavBytes((byte[]) audioObj);
        } else if (audioObj instanceof String && !((String) audioObj).isEmpty()) {
            return loadAudioPath((String) audioObj, baseDir);
        }
        String path = firstString(rec, "audio_filepath", "path", "file", "wav", "audio_path");
        if (path != null) {
            return loadAudioPath(path, baseDir);
        }
        return null;
    }

    static AudioPayload loadAudioPath(String path, File baseDir) throws IOException {
        File f = new File(path);
        if (!f.isAbsolute() && baseDir != null) {
            f = new File(baseDir, path);
        }
        if (!f.isFile()) {
            throw new IOException("Audio file not found: " + f.getAbsolutePath());
        }
        return new AudioPayload(AudioLoader.loadWav(f), AudioLoader.getSampleRate(f));
    }

    static AudioPayload decodeWavBytes(byte[] wavBytes) throws IOException {
        try (AudioInputStream ais = AudioSystem.getAudioInputStream(new ByteArrayInputStream(wavBytes))) {
            AudioFormat fmt = ais.getFormat();
            int sr = (int) fmt.getSampleRate();
            int channels = Math.max(1, fmt.getChannels());
            int bits = fmt.getSampleSizeInBits();
            byte[] raw = ais.readAllBytes();
            if (bits == 16) {
                int frames = raw.length / (2 * channels);
                float[] samples = new float[frames];
                ByteBuffer bb = ByteBuffer.wrap(raw).order(
                        fmt.isBigEndian() ? ByteOrder.BIG_ENDIAN : ByteOrder.LITTLE_ENDIAN);
                for (int i = 0; i < frames; i++) {
                    float sum = 0f;
                    for (int c = 0; c < channels; c++) {
                        sum += bb.getShort() / 32768.0f;
                    }
                    samples[i] = sum / channels;
                }
                return new AudioPayload(Nd4j.createFromArray(samples).castTo(DataType.FLOAT), sr);
            }
            if (bits == 32 && fmt.getEncoding() == AudioFormat.Encoding.PCM_FLOAT) {
                int frames = raw.length / (4 * channels);
                float[] samples = new float[frames];
                ByteBuffer bb = ByteBuffer.wrap(raw).order(
                        fmt.isBigEndian() ? ByteOrder.BIG_ENDIAN : ByteOrder.LITTLE_ENDIAN);
                for (int i = 0; i < frames; i++) {
                    float sum = 0f;
                    for (int c = 0; c < channels; c++) {
                        sum += bb.getFloat();
                    }
                    samples[i] = sum / channels;
                }
                return new AudioPayload(Nd4j.createFromArray(samples).castTo(DataType.FLOAT), sr);
            }
            throw new IOException("Unsupported WAV sample format: " + fmt);
        } catch (IOException e) {
            throw e;
        } catch (Exception e) {
            throw new IOException("Failed to decode embedded WAV bytes", e);
        }
    }

    static INDArray resampleIfNeeded(INDArray waveform, int srcSampleRate, int targetSampleRate) {
        if (srcSampleRate <= 0 || targetSampleRate <= 0 || srcSampleRate == targetSampleRate) {
            return waveform;
        }
        float[] src = waveform.castTo(DataType.FLOAT).reshape(-1).toFloatVector();
        float[] resampled = AudioResampler.resample(src, srcSampleRate, targetSampleRate);
        return Nd4j.createFromArray(resampled).castTo(DataType.FLOAT);
    }

    private static String firstString(Map<String, Object> map, String... keys) {
        for (String k : keys) {
            Object v = map.get(k);
            if (v != null) {
                String s = String.valueOf(v);
                if (!s.isEmpty()) {
                    return s;
                }
            }
        }
        return null;
    }
}
