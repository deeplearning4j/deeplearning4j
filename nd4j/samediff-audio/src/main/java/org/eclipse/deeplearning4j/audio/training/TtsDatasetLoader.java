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
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.curation.io.FineTuneDatasetLoader;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Loads standard Text-to-Speech (TTS) fine-tuning datasets into {@link TtsTrainingExample} objects:
 * <ul>
 *   <li><b>LJSpeech</b> ({@code metadata.csv} with {@code id|text|normalized_text} + {@code wavs/<id>.wav})</li>
 *   <li><b>Piper / VCTK multi-speaker pipe manifests</b> ({@code audio_path|speaker_id|text} or {@code audio_path|text})</li>
 *   <li><b>JSONL / JSON / CSV / Parquet / WebDataset</b> ({@code audio_filepath}/{@code audio} + {@code text})</li>
 * </ul>
 * Automatically resamples audio to {@code targetSampleRate} via {@code AudioResampler}.
 */
@Slf4j
public final class TtsDatasetLoader {

    private TtsDatasetLoader() {}

    /** Loads LJSpeech directory or pipe-delimited {@code metadata.csv} manifest. */
    public static List<TtsTrainingExample> loadLjSpeech(File metadataCsvOrDir, int targetSampleRate)
            throws IOException {
        File metaFile = metadataCsvOrDir.isDirectory()
                ? new File(metadataCsvOrDir, "metadata.csv") : metadataCsvOrDir;
        File rootDir = metaFile.getParentFile();
        File wavsDir = new File(rootDir, "wavs");
        List<String> lines = Files.readAllLines(metaFile.toPath(), StandardCharsets.UTF_8);
        List<TtsTrainingExample> out = new ArrayList<>(lines.size());

        for (String line : lines) {
            String trimmed = line.trim();
            if (trimmed.isEmpty()) {
                continue;
            }
            String[] parts = trimmed.split("\\|");
            if (parts.length < 2) {
                continue;
            }
            String idOrPath = parts[0].trim();
            // LJSpeech: id|text|normalized_text (prefer normalized_text); Piper 2-col: path|text
            String text = parts.length >= 3 && !parts[2].trim().isEmpty()
                    ? parts[2].trim() : parts[1].trim();
            File audioFile = resolveLjSpeechAudio(rootDir, wavsDir, idOrPath);
            if (audioFile == null) {
                log.debug("Skipping missing LJSpeech audio: {}", idOrPath);
                continue;
            }
            INDArray wav = AudioLoader.loadWav(audioFile);
            int sr = AudioLoader.getSampleRate(audioFile);
            INDArray resampled = AsrDatasetLoader.resampleIfNeeded(wav, sr, targetSampleRate);
            out.add(TtsTrainingExample.builder()
                    .audioWaveform(resampled)
                    .text(text)
                    .sampleRate(targetSampleRate)
                    .build());
        }
        return out;
    }

    /**
     * Auto-detecting loader supporting LJSpeech directories/pipe CSVs, JSONL/JSON manifests,
     * Parquet tables, and WebDataset {@code .tar}/{@code .tar.gz} archives.
     */
    public static List<TtsTrainingExample> load(File source, int targetSampleRate) throws IOException {
        if (source.isDirectory()) {
            return loadLjSpeech(source, targetSampleRate);
        }
        String lower = source.getName().toLowerCase(Locale.ROOT);
        if (lower.endsWith(".csv") || lower.endsWith(".txt")) {
            List<String> lines = Files.readAllLines(source.toPath(), StandardCharsets.UTF_8);
            for (String line : lines) {
                if (!line.trim().isEmpty()) {
                    if (line.contains("|")) {
                        return loadLjSpeech(source, targetSampleRate);
                    }
                    break;
                }
            }
        }
        List<Map<String, Object>> records = FineTuneDatasetLoader.loadRecords(source);
        File baseDir = source.getParentFile();
        List<TtsTrainingExample> out = new ArrayList<>(records.size());
        for (Map<String, Object> rec : records) {
            String text = firstString(rec, "normalized_text", "text", "transcript", "sentence");
            if (text == null || text.trim().isEmpty()) {
                continue;
            }
            AsrDatasetLoader.AudioPayload payload = AsrDatasetLoader.extractAudio(rec, baseDir);
            if (payload == null) {
                continue;
            }
            INDArray resampled = AsrDatasetLoader.resampleIfNeeded(
                    payload.waveform, payload.sampleRate, targetSampleRate);
            out.add(TtsTrainingExample.builder()
                    .audioWaveform(resampled)
                    .text(text.trim())
                    .sampleRate(targetSampleRate)
                    .build());
        }
        return out;
    }

    private static File resolveLjSpeechAudio(File rootDir, File wavsDir, String idOrPath) {
        File direct = new File(idOrPath);
        if (direct.isFile()) {
            return direct;
        }
        File relRoot = new File(rootDir, idOrPath);
        if (relRoot.isFile()) {
            return relRoot;
        }
        String withWav = idOrPath.toLowerCase(Locale.ROOT).endsWith(".wav") ? idOrPath : idOrPath + ".wav";
        File inWavs = new File(wavsDir, withWav);
        if (inWavs.isFile()) {
            return inWavs;
        }
        File inRoot = new File(rootDir, withWav);
        return inRoot.isFile() ? inRoot : null;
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
