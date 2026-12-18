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

package org.eclipse.deeplearning4j.audio.piper;

import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Configuration parsed from a Piper voice companion {@code .onnx.json} file.
 *
 * <p>Covers both single-speaker and multi-speaker Piper VITS checkpoints (x_low, low, medium, high),
 * including older configs where {@code phoneme_type} or {@code num_speakers} may be omitted.</p>
 */
public final class PiperVoiceConfig {

    public static final int DEFAULT_SAMPLE_RATE_HZ = 22_050;
    public static final float DEFAULT_NOISE_SCALE = 0.667f;
    public static final float DEFAULT_LENGTH_SCALE = 1.0f;
    public static final float DEFAULT_NOISE_W = 0.8f;

    private static final ObjectMapper MAPPER = new ObjectMapper();

    private final int sampleRate;
    private final String quality;
    private final String espeakVoice;
    private final String phonemeType;
    private final int numSpeakers;
    private final float noiseScale;
    private final float lengthScale;
    private final float noiseW;
    private final Map<String, List<String>> phonemeMap;
    private final Map<String, int[]> phonemeIdMap;
    private final Map<String, Long> speakerIdMap;

    public PiperVoiceConfig(int sampleRate,
                            String quality,
                            String espeakVoice,
                            String phonemeType,
                            int numSpeakers,
                            float noiseScale,
                            float lengthScale,
                            float noiseW,
                            Map<String, List<String>> phonemeMap,
                            Map<String, int[]> phonemeIdMap,
                            Map<String, Long> speakerIdMap) {
        if (sampleRate <= 0) {
            throw new IllegalArgumentException("sampleRate must be positive, got: " + sampleRate);
        }
        Objects.requireNonNull(phonemeIdMap, "phonemeIdMap");
        if (phonemeIdMap.isEmpty()) {
            throw new IllegalArgumentException("phonemeIdMap must not be empty");
        }
        this.sampleRate = sampleRate;
        this.quality = quality != null ? quality : "medium";
        this.espeakVoice = espeakVoice != null && !espeakVoice.isBlank() ? espeakVoice : "en-us";
        this.phonemeType = phonemeType != null && !phonemeType.isBlank() ? phonemeType : "espeak";
        this.numSpeakers = Math.max(1, numSpeakers);
        this.noiseScale = noiseScale;
        this.lengthScale = lengthScale;
        this.noiseW = noiseW;

        Map<String, List<String>> pmCopy = new LinkedHashMap<>();
        if (phonemeMap != null) {
            for (Map.Entry<String, List<String>> e : phonemeMap.entrySet()) {
                pmCopy.put(e.getKey(), Collections.unmodifiableList(new ArrayList<>(e.getValue())));
            }
        }
        this.phonemeMap = Collections.unmodifiableMap(pmCopy);

        Map<String, int[]> pidCopy = new LinkedHashMap<>();
        for (Map.Entry<String, int[]> e : phonemeIdMap.entrySet()) {
            pidCopy.put(e.getKey(), e.getValue().clone());
        }
        this.phonemeIdMap = Collections.unmodifiableMap(pidCopy);

        Map<String, Long> sidCopy = new LinkedHashMap<>();
        if (speakerIdMap != null) {
            sidCopy.putAll(speakerIdMap);
        }
        this.speakerIdMap = Collections.unmodifiableMap(sidCopy);
    }

    public static PiperVoiceConfig fromJsonFile(Path jsonPath) throws IOException {
        Objects.requireNonNull(jsonPath, "jsonPath");
        JsonNode root = MAPPER.readTree(jsonPath.toFile());
        return fromJsonNode(root, jsonPath.toString());
    }

    public static PiperVoiceConfig fromJsonString(String json) throws IOException {
        Objects.requireNonNull(json, "json");
        JsonNode root = MAPPER.readTree(json);
        return fromJsonNode(root, "<string>");
    }

    private static PiperVoiceConfig fromJsonNode(JsonNode root, String source) throws IOException {
        if (root == null || !root.isObject()) {
            throw new IOException("Invalid Piper config JSON in " + source);
        }
        JsonNode audioNode = root.path("audio");
        int sampleRate = audioNode.path("sample_rate").asInt(DEFAULT_SAMPLE_RATE_HZ);
        String quality = audioNode.path("quality").asText("medium");
        String espeakVoice = root.path("espeak").path("voice").asText("en-us");
        String phonemeType = root.path("phoneme_type").asText("espeak");

        JsonNode infNode = root.path("inference");
        float noiseScale = (float) infNode.path("noise_scale").asDouble(DEFAULT_NOISE_SCALE);
        float lengthScale = (float) infNode.path("length_scale").asDouble(DEFAULT_LENGTH_SCALE);
        float noiseW = (float) infNode.path("noise_w").asDouble(DEFAULT_NOISE_W);

        Map<String, List<String>> phonemeMap = new LinkedHashMap<>();
        JsonNode pmNode = root.path("phoneme_map");
        if (pmNode.isObject()) {
            Iterator<Map.Entry<String, JsonNode>> it = pmNode.fields();
            while (it.hasNext()) {
                Map.Entry<String, JsonNode> e = it.next();
                List<String> replacements = new ArrayList<>();
                if (e.getValue().isArray()) {
                    for (JsonNode item : e.getValue()) {
                        replacements.add(item.asText());
                    }
                } else if (e.getValue().isTextual()) {
                    replacements.add(e.getValue().asText());
                }
                phonemeMap.put(e.getKey(), replacements);
            }
        }

        JsonNode pidNode = root.path("phoneme_id_map");
        if (!pidNode.isObject() || pidNode.isEmpty()) {
            throw new IOException("Missing or empty 'phoneme_id_map' in Piper config " + source);
        }
        Map<String, int[]> phonemeIdMap = new LinkedHashMap<>();
        Iterator<Map.Entry<String, JsonNode>> pidIt = pidNode.fields();
        while (pidIt.hasNext()) {
            Map.Entry<String, JsonNode> e = pidIt.next();
            JsonNode val = e.getValue();
            if (val.isArray()) {
                int[] ids = new int[val.size()];
                for (int i = 0; i < val.size(); i++) {
                    ids[i] = val.get(i).asInt();
                }
                phonemeIdMap.put(e.getKey(), ids);
            } else if (val.isIntegralNumber()) {
                phonemeIdMap.put(e.getKey(), new int[]{val.asInt()});
            }
        }

        Map<String, Long> speakerIdMap = new LinkedHashMap<>();
        JsonNode sidNode = root.path("speaker_id_map");
        if (sidNode.isObject()) {
            Iterator<Map.Entry<String, JsonNode>> sidIt = sidNode.fields();
            while (sidIt.hasNext()) {
                Map.Entry<String, JsonNode> e = sidIt.next();
                speakerIdMap.put(e.getKey(), e.getValue().asLong());
            }
        }

        int numSpeakers = root.path("num_speakers").asInt(Math.max(1, speakerIdMap.size()));

        return new PiperVoiceConfig(
                sampleRate, quality, espeakVoice, phonemeType, numSpeakers,
                noiseScale, lengthScale, noiseW, phonemeMap, phonemeIdMap, speakerIdMap);
    }

    public int getSampleRate() {
        return sampleRate;
    }

    public String getQuality() {
        return quality;
    }

    public String getEspeakVoice() {
        return espeakVoice;
    }

    public String getPhonemeType() {
        return phonemeType;
    }

    public int getNumSpeakers() {
        return numSpeakers;
    }

    public boolean isMultiSpeaker() {
        return numSpeakers > 1 || !speakerIdMap.isEmpty();
    }

    public float getNoiseScale() {
        return noiseScale;
    }

    public float getLengthScale() {
        return lengthScale;
    }

    public float getNoiseW() {
        return noiseW;
    }

    public Map<String, List<String>> getPhonemeMap() {
        return phonemeMap;
    }

    /**
     * Return a copy of this voice config with additional or overridden {@code phoneme_map}
     * symbol replacements merged on top of the model's built-in {@code .onnx.json} map.
     */
    public PiperVoiceConfig withPhonemeMapOverrides(Map<String, List<String>> overrides) {
        if (overrides == null || overrides.isEmpty()) {
            return this;
        }
        Map<String, List<String>> merged = new LinkedHashMap<>(this.phonemeMap);
        for (Map.Entry<String, List<String>> entry : overrides.entrySet()) {
            if (entry.getKey() != null && !entry.getKey().isEmpty() && entry.getValue() != null) {
                merged.put(entry.getKey(), new ArrayList<>(entry.getValue()));
            }
        }
        return new PiperVoiceConfig(
                sampleRate, quality, espeakVoice, phonemeType, numSpeakers,
                noiseScale, lengthScale, noiseW, merged, phonemeIdMap, speakerIdMap);
    }

    public Map<String, int[]> getPhonemeIdMap() {
        return phonemeIdMap;
    }

    public Map<String, Long> getSpeakerIdMap() {
        return speakerIdMap;
    }

    /**
     * Resolve a speaker name or numeric speaker ID string to its {@code int64} speaker ID.
     */
    public long resolveSpeakerId(String speaker) {
        if (speaker == null || speaker.isBlank()) {
            return 0L;
        }
        Long mapped = speakerIdMap.get(speaker);
        if (mapped != null) {
            return mapped;
        }
        try {
            long parsed = Long.parseLong(speaker.trim());
            if (parsed >= 0 && parsed < numSpeakers) {
                return parsed;
            }
        } catch (NumberFormatException ignored) {
            // Fall through to descriptive error below
        }
        throw new IllegalArgumentException(
                "Unknown Piper speaker '" + speaker + "' (numSpeakers=" + numSpeakers
                        + ", known names=" + speakerIdMap.size() + ")");
    }
}
