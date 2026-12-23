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

package org.eclipse.deeplearning4j.audio.zonos3;

import org.eclipse.deeplearning4j.llm.tokenizer.HuggingFaceTokenizer;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * ZONOS3-Small SuperBPE text tokenizer adapter.
 *
 * <p>Maps HuggingFace BPE IDs to ZONOS3 model IDs via {@code modelId = bpeId + BPE_OFFSET (4)}
 * and handles inline {@code [speaker:k]} / {@code [pause:x]} tags.</p>
 */
public class Zonos3Tokenizer implements AutoCloseable {

    private static final double[] PAUSE_EDGES = {0.35, 0.5, 0.65, 0.85, 1.15, 1.5, 2.0, 2.8, 3.7, 5.0};
    private static final Pattern SPECIAL_SURFACE = Pattern.compile(
            "\\[(?<bc>backchannel:)?speaker[: ](?<k>\\d{1,2})]|\\[pause:(?<p>\\d+(?:\\.\\d+)?)s?]");

    private final HuggingFaceTokenizer hfTokenizer;
    private final int bpeVocabSize;

    private Zonos3Tokenizer(HuggingFaceTokenizer hfTokenizer) {
        this.hfTokenizer = hfTokenizer;
        this.bpeVocabSize = hfTokenizer.getVocabSize();
    }

    public static Zonos3Tokenizer fromFile(Path tokenizerJson) throws IOException {
        return new Zonos3Tokenizer(HuggingFaceTokenizer.fromFile(tokenizerJson.toFile()));
    }

    /** Encode plain text to ZONOS3 model token IDs (BPE id + 4). */
    public int[] encodeTextIds(String text) {
        if (text == null || text.isEmpty()) {
            return new int[0];
        }
        int[] raw = hfTokenizer.encode(text, false).getIds();
        int[] shifted = new int[raw.length];
        for (int i = 0; i < raw.length; i++) {
            shifted[i] = raw[i] + Zonos3Config.BPE_OFFSET;
        }
        return shifted;
    }

    /** Encode chat text including {@code [speaker:k]} and {@code [pause:x]} special tags. */
    public int[] encodeChatTextIds(String text) {
        if (text == null || text.isEmpty()) {
            return new int[0];
        }
        List<Integer> out = new ArrayList<>();
        Matcher m = SPECIAL_SURFACE.matcher(text);
        int pos = 0;
        while (m.find()) {
            Integer special = null;
            String pStr = m.group("p");
            if (pStr != null) {
                int bucket = pauseBucket(Double.parseDouble(pStr));
                if (bucket > 0) {
                    special = 41011 + bucket;
                }
            } else {
                int k = Integer.parseInt(m.group("k"));
                if (k >= 1 && k <= 16) {
                    special = (m.group("bc") != null ? 40995 : Zonos3Config.SPEAKER_BASE) + k;
                }
            }
            if (special == null) {
                continue;
            }
            if (m.start() > pos) {
                for (int id : encodeTextIds(text.substring(pos, m.start()))) {
                    out.add(id);
                }
            }
            out.add(special);
            pos = m.end();
        }
        if (pos < text.length()) {
            for (int id : encodeTextIds(text.substring(pos))) {
                out.add(id);
            }
        }
        return out.stream().mapToInt(Integer::intValue).toArray();
    }

    /** Decode ZONOS3 model token IDs back to UTF-8 text (handling BPE offset and chat specials). */
    public String decodeModelIds(int[] modelIds) {
        if (modelIds == null || modelIds.length == 0) {
            return "";
        }
        StringBuilder sb = new StringBuilder();
        List<Integer> bpeRun = new ArrayList<>();
        for (int id : modelIds) {
            if (id >= Zonos3Config.BPE_OFFSET && id < Zonos3Config.BPE_OFFSET + bpeVocabSize) {
                bpeRun.add(id - Zonos3Config.BPE_OFFSET);
            } else {
                flushBpeRun(bpeRun, sb);
                String surface = specialSurface(id);
                if (surface != null) {
                    sb.append(surface);
                }
            }
        }
        flushBpeRun(bpeRun, sb);
        return sb.toString();
    }

    public String decodeSingleToken(int modelId) {
        return decodeModelIds(new int[]{modelId});
    }

    private void flushBpeRun(List<Integer> run, StringBuilder sb) {
        if (run.isEmpty()) return;
        int[] ids = run.stream().mapToInt(Integer::intValue).toArray();
        sb.append(hfTokenizer.decode(ids, false));
        run.clear();
    }

    public static int pauseBucket(double seconds) {
        int bucket = 0;
        for (int i = 0; i < PAUSE_EDGES.length; i++) {
            if (seconds + 1e-9 >= PAUSE_EDGES[i]) {
                bucket = i + 1;
            }
        }
        return bucket;
    }

    public static String specialSurface(int modelId) {
        if (modelId >= 40975 && modelId <= 40990) {
            return "[speaker:" + (modelId - 40974) + "]";
        }
        if (modelId >= 40996 && modelId <= 41011) {
            return "[backchannel:speaker:" + (modelId - 40995) + "]";
        }
        if (modelId >= 41012 && modelId <= 41021) {
            int k = modelId - 41011;
            return "[pause:" + PAUSE_EDGES[k - 1] + "]";
        }
        return null;
    }

    @Override
    public void close() throws Exception {
        hfTokenizer.close();
    }
}
