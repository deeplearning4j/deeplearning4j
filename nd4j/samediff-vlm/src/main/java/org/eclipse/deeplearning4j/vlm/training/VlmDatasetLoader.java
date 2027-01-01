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

package org.eclipse.deeplearning4j.vlm.training;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.vlm.preprocessing.VLMImagePreprocessor;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.curation.format.ConversationTurn;
import org.nd4j.linalg.dataset.curation.io.FineTuneDataFormat;
import org.nd4j.linalg.dataset.curation.io.FineTuneDatasetLoader;
import org.nd4j.linalg.factory.Nd4j;

import javax.imageio.ImageIO;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Base64;
import java.util.Collections;
import java.util.List;
import java.util.Map;

/**
 * Loads standard on-disk Vision-Language Model (VLM) fine-tuning datasets into
 * {@link VlmTrainingExample} instances:
 * <ul>
 *   <li><b>LLaVA JSON / JSONL</b> ({@code image} + {@code conversations: [{from, value}]})</li>
 *   <li><b>OpenAI Vision JSONL</b> ({@code messages} with {@code image_url} file path or base64 data URI)</li>
 *   <li><b>COCO / Caption / VQA JSONL &amp; CSV</b> ({@code image} + {@code caption}/{@code question}/{@code answer})</li>
 *   <li><b>HuggingFace VLM Parquet</b> (embedded {@code image.bytes} or {@code image.path} + text/conversations)</li>
 *   <li><b>WebDataset {@code .tar}/{@code .tar.gz}</b> (grouped image + {@code .txt}/{@code .json})</li>
 *   <li><b>Video-QA JSONL</b> ({@code frames: [path1, path2, ...]} + {@code conversations}/{@code prompt}/{@code response})</li>
 * </ul>
 */
@Slf4j
public final class VlmDatasetLoader {

    private static final String DEFAULT_CAPTION_PROMPT = "Describe this image.";

    private VlmDatasetLoader() {}

    /**
     * Loads VLM examples from any supported format, resizing images to {@code imageSize x imageSize}
     * (or using {@code preprocessor} when non-null).
     */
    public static List<VlmTrainingExample> load(File datasetFile, File mediaRootDir,
                                                VLMImagePreprocessor preprocessor, int imageSize) throws IOException {
        List<Map<String, Object>> records = FineTuneDatasetLoader.loadRecords(datasetFile);
        File baseDir = mediaRootDir != null ? mediaRootDir : datasetFile.getParentFile();
        List<VlmTrainingExample> examples = new ArrayList<>(records.size());

        for (Map<String, Object> rec : records) {
            List<ConversationTurn> turns = parseVlmTurns(rec);
            List<INDArray> images = extractImages(rec, turns, baseDir, preprocessor, imageSize);
            if (images.isEmpty()) {
                log.debug("Skipping VLM record without decodable image: keys={}", rec.keySet());
                continue;
            }
            String systemMsg = null;
            String firstPrompt = DEFAULT_CAPTION_PROMPT;
            String firstResponse = "";
            for (ConversationTurn t : turns) {
                if ("system".equals(t.getRole()) && systemMsg == null) {
                    systemMsg = t.getContent();
                } else if ("user".equals(t.getRole()) && DEFAULT_CAPTION_PROMPT.equals(firstPrompt)) {
                    firstPrompt = t.getContent();
                } else if ("assistant".equals(t.getRole()) && firstResponse.isEmpty()) {
                    firstResponse = t.getContent();
                }
            }
            if (firstResponse.isEmpty()) {
                continue;
            }
            List<INDArray> extras = images.size() > 1
                    ? images.subList(1, images.size()) : Collections.emptyList();
            examples.add(VlmTrainingExample.builder()
                    .imageFeatures(images.get(0))
                    .prompt(firstPrompt)
                    .response(firstResponse)
                    .systemMessage(systemMsg)
                    .conversations(turns)
                    .additionalImages(extras)
                    .build());
        }
        return examples;
    }

    /** Convenience overload using ImageIO resize + [0, 1] normalization to {@code imageSize}. */
    public static List<VlmTrainingExample> load(File datasetFile, int imageSize) throws IOException {
        return load(datasetFile, datasetFile.getParentFile(), null, imageSize);
    }

    private static List<ConversationTurn> parseVlmTurns(Map<String, Object> rec) {
        if (rec.containsKey("messages") || rec.containsKey("conversations")
                || rec.containsKey("conversation") || rec.containsKey("instruction")) {
            List<List<ConversationTurn>> parsed = FineTuneDatasetLoader.parseConversations(
                    Collections.singletonList(rec), FineTuneDataFormat.AUTO);
            if (!parsed.isEmpty()) {
                return parsed.get(0);
            }
        }
        String prompt = firstString(rec, "prompt", "question", "instruction");
        String response = firstString(rec, "response", "answer", "caption", "text", "output");
        if (response == null || response.isEmpty()) {
            return Collections.emptyList();
        }
        List<ConversationTurn> turns = new ArrayList<>(2);
        turns.add(ConversationTurn.user(prompt != null && !prompt.isEmpty() ? prompt : DEFAULT_CAPTION_PROMPT));
        turns.add(ConversationTurn.assistant(response));
        return turns;
    }

    @SuppressWarnings("unchecked")
    private static List<INDArray> extractImages(Map<String, Object> rec, List<ConversationTurn> turns,
                                                File baseDir, VLMImagePreprocessor preprocessor, int imageSize)
            throws IOException {
        List<INDArray> images = new ArrayList<>();

        // 1) Raw bytes directly from WebDataset or Parquet top-level column
        Object imgBytesObj = rec.get("image_bytes");
        if (imgBytesObj instanceof byte[]) {
            images.add(decodeImageBytes((byte[]) imgBytesObj, preprocessor, imageSize));
        }

        // 2) HuggingFace Parquet struct: image: {bytes, path} or string path
        Object imageObj = rec.get("image");
        if (imageObj instanceof Map) {
            Map<String, Object> imgMap = (Map<String, Object>) imageObj;
            if (imgMap.get("bytes") instanceof byte[]) {
                images.add(decodeImageBytes((byte[]) imgMap.get("bytes"), preprocessor, imageSize));
            } else if (imgMap.get("path") instanceof String) {
                images.add(decodeImageRef((String) imgMap.get("path"), baseDir, preprocessor, imageSize));
            }
        } else if (imageObj instanceof byte[]) {
            images.add(decodeImageBytes((byte[]) imageObj, preprocessor, imageSize));
        } else if (imageObj instanceof String && !((String) imageObj).isEmpty()) {
            images.add(decodeImageRef((String) imageObj, baseDir, preprocessor, imageSize));
        }

        // 3) Multi-image / Video-QA frame path lists: "images" or "frames"
        for (String listKey : new String[]{"images", "frames"}) {
            Object listObj = rec.get(listKey);
            if (listObj instanceof List) {
                for (Object item : (List<?>) listObj) {
                    if (item instanceof String && !((String) item).isEmpty()) {
                        images.add(decodeImageRef((String) item, baseDir, preprocessor, imageSize));
                    } else if (item instanceof byte[]) {
                        images.add(decodeImageBytes((byte[]) item, preprocessor, imageSize));
                    }
                }
            }
        }

        // 4) OpenAI Vision image_url / data URI refs attached on ConversationTurn
        if (images.isEmpty()) {
            for (ConversationTurn turn : turns) {
                for (String ref : turn.getImageRefs()) {
                    images.add(decodeImageRef(ref, baseDir, preprocessor, imageSize));
                }
            }
        }
        return images;
    }

    private static INDArray decodeImageRef(String ref, File baseDir, VLMImagePreprocessor preprocessor,
                                           int imageSize) throws IOException {
        if (ref.startsWith("data:")) {
            int comma = ref.indexOf(',');
            if (comma > 0) {
                byte[] decoded = Base64.getDecoder().decode(ref.substring(comma + 1));
                return decodeImageBytes(decoded, preprocessor, imageSize);
            }
        }
        String path = ref.startsWith("file://") ? ref.substring("file://".length()) : ref;
        File file = new File(path);
        if (!file.isAbsolute() && baseDir != null) {
            file = new File(baseDir, path);
        }
        if (preprocessor != null) {
            INDArray nchw = preprocessor.preprocess(file);
            return nchw.rank() == 4 && nchw.size(0) == 1
                    ? nchw.reshape(nchw.size(1), nchw.size(2), nchw.size(3)) : nchw;
        }
        BufferedImage img = ImageIO.read(file);
        if (img == null) {
            throw new IOException("Unable to decode image file: " + file.getAbsolutePath());
        }
        return bufferedImageToChw(img, imageSize);
    }

    private static INDArray decodeImageBytes(byte[] bytes, VLMImagePreprocessor preprocessor, int imageSize)
            throws IOException {
        BufferedImage img = ImageIO.read(new ByteArrayInputStream(bytes));
        if (img == null) {
            throw new IOException("Unable to decode embedded image bytes (len=" + bytes.length + ")");
        }
        if (preprocessor != null) {
            INDArray nchw = preprocessor.preprocess(img);
            return nchw.rank() == 4 && nchw.size(0) == 1
                    ? nchw.reshape(nchw.size(1), nchw.size(2), nchw.size(3)) : nchw;
        }
        return bufferedImageToChw(img, imageSize);
    }

    private static INDArray bufferedImageToChw(BufferedImage src, int imageSize) {
        int h = imageSize > 0 ? imageSize : src.getHeight();
        int w = imageSize > 0 ? imageSize : src.getWidth();
        BufferedImage resized = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = resized.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g.drawImage(src, 0, 0, w, h, null);
        g.dispose();

        float[] data = new float[3 * h * w];
        int plane = h * w;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int rgb = resized.getRGB(x, y);
                int idx = y * w + x;
                data[idx] = ((rgb >> 16) & 0xFF) / 255.0f;
                data[plane + idx] = ((rgb >> 8) & 0xFF) / 255.0f;
                data[2 * plane + idx] = (rgb & 0xFF) / 255.0f;
            }
        }
        return Nd4j.createFromArray(data).castTo(DataType.FLOAT).reshape(3, h, w);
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
