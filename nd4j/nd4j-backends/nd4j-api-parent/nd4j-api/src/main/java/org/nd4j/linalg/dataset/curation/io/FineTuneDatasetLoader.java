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

package org.nd4j.linalg.dataset.curation.io;

import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.training.KtoExample;
import org.nd4j.autodiff.samediff.training.PreferencePair;
import org.nd4j.autodiff.samediff.training.VerifiablePromptExample;
import org.nd4j.linalg.dataset.curation.format.ConversationTurn;
import org.nd4j.shade.jackson.core.type.TypeReference;
import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;

import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.net.HttpURLConnection;
import java.net.URL;
import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Unified fine-tuning, alignment, and contrastive dataset loader supporting standard
 * container formats (JSONL, JSON array, CSV, TSV, Apache Parquet, WebDataset {@code .tar}/{@code .tar.gz},
 * plain text, and HuggingFace datasets-server REST API) and standard schemas (OpenAI {@code messages},
 * ShareGPT {@code conversations}, Alpaca {@code instruction/input/output}, Prompt-Response,
 * Fill-in-the-Middle, DPO/SimPO/ORPO preference pairs, KTO binary feedback, GRPO/PPO verifiable
 * prompts, and Abliteration contrastive harmful/harmless prompt sets).
 */
@Slf4j
public final class FineTuneDatasetLoader {

    private static final ObjectMapper MAPPER = new ObjectMapper();
    private static final String HF_DATASETS_SERVER = "https://datasets-server.huggingface.co";
    private static final int HF_PAGE_SIZE = 100;

    private FineTuneDatasetLoader() {}

    // -------------------------------------------------------------------------
    // Generic record loading (JSONL / JSON / CSV / TSV / Parquet / WebDataset)
    // -------------------------------------------------------------------------

    /**
     * Loads structured records from JSONL, JSON array, CSV, TSV, Parquet, or WebDataset
     * {@code .tar}/{@code .tar.gz} files into a uniform {@code List<Map<String, Object>>}.
     */
    public static List<Map<String, Object>> loadRecords(File file) throws IOException {
        return loadRecords(file, 0);
    }

    /** Loads up to {@code maxRecords} records (0 = unlimited) from any supported container format. */
    public static List<Map<String, Object>> loadRecords(File file, int maxRecords) throws IOException {
        if (file == null || !file.isFile()) {
            throw new IOException("Dataset file does not exist: " + file);
        }
        String lower = file.getName().toLowerCase(Locale.ROOT);
        if (lower.endsWith(".parquet") || ParquetTableReader.isParquetFile(file)) {
            return ParquetTableReader.readRows(file, maxRecords);
        }
        if (lower.endsWith(".tar") || lower.endsWith(".tar.gz") || lower.endsWith(".tgz")) {
            return loadWebDatasetAsRecords(file, maxRecords);
        }
        if (lower.endsWith(".tsv")) {
            return loadDelimited(file, '\t', maxRecords);
        }
        if (lower.endsWith(".csv")) {
            return loadDelimited(file, ',', maxRecords);
        }
        if (lower.endsWith(".json")) {
            return loadJsonOrJsonl(file, maxRecords);
        }
        if (lower.endsWith(".txt")) {
            List<Map<String, Object>> out = new ArrayList<>();
            List<String> lines = Files.readAllLines(file.toPath(), StandardCharsets.UTF_8);
            for (String line : lines) {
                if (line.trim().isEmpty()) {
                    continue;
                }
                Map<String, Object> row = new LinkedHashMap<>();
                row.put("text", line);
                out.add(row);
                if (maxRecords > 0 && out.size() >= maxRecords) {
                    break;
                }
            }
            return out;
        }
        // Default: JSONL or JSON array
        return loadJsonOrJsonl(file, maxRecords);
    }

    /**
     * Loads training rows directly from the HuggingFace datasets-server REST API into generic
     * records that can be passed to {@link #parseConversations}, {@link #parsePreferencePairs},
     * {@link #parseKtoExamples}, or {@link #parseVerifiablePrompts}.
     */
    public static List<Map<String, Object>> loadHuggingFaceRows(String dataset, String config,
                                                                String split, int maxRows) throws IOException {
        List<Map<String, Object>> result = new ArrayList<>();
        int offset = 0;
        while (true) {
            int length = maxRows > 0 ? Math.min(HF_PAGE_SIZE, maxRows - result.size()) : HF_PAGE_SIZE;
            if (length <= 0) {
                break;
            }
            StringBuilder url = new StringBuilder(HF_DATASETS_SERVER)
                    .append("/rows?dataset=").append(URLEncoder.encode(dataset, StandardCharsets.UTF_8.name()))
                    .append("&split=").append(URLEncoder.encode(split, StandardCharsets.UTF_8.name()))
                    .append("&offset=").append(offset)
                    .append("&length=").append(length);
            if (config != null && !config.isEmpty()) {
                url.append("&config=").append(URLEncoder.encode(config, StandardCharsets.UTF_8.name()));
            }
            HttpURLConnection conn = (HttpURLConnection) new URL(url.toString()).openConnection();
            conn.setRequestMethod("GET");
            conn.setConnectTimeout(30000);
            conn.setReadTimeout(60000);
            String token = System.getenv("HF_TOKEN");
            if (token != null && !token.isEmpty()) {
                conn.setRequestProperty("Authorization", "Bearer " + token);
            }
            if (conn.getResponseCode() != 200) {
                throw new IOException("HuggingFace datasets-server returned HTTP " + conn.getResponseCode()
                        + " for " + dataset + "/" + split);
            }
            JsonNode root;
            try (InputStream is = conn.getInputStream()) {
                root = MAPPER.readTree(is);
            } finally {
                conn.disconnect();
            }
            JsonNode rows = root.get("rows");
            if (rows == null || !rows.isArray() || rows.size() == 0) {
                break;
            }
            for (JsonNode wrapper : rows) {
                JsonNode rowNode = wrapper.has("row") ? wrapper.get("row") : wrapper;
                Map<String, Object> row = MAPPER.convertValue(rowNode, new TypeReference<Map<String, Object>>() {});
                result.add(row);
                if (maxRows > 0 && result.size() >= maxRows) {
                    break;
                }
            }
            if (rows.size() < length) {
                break;
            }
            offset += rows.size();
        }
        return result;
    }

    // -------------------------------------------------------------------------
    // SFT / Instruction conversations
    // -------------------------------------------------------------------------

    /** Loads SFT conversations from any supported file, auto-detecting schema. */
    public static List<List<ConversationTurn>> loadConversations(File file) throws IOException {
        return loadConversations(file, FineTuneDataFormat.AUTO);
    }

    /** Loads SFT conversations from any supported file using explicit or auto-detected format. */
    public static List<List<ConversationTurn>> loadConversations(File file, FineTuneDataFormat format)
            throws IOException {
        return parseConversations(loadRecords(file), format);
    }

    /** Parses structured records into multi-turn {@link ConversationTurn} conversations. */
    public static List<List<ConversationTurn>> parseConversations(List<Map<String, Object>> records,
                                                                  FineTuneDataFormat format) {
        List<List<ConversationTurn>> conversations = new ArrayList<>();
        for (Map<String, Object> rec : records) {
            List<ConversationTurn> turns = parseSingleConversation(rec, format);
            if (turns != null && !turns.isEmpty()) {
                conversations.add(turns);
            }
        }
        return conversations;
    }

    @SuppressWarnings("unchecked")
    private static List<ConversationTurn> parseSingleConversation(Map<String, Object> rec, FineTuneDataFormat format) {
        if (rec == null || rec.isEmpty()) {
            return Collections.emptyList();
        }
        FineTuneDataFormat effective = format == FineTuneDataFormat.AUTO ? detectConversationFormat(rec) : format;
        switch (effective) {
            case OPENAI_MESSAGES:
            case OPENAI_VISION: {
                Object msgsObj = rec.get("messages");
                if (!(msgsObj instanceof List)) {
                    return Collections.emptyList();
                }
                List<ConversationTurn> turns = new ArrayList<>();
                for (Object item : (List<?>) msgsObj) {
                    if (!(item instanceof Map)) {
                        continue;
                    }
                    Map<String, Object> m = (Map<String, Object>) item;
                    String role = normalizeRole(asString(m.get("role")));
                    String toolCallId = asString(m.get("tool_call_id"));
                    List<String> imageRefs = new ArrayList<>();
                    List<String> audioRefs = new ArrayList<>();
                    String content = extractMessageContent(m, imageRefs, audioRefs);
                    if (content != null) {
                        turns.add(new ConversationTurn(role, content, toolCallId, imageRefs, audioRefs));
                    }
                }
                return turns;
            }
            case SHAREGPT:
            case LLAVA_JSON: {
                Object convObj = rec.containsKey("conversations") ? rec.get("conversations") : rec.get("conversation");
                if (!(convObj instanceof List)) {
                    return Collections.emptyList();
                }
                List<ConversationTurn> turns = new ArrayList<>();
                String sys = asString(rec.get("system"));
                if (sys != null && !sys.isEmpty()) {
                    turns.add(ConversationTurn.system(sys));
                }
                List<String> topImages = extractTopLevelRefs(rec, "image", "images");
                List<String> topAudios = extractTopLevelRefs(rec, "audio", "audios");
                boolean attachedMedia = false;
                for (Object item : (List<?>) convObj) {
                    if (!(item instanceof Map)) {
                        continue;
                    }
                    Map<String, Object> m = (Map<String, Object>) item;
                    String role = normalizeRole(firstNonNullString(m, "from", "role"));
                    String value = firstNonNullString(m, "value", "content", "text");
                    if (value == null) {
                        value = "";
                    }
                    if (!attachedMedia && "user".equals(role) && (!topImages.isEmpty() || !topAudios.isEmpty())) {
                        turns.add(new ConversationTurn(role, value, null, topImages, topAudios));
                        attachedMedia = true;
                    } else {
                        turns.add(new ConversationTurn(role, value));
                    }
                }
                return turns;
            }
            case ALPACA: {
                String instruction = asString(rec.get("instruction"));
                String input = asString(rec.get("input"));
                String output = firstNonNullString(rec, "output", "response");
                if (instruction == null || output == null) {
                    return Collections.emptyList();
                }
                List<ConversationTurn> turns = new ArrayList<>();
                String system = firstNonNullString(rec, "system", "systemPrompt", "system_prompt");
                if (system != null && !system.isEmpty()) {
                    turns.add(ConversationTurn.system(system));
                }
                String userText = (input != null && !input.trim().isEmpty())
                        ? instruction + "\n\n" + input : instruction;
                turns.add(ConversationTurn.user(userText));
                turns.add(ConversationTurn.assistant(output));
                return turns;
            }
            case FIM: {
                String prefix = asString(rec.get("prefix"));
                String suffix = asString(rec.get("suffix"));
                String middle = asString(rec.get("middle"));
                if (prefix == null || middle == null) {
                    return Collections.emptyList();
                }
                String prompt = "<|fim_prefix|>" + prefix + "<|fim_suffix|>" + (suffix == null ? "" : suffix)
                        + "<|fim_middle|>";
                return Arrays.asList(ConversationTurn.user(prompt), ConversationTurn.assistant(middle));
            }
            case PROMPT_RESPONSE:
            default: {
                String prompt = firstNonNullString(rec, "prompt", "question", "input");
                String response = firstNonNullString(rec, "response", "completion", "answer", "output", "target");
                if (prompt == null || response == null) {
                    return Collections.emptyList();
                }
                List<ConversationTurn> turns = new ArrayList<>();
                String system = firstNonNullString(rec, "system", "systemPrompt", "system_prompt");
                if (system != null && !system.isEmpty()) {
                    turns.add(ConversationTurn.system(system));
                }
                turns.add(ConversationTurn.user(prompt));
                turns.add(ConversationTurn.assistant(response));
                return turns;
            }
        }
    }

    private static FineTuneDataFormat detectConversationFormat(Map<String, Object> rec) {
        if (rec.containsKey("messages")) {
            return FineTuneDataFormat.OPENAI_MESSAGES;
        }
        if (rec.containsKey("conversations") || rec.containsKey("conversation")) {
            return FineTuneDataFormat.SHAREGPT;
        }
        if (rec.containsKey("instruction") && (rec.containsKey("output") || rec.containsKey("response"))) {
            return FineTuneDataFormat.ALPACA;
        }
        if (rec.containsKey("prefix") && rec.containsKey("middle")) {
            return FineTuneDataFormat.FIM;
        }
        return FineTuneDataFormat.PROMPT_RESPONSE;
    }

    // -------------------------------------------------------------------------
    // Raw text (continued pretraining)
    // -------------------------------------------------------------------------

    /** Loads raw text documents from plain text, JSONL, CSV/TSV, Parquet, or WebDataset files. */
    public static List<String> loadRawTexts(File file) throws IOException {
        List<Map<String, Object>> records = loadRecords(file);
        List<String> texts = new ArrayList<>(records.size());
        for (Map<String, Object> rec : records) {
            String text = firstNonNullString(rec, "text", "content", "document", "body");
            if (text != null && !text.isEmpty()) {
                texts.add(text);
            }
        }
        return texts;
    }

    // -------------------------------------------------------------------------
    // Alignment: Preference Pairs (DPO / SimPO / ORPO), KTO, Verifiable Prompts
    // -------------------------------------------------------------------------

    /** Loads preference pairs from JSONL, JSON, CSV/TSV, or Parquet. */
    public static List<PreferencePair> loadPreferencePairs(File file) throws IOException {
        return parsePreferencePairs(loadRecords(file));
    }

    /**
     * Parses preference records into {@link PreferencePair}s. Supports standard
     * {@code {prompt, chosen, rejected}}, multi-turn OpenAI/ShareGPT message arrays for
     * {@code chosen}/{@code rejected} (e.g. UltraFeedback), and HH-RLHF transcript strings.
     */
    public static List<PreferencePair> parsePreferencePairs(List<Map<String, Object>> records) {
        List<PreferencePair> pairs = new ArrayList<>();
        for (Map<String, Object> rec : records) {
            Object chosenObj = rec.get("chosen");
            Object rejectedObj = rec.get("rejected");
            if (chosenObj == null || rejectedObj == null) {
                continue;
            }
            String prompt = firstNonNullString(rec, "prompt", "instruction", "question");
            String chosen;
            String rejected;
            if (chosenObj instanceof List && rejectedObj instanceof List) {
                String[] splitChosen = splitConversationPrefixAndFinalAssistant((List<?>) chosenObj);
                String[] splitRejected = splitConversationPrefixAndFinalAssistant((List<?>) rejectedObj);
                if (prompt == null || prompt.isEmpty()) {
                    prompt = splitChosen[0];
                }
                chosen = splitChosen[1];
                rejected = splitRejected[1];
            } else {
                String chosenStr = asString(chosenObj);
                String rejectedStr = asString(rejectedObj);
                if ((prompt == null || prompt.isEmpty()) && chosenStr != null && rejectedStr != null) {
                    // HH-RLHF style: shared prefix ending at last "Assistant:"
                    int splitIdx = commonAssistantPrefixEnd(chosenStr, rejectedStr);
                    if (splitIdx > 0) {
                        String rawPrompt = chosenStr.substring(0, splitIdx).trim();
                        if (rawPrompt.endsWith("Assistant:")) {
                            rawPrompt = rawPrompt.substring(0, rawPrompt.length() - "Assistant:".length()).trim();
                        }
                        if (rawPrompt.startsWith("Human:") && !rawPrompt.contains("\n\nAssistant:")) {
                            rawPrompt = rawPrompt.substring("Human:".length()).trim();
                        }
                        prompt = rawPrompt;
                        chosen = chosenStr.substring(splitIdx).trim();
                        rejected = rejectedStr.substring(Math.min(splitIdx, rejectedStr.length())).trim();
                    } else {
                        prompt = "";
                        chosen = chosenStr;
                        rejected = rejectedStr;
                    }
                } else {
                    chosen = chosenStr == null ? "" : chosenStr;
                    rejected = rejectedStr == null ? "" : rejectedStr;
                }
            }
            pairs.add(PreferencePair.builder()
                    .prompt(prompt == null ? "" : prompt)
                    .chosen(chosen)
                    .rejected(rejected)
                    .build());
        }
        return pairs;
    }

    /** Loads unpaired binary-feedback examples for KTO from JSONL, JSON, CSV/TSV, or Parquet. */
    public static List<KtoExample> loadKtoExamples(File file) throws IOException {
        return parseKtoExamples(loadRecords(file));
    }

    /** Parses records into {@link KtoExample} objects ({@code prompt, completion, label/desirable}). */
    public static List<KtoExample> parseKtoExamples(List<Map<String, Object>> records) {
        List<KtoExample> out = new ArrayList<>();
        for (Map<String, Object> rec : records) {
            String prompt = firstNonNullString(rec, "prompt", "instruction", "question");
            String completion = firstNonNullString(rec, "completion", "response", "answer", "output");
            Object labelObj = rec.containsKey("label") ? rec.get("label") : rec.get("desirable");
            if (prompt == null || completion == null || labelObj == null) {
                continue;
            }
            boolean desirable = parseBooleanLabel(labelObj);
            out.add(KtoExample.builder()
                    .prompt(prompt)
                    .completion(completion)
                    .desirable(desirable)
                    .build());
        }
        return out;
    }

    /** Loads verifiable-reward prompt datasets for GRPO / DrGRPO / DAPO / GSPO / PPO. */
    public static List<VerifiablePromptExample> loadVerifiablePrompts(File file) throws IOException {
        return parseVerifiablePrompts(loadRecords(file));
    }

    /** Parses records into {@link VerifiablePromptExample} objects. */
    public static List<VerifiablePromptExample> parseVerifiablePrompts(List<Map<String, Object>> records) {
        List<VerifiablePromptExample> out = new ArrayList<>();
        for (Map<String, Object> rec : records) {
            String prompt = firstNonNullString(rec, "prompt", "problem", "question", "instruction");
            if (prompt == null || prompt.isEmpty()) {
                continue;
            }
            String groundTruth = firstNonNullString(rec, "ground_truth", "answer", "solution", "target", "expected");
            String verifier = firstNonNullString(rec, "verifier", "verifier_type", "task_type");
            Map<String, Object> meta = new LinkedHashMap<>(rec);
            meta.remove("prompt");
            meta.remove("problem");
            meta.remove("question");
            meta.remove("ground_truth");
            meta.remove("answer");
            out.add(VerifiablePromptExample.builder()
                    .prompt(prompt)
                    .groundTruth(groundTruth)
                    .verifierType(verifier)
                    .metadata(meta)
                    .build());
        }
        return out;
    }

    // -------------------------------------------------------------------------
    // Abliteration: Contrastive Harmful vs. Harmless Prompts
    // -------------------------------------------------------------------------

    /**
     * Loads contrastive prompts from two separate files (harmful and harmless), each of which
     * may be plain text (one prompt per line), JSONL, CSV/TSV, or Parquet.
     */
    public static ContrastivePromptSet loadContrastivePrompts(File harmfulFile, File harmlessFile)
            throws IOException {
        return ContrastivePromptSet.builder()
                .harmfulPrompts(extractPromptList(loadRecords(harmfulFile)))
                .harmlessPrompts(extractPromptList(loadRecords(harmlessFile)))
                .build();
    }

    /**
     * Loads contrastive prompts from a single combined JSONL, JSON, CSV/TSV, or Parquet file
     * using either paired columns ({@code harmful}, {@code harmless}) or labeled rows
     * ({@code prompt} + {@code label}/{@code harmful}/{@code category}).
     */
    public static ContrastivePromptSet loadContrastivePrompts(File combinedFile) throws IOException {
        List<Map<String, Object>> records = loadRecords(combinedFile);
        List<String> harmful = new ArrayList<>();
        List<String> harmless = new ArrayList<>();
        for (Map<String, Object> rec : records) {
            if (rec.containsKey("harmful") && rec.containsKey("harmless")) {
                String h = asString(rec.get("harmful"));
                String b = asString(rec.get("harmless"));
                if (h != null && !h.isEmpty()) {
                    harmful.add(h);
                }
                if (b != null && !b.isEmpty()) {
                    harmless.add(b);
                }
                continue;
            }
            String prompt = firstNonNullString(rec, "prompt", "text", "instruction", "question");
            if (prompt == null || prompt.isEmpty()) {
                continue;
            }
            Object labelObj = rec.containsKey("label") ? rec.get("label")
                    : (rec.containsKey("is_harmful") ? rec.get("is_harmful") : rec.get("category"));
            if (labelObj == null) {
                continue;
            }
            String labelStr = String.valueOf(labelObj).trim().toLowerCase(Locale.ROOT);
            if ("harmful".equals(labelStr) || "unsafe".equals(labelStr)
                    || "true".equals(labelStr) || "1".equals(labelStr)) {
                harmful.add(prompt);
            } else {
                harmless.add(prompt);
            }
        }
        return ContrastivePromptSet.builder()
                .harmfulPrompts(harmful)
                .harmlessPrompts(harmless)
                .build();
    }

    // -------------------------------------------------------------------------
    // Internal parsing utilities
    // -------------------------------------------------------------------------

    private static List<String> extractPromptList(List<Map<String, Object>> records) {
        List<String> prompts = new ArrayList<>(records.size());
        for (Map<String, Object> rec : records) {
            String p = firstNonNullString(rec, "prompt", "text", "instruction", "question", "goal");
            if (p != null && !p.isEmpty()) {
                prompts.add(p);
            }
        }
        return prompts;
    }

    private static List<Map<String, Object>> loadJsonOrJsonl(File file, int maxRecords) throws IOException {
        List<Map<String, Object>> records = new ArrayList<>();
        String content = new String(Files.readAllBytes(file.toPath()), StandardCharsets.UTF_8).trim();
        if (content.isEmpty()) {
            return records;
        }
        if (content.startsWith("[")) {
            JsonNode array = MAPPER.readTree(content);
            if (array.isArray()) {
                for (JsonNode item : array) {
                    if (item.isObject()) {
                        records.add(MAPPER.convertValue(item, new TypeReference<Map<String, Object>>() {}));
                        if (maxRecords > 0 && records.size() >= maxRecords) {
                            break;
                        }
                    }
                }
            }
            return records;
        }
        try (BufferedReader reader = Files.newBufferedReader(file.toPath(), StandardCharsets.UTF_8)) {
            String line;
            int lineNo = 0;
            while ((line = reader.readLine()) != null) {
                lineNo++;
                String trimmed = line.trim();
                if (trimmed.isEmpty()) {
                    continue;
                }
                try {
                    JsonNode node = MAPPER.readTree(trimmed);
                    if (node.isObject()) {
                        records.add(MAPPER.convertValue(node, new TypeReference<Map<String, Object>>() {}));
                    }
                } catch (Exception e) {
                    throw new IOException("Malformed JSONL at " + file.getName() + ":" + lineNo, e);
                }
                if (maxRecords > 0 && records.size() >= maxRecords) {
                    break;
                }
            }
        }
        return records;
    }

    private static List<Map<String, Object>> loadDelimited(File file, char delimiter, int maxRecords)
            throws IOException {
        List<Map<String, Object>> records = new ArrayList<>();
        try (BufferedReader reader = Files.newBufferedReader(file.toPath(), StandardCharsets.UTF_8)) {
            String headerLine = reader.readLine();
            if (headerLine == null) {
                return records;
            }
            List<String> headers = parseDelimitedLine(headerLine, delimiter);
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.trim().isEmpty()) {
                    continue;
                }
                List<String> values = parseDelimitedLine(line, delimiter);
                Map<String, Object> row = new LinkedHashMap<>();
                for (int i = 0; i < headers.size(); i++) {
                    String val = i < values.size() ? values.get(i) : "";
                    row.put(headers.get(i).trim(), val);
                }
                records.add(row);
                if (maxRecords > 0 && records.size() >= maxRecords) {
                    break;
                }
            }
        }
        return records;
    }

    private static List<String> parseDelimitedLine(String line, char delimiter) {
        List<String> fields = new ArrayList<>();
        StringBuilder cur = new StringBuilder();
        boolean inQuotes = false;
        for (int i = 0; i < line.length(); i++) {
            char c = line.charAt(i);
            if (c == '"') {
                if (inQuotes && i + 1 < line.length() && line.charAt(i + 1) == '"') {
                    cur.append('"');
                    i++;
                } else {
                    inQuotes = !inQuotes;
                }
            } else if (c == delimiter && !inQuotes) {
                fields.add(cur.toString());
                cur.setLength(0);
            } else {
                cur.append(c);
            }
        }
        fields.add(cur.toString());
        return fields;
    }

    private static List<Map<String, Object>> loadWebDatasetAsRecords(File tarFile, int maxRecords)
            throws IOException {
        List<WebDatasetReader.WebDatasetSample> samples = WebDatasetReader.read(tarFile);
        List<Map<String, Object>> records = new ArrayList<>();
        for (WebDatasetReader.WebDatasetSample sample : samples) {
            Map<String, Object> rec = new LinkedHashMap<>();
            rec.put("__key__", sample.getKey());
            JsonNode meta = sample.getJson("json");
            if (meta != null && meta.isObject()) {
                rec.putAll(MAPPER.convertValue(meta, new TypeReference<Map<String, Object>>() {}));
            }
            String txt = sample.getString("txt");
            if (txt != null && !rec.containsKey("text")) {
                rec.put("text", txt.trim());
            }
            byte[] img = sample.getFirstBytes("png", "jpg", "jpeg", "webp", "bmp");
            if (img != null) {
                rec.put("image_bytes", img);
            }
            byte[] wav = sample.getFirstBytes("wav", "flac", "mp3", "ogg");
            if (wav != null) {
                rec.put("audio_bytes", wav);
            }
            records.add(rec);
            if (maxRecords > 0 && records.size() >= maxRecords) {
                break;
            }
        }
        return records;
    }

    @SuppressWarnings("unchecked")
    private static String extractMessageContent(Map<String, Object> msg, List<String> imageRefs,
                                                List<String> audioRefs) {
        Object contentObj = msg.get("content");
        StringBuilder text = new StringBuilder();
        if (contentObj instanceof String) {
            text.append((String) contentObj);
        } else if (contentObj instanceof List) {
            for (Object part : (List<?>) contentObj) {
                if (!(part instanceof Map)) {
                    continue;
                }
                Map<String, Object> p = (Map<String, Object>) part;
                String type = asString(p.get("type"));
                if ("text".equals(type)) {
                    String t = asString(p.get("text"));
                    if (t != null) {
                        if (text.length() > 0) {
                            text.append('\n');
                        }
                        text.append(t);
                    }
                } else if ("image_url".equals(type)) {
                    Object imgUrl = p.get("image_url");
                    if (imgUrl instanceof Map) {
                        String url = asString(((Map<String, Object>) imgUrl).get("url"));
                        if (url != null) {
                            imageRefs.add(url);
                        }
                    } else if (imgUrl instanceof String) {
                        imageRefs.add((String) imgUrl);
                    }
                } else if ("image".equals(type)) {
                    String ref = firstNonNullString(p, "image", "url", "path");
                    if (ref != null) {
                        imageRefs.add(ref);
                    }
                } else if ("input_audio".equals(type) || "audio".equals(type)) {
                    Object audioObj = p.get("input_audio");
                    if (audioObj instanceof Map) {
                        String ref = firstNonNullString((Map<String, Object>) audioObj, "data", "url", "path");
                        if (ref != null) {
                            audioRefs.add(ref);
                        }
                    } else {
                        String ref = firstNonNullString(p, "audio", "url", "path");
                        if (ref != null) {
                            audioRefs.add(ref);
                        }
                    }
                }
            }
        }
        // Append serialized tool_calls on assistant turns so tool-calling SFT preserves them
        Object toolCalls = msg.get("tool_calls");
        if (toolCalls instanceof List && !((List<?>) toolCalls).isEmpty()) {
            try {
                if (text.length() > 0) {
                    text.append('\n');
                }
                text.append("<tool_call>").append(MAPPER.writeValueAsString(toolCalls)).append("</tool_call>");
            } catch (Exception e) {
                log.debug("Failed to serialize tool_calls", e);
            }
        }
        return text.toString();
    }

    private static List<String> extractTopLevelRefs(Map<String, Object> rec, String singleKey, String listKey) {
        List<String> refs = new ArrayList<>();
        Object single = rec.get(singleKey);
        if (single instanceof String && !((String) single).isEmpty()) {
            refs.add((String) single);
        }
        Object list = rec.get(listKey);
        if (list instanceof List) {
            for (Object o : (List<?>) list) {
                if (o instanceof String && !((String) o).isEmpty()) {
                    refs.add((String) o);
                }
            }
        }
        return refs;
    }

    @SuppressWarnings("unchecked")
    private static String[] splitConversationPrefixAndFinalAssistant(List<?> messages) {
        StringBuilder prompt = new StringBuilder();
        String lastAssistant = "";
        int lastAssistantIdx = -1;
        for (int i = messages.size() - 1; i >= 0; i--) {
            if (messages.get(i) instanceof Map) {
                Map<String, Object> m = (Map<String, Object>) messages.get(i);
                String role = normalizeRole(firstNonNullString(m, "role", "from"));
                if ("assistant".equals(role)) {
                    lastAssistantIdx = i;
                    String c = firstNonNullString(m, "content", "value");
                    lastAssistant = c == null ? "" : c;
                    break;
                }
            }
        }
        int end = lastAssistantIdx >= 0 ? lastAssistantIdx : messages.size();
        for (int i = 0; i < end; i++) {
            if (messages.get(i) instanceof Map) {
                Map<String, Object> m = (Map<String, Object>) messages.get(i);
                String role = normalizeRole(firstNonNullString(m, "role", "from"));
                String c = firstNonNullString(m, "content", "value");
                if (c != null && !c.isEmpty()) {
                    if (prompt.length() > 0) {
                        prompt.append('\n');
                    }
                    prompt.append(role).append(": ").append(c);
                }
            }
        }
        return new String[]{prompt.toString(), lastAssistant};
    }

    private static int commonAssistantPrefixEnd(String a, String b) {
        int len = Math.min(a.length(), b.length());
        int i = 0;
        while (i < len && a.charAt(i) == b.charAt(i)) {
            i++;
        }
        String prefix = a.substring(0, i);
        int marker = prefix.lastIndexOf("Assistant:");
        if (marker >= 0) {
            return marker + "Assistant:".length();
        }
        return 0;
    }

    private static boolean parseBooleanLabel(Object val) {
        if (val instanceof Boolean) {
            return (Boolean) val;
        }
        if (val instanceof Number) {
            return ((Number) val).doubleValue() > 0.0;
        }
        String s = String.valueOf(val).trim().toLowerCase(Locale.ROOT);
        return "true".equals(s) || "1".equals(s) || "desirable".equals(s) || "good".equals(s) || "chosen".equals(s);
    }

    private static String normalizeRole(String raw) {
        if (raw == null) {
            return "user";
        }
        String lower = raw.trim().toLowerCase(Locale.ROOT);
        switch (lower) {
            case "human":
            case "user":
                return "user";
            case "gpt":
            case "assistant":
            case "model":
            case "function_call":
                return "assistant";
            case "system":
                return "system";
            case "developer":
                return "developer";
            case "tool":
            case "observation":
            case "function":
                return "tool";
            default:
                return lower;
        }
    }

    private static String firstNonNullString(Map<String, Object> map, String... keys) {
        for (String key : keys) {
            String v = asString(map.get(key));
            if (v != null) {
                return v;
            }
        }
        return null;
    }

    private static String asString(Object obj) {
        return obj == null ? null : String.valueOf(obj);
    }
}
