/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.sdx.aot;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.llm.generation.ChatGenerationResult;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipeline;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig;
import org.eclipse.deeplearning4j.llm.generation.GenerationResult;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KvCacheStrategy;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.tokenizer.ChatTemplate;
import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.HuggingFaceTokenizer;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.NativeExpertStreamStore;
import org.nd4j.ggml.GGMLModelImport;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;
import org.nd4j.shade.jackson.databind.node.ArrayNode;
import org.nd4j.shade.jackson.databind.node.ObjectNode;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * JVM-independent engine behind the SDX AOT exports: one place that loads a model
 * (GGUF or native SameDiff formats), resolves a tokenizer, owns a long-lived
 * {@link GenerationPipeline}, and runs generation. Used by both the {@code sdx-llm}
 * CLI ({@link SdxLlmCli}) and the {@code libsdx_llm} C ABI ({@link SdxLlmCApi}).
 *
 * <p>All option plumbing is JSON (shaded Jackson tree API only — no databind
 * reflection) so the C ABI stays stable while options evolve. See ADR 0109.</p>
 */
@Slf4j
public final class SdxLlmCore implements SdxLlmModel {

    private static final ObjectMapper MAPPER = new ObjectMapper();

    private final SameDiff decoder;
    private final Tokenizer tokenizer;
    private final GenerationPipeline pipeline;
    private final int defaultMaxNewTokens;
    private final SamplingConfig defaultSampling;
    private volatile GenerationResult lastResult;

    private SdxLlmCore(SameDiff decoder, Tokenizer tokenizer, GenerationPipeline pipeline,
                       int defaultMaxNewTokens, SamplingConfig defaultSampling) {
        this.decoder = decoder;
        this.tokenizer = tokenizer;
        this.pipeline = pipeline;
        this.defaultMaxNewTokens = defaultMaxNewTokens;
        this.defaultSampling = defaultSampling;
    }

    /**
     * Load a model + tokenizer and build the generation pipeline.
     *
     * @param modelPath     .gguf/.ggml (imported via nd4j-ggml) or .sdz/.sdnb/.fb (SameDiff.load)
     * @param tokenizerPath optional tokenizer.json file or directory containing one; when null,
     *                      the model's parent directory is tried
     * @param optionsJson   optional JSON: {"maxNewTokens":128,"graphOptimizer":true,
     *                      "sampling":{"preset":"greedy"}} — see {@link #parseSampling(JsonNode)}
     */
    public static SdxLlmCore load(String modelPath, String tokenizerPath, String optionsJson) throws IOException {
        JsonNode opts = optionsJson == null || optionsJson.isEmpty()
                ? MAPPER.createObjectNode() : MAPPER.readTree(optionsJson);

        SameDiff decoder = loadDecoder(modelPath, opts);
        Tokenizer tokenizer = resolveTokenizer(modelPath, tokenizerPath);

        int maxNewTokens = opts.path("maxNewTokens").asInt(128);
        SamplingConfig sampling = parseSampling(opts.path("sampling"));
        boolean graphOptimizer = opts.path("graphOptimizer").asBoolean(true);

        GenerationPipelineConfig.GenerationPipelineConfigBuilder configBuilder =
                GenerationPipelineConfig.builder()
                        .decoder(decoder)
                        .tokenizer(tokenizer)
                        .samplingConfig(sampling)
                        .maxNewTokens(maxNewTokens)
                        .graphOptimizerEnabled(graphOptimizer)
                        .closeExpertStreamStoreOnClose(true);
        configureKvCache(configBuilder, opts);
        configurePrefixCache(configBuilder, modelPath, opts);
        configureSsdExpertOffloadPipeline(configBuilder, opts);
        GenerationPipelineConfig config = configBuilder.build();

        GenerationPipeline pipeline = GenerationPipeline.create(config);
        log.info("sdx-llm loaded model={} tokenizer={} maxNewTokens={}", modelPath,
                tokenizerPath == null ? "(model dir)" : tokenizerPath, maxNewTokens);
        return new SdxLlmCore(decoder, tokenizer, pipeline, maxNewTokens, sampling);
    }

    static void configureKvCache(
            GenerationPipelineConfig.GenerationPipelineConfigBuilder builder,
            JsonNode opts) {
        if (opts == null) {
            return;
        }
        int maxKv = 0;
        for (String key : new String[]{"maxKvCacheLength", "maxContextLength", "fixedContextCapacity"}) {
            JsonNode node = opts.path(key);
            if (node.isNumber() && node.asInt(0) > 0) {
                maxKv = node.asInt(0);
                break;
            }
        }
        if (maxKv > 0) {
            builder.maxKvCacheLength(maxKv);
        }
        int quantFormat = parseKvQuantFormat(opts.path("kvQuantFormat"));
        if (quantFormat > 0) {
            builder.kvCacheStrategy(KvCacheStrategy.QUANTIZED)
                    .kvQuantFormat(quantFormat);
        } else if (opts.path("kvCacheStrategy").isTextual()) {
            String rawStrategy = opts.path("kvCacheStrategy").asText("").trim().toUpperCase(Locale.ROOT);
            if (!rawStrategy.isEmpty()) {
                builder.kvCacheStrategy(KvCacheStrategy.valueOf(rawStrategy));
            }
        }
    }

    private static int parseKvQuantFormat(JsonNode node) {
        if (node == null || node.isMissingNode() || node.isNull()) return 0;
        if (node.isNumber()) {
            int val = node.asInt(0);
            if (val < 0 || val > 4) {
                throw new IllegalArgumentException("Unsupported kvQuantFormat: " + val + " (expected 0..4)");
            }
            return val;
        }
        if (node.isTextual()) {
            String text = node.asText("").trim().toUpperCase(Locale.ROOT);
            switch (text) {
                case "":
                case "NONE":
                case "OFF":
                    return 0;
                case "INT8":
                case "Q8":
                case "Q8_0":
                    return 1;
                case "FP8":
                case "FP8_E4M3":
                    return 2;
                case "FP8_E5M2":
                    return 3;
                case "INT4":
                case "Q4":
                case "Q4_0":
                    return 4;
                default:
                    throw new IllegalArgumentException("Unsupported kvQuantFormat: " + text);
            }
        }
        return 0;
    }

    static void configurePrefixCache(
            GenerationPipelineConfig.GenerationPipelineConfigBuilder builder,
            String modelPath,
            JsonNode opts) {
        JsonNode options = opts == null ? MAPPER.createObjectNode() : opts;
        boolean prefixCacheEnabled = options.path("prefixCacheEnabled").asBoolean(true);
        builder.prefixCacheEnabled(prefixCacheEnabled);
        if (!prefixCacheEnabled) {
            builder.prefixCacheDiskEnabled(false);
            return;
        }

        boolean diskEnabled = options.path("prefixCacheDiskEnabled").asBoolean(true);
        String diskDirText = null;
        if (options.path("prefixCacheDiskDir").isTextual()) {
            diskDirText = options.path("prefixCacheDiskDir").asText().trim();
        } else if (options.path("kvPrefixCacheDirectory").isTextual()) {
            diskDirText = options.path("kvPrefixCacheDirectory").asText().trim();
        }
        if (diskDirText != null && diskDirText.isEmpty()) {
            diskDirText = null;
        }
        builder.prefixCacheDiskEnabled(diskEnabled);
        if (diskEnabled) {
            if (diskDirText != null) {
                builder.prefixCacheDiskDir(java.nio.file.Path.of(diskDirText));
            }
            long defaultMaxBytes = diskDirText != null
                    ? SdxCompiledLlmCore.DEFAULT_MOBILE_KV_PREFIX_CACHE_MAX_BYTES
                    : 16L * 1024L * 1024L * 1024L;
            long maxBytes = Math.max(0L, options.path("prefixCacheDiskMaxBytes").asLong(defaultMaxBytes));
            int minTokens = Math.max(0, options.path("prefixCacheDiskMinTokens")
                    .asInt(SdxCompiledLlmCore.DEFAULT_MOBILE_KV_PREFIX_CACHE_MIN_TOKENS));
            builder.prefixCacheDiskMaxBytes(maxBytes);
            builder.prefixCacheDiskMinTokens(minTokens);

            String fingerprint = options.path("prefixCacheModelFingerprint").isTextual()
                    ? options.path("prefixCacheModelFingerprint").asText().trim()
                    : "";
            if (fingerprint.isEmpty() && modelPath != null && !modelPath.isBlank()) {
                File f = new File(modelPath).getAbsoluteFile();
                fingerprint = "file=" + f.getPath() + "|size=" + f.length() + "|mtime=" + f.lastModified();
            }
            if (!fingerprint.isEmpty()) {
                builder.prefixCacheModelFingerprint(fingerprint);
            }
        }
    }

    static void configureSsdExpertOffloadPipeline(
            GenerationPipelineConfig.GenerationPipelineConfigBuilder builder,
            JsonNode opts) {
        if (opts == null) {
            return;
        }
        JsonNode ssd = opts.path("ssdExpertOffload");
        if (ssd.isObject()) {
            if (ssd.has("widePrefillEnabled")) {
                builder.ssdWidePrefillEnabled(ssd.path("widePrefillEnabled").asBoolean(true));
            }
            if (ssd.path("widePrefillMaxChunkSize").isNumber()
                    && ssd.path("widePrefillMaxChunkSize").asInt(0) > 0) {
                builder.ssdWidePrefillMaxChunkSize(ssd.path("widePrefillMaxChunkSize").asInt());
            }
        }
    }

    static ConversionOptions buildGgufConversionOptions(JsonNode opts) {
        ConversionOptions options = ConversionOptions.forInference();
        if (opts == null || opts.isMissingNode() || opts.isNull()) {
            return options;
        }
        JsonNode ssd = opts.path("ssdExpertOffload");
        if (ssd.isMissingNode() || ssd.isNull()) {
            return options;
        }
        if (ssd.isBoolean()) {
            if (!ssd.asBoolean()) {
                options.setAutoSsdExpertOffload(false);
                options.setSsdExpertOffloadConfig(null);
                return options;
            }
            options.setAutoSsdExpertOffload(true);
            options.setSsdExpertOffloadConfig(NativeExpertStreamStore.Config.builder()
                    .tierMode(NativeExpertStreamStore.TierMode.AUTO)
                    .useIoUring(true)
                    .useODirect(true)
                    .apstKeepAlive(false)
                    .build());
            return options;
        }
        if (ssd.isTextual()) {
            String mode = ssd.asText("").trim().toLowerCase(Locale.ROOT);
            if ("off".equals(mode) || "false".equals(mode) || "disabled".equals(mode)) {
                options.setAutoSsdExpertOffload(false);
                options.setSsdExpertOffloadConfig(null);
                return options;
            }
            if ("auto".equals(mode)) {
                options.setAutoSsdExpertOffload(true);
                options.setSsdExpertOffloadConfig(null);
                return options;
            }
            if ("on".equals(mode) || "true".equals(mode) || "enabled".equals(mode)) {
                options.setAutoSsdExpertOffload(true);
                options.setSsdExpertOffloadConfig(NativeExpertStreamStore.Config.builder()
                        .tierMode(NativeExpertStreamStore.TierMode.AUTO)
                        .useIoUring(true)
                        .useODirect(true)
                        .apstKeepAlive(false)
                        .build());
                return options;
            }
            throw new IllegalArgumentException("Unsupported ssdExpertOffload mode: " + mode);
        }
        if (!ssd.isObject()) {
            return options;
        }
        boolean autoEnabled = ssd.path("auto").asBoolean(true);
        if (ssd.has("enabled") && !ssd.path("enabled").asBoolean(true)) {
            options.setAutoSsdExpertOffload(false);
            options.setSsdExpertOffloadConfig(null);
            return options;
        }
        boolean explicitConfig = ssd.path("enabled").asBoolean(false)
                || ssd.has("deviceCacheBytes") || ssd.has("hostCacheBytes")
                || ssd.has("tierMode") || ssd.has("mirrorDir")
                || ssd.has("histogramPath") || ssd.has("carEnabled");
        if (!explicitConfig) {
            options.setAutoSsdExpertOffload(autoEnabled);
            if (ssd.path("memoryFraction").isNumber()) {
                options.setAutoSsdExpertOffloadMemoryFraction(ssd.path("memoryFraction").asDouble(0.65));
            }
            return options;
        }

        NativeExpertStreamStore.Config.ConfigBuilder cb = NativeExpertStreamStore.Config.builder();
        if (ssd.path("tierMode").isTextual()) {
            String rawTier = ssd.path("tierMode").asText("").trim().toUpperCase(Locale.ROOT);
            if (!rawTier.isEmpty()) {
                cb.tierMode(NativeExpertStreamStore.TierMode.valueOf(rawTier));
            }
        }
        if (ssd.path("deviceCacheBytes").isNumber()) {
            cb.deviceCacheBytes(Math.max(0L, ssd.path("deviceCacheBytes").asLong()));
        }
        if (ssd.path("hostCacheBytes").isNumber()) {
            cb.hostCacheBytes(Math.max(0L, ssd.path("hostCacheBytes").asLong()));
        }
        if (ssd.path("memoryFloorBytes").isNumber()) {
            cb.memoryFloorBytes(Math.max(0L, ssd.path("memoryFloorBytes").asLong()));
        }
        if (ssd.has("useIoUring")) cb.useIoUring(ssd.path("useIoUring").asBoolean(true));
        if (ssd.has("useODirect")) cb.useODirect(ssd.path("useODirect").asBoolean(true));
        if (ssd.has("apstKeepAlive")) cb.apstKeepAlive(ssd.path("apstKeepAlive").asBoolean(false));
        if (ssd.path("mirrorDir").isTextual() && !ssd.path("mirrorDir").asText("").isBlank()) {
            cb.mirrorDir(java.nio.file.Path.of(ssd.path("mirrorDir").asText().trim()));
        }
        if (ssd.path("mirrorHeadPpm").isNumber()) cb.mirrorHeadPpm(ssd.path("mirrorHeadPpm").asInt());
        if (ssd.path("mirrorMinExperts").isNumber()) cb.mirrorMinExperts(ssd.path("mirrorMinExperts").asInt());
        if (ssd.path("histogramPath").isTextual() && !ssd.path("histogramPath").asText("").isBlank()) {
            cb.histogramPath(java.nio.file.Path.of(ssd.path("histogramPath").asText().trim()));
        }
        if (ssd.has("autoHistogram")) cb.autoHistogram(ssd.path("autoHistogram").asBoolean(false));
        if (ssd.path("autoHistogramFlushTokens").isNumber()) {
            cb.autoHistogramFlushTokens(ssd.path("autoHistogramFlushTokens").asInt());
        }
        if (ssd.has("carEnabled")) cb.carEnabled(ssd.path("carEnabled").asBoolean(false));
        if (ssd.path("carTau0").isNumber()) cb.carTau0((float) ssd.path("carTau0").asDouble());
        if (ssd.path("carTau").isNumber()) cb.carTau((float) ssd.path("carTau").asDouble());
        if (ssd.path("carMaxTokens").isNumber()) cb.carMaxTokens(ssd.path("carMaxTokens").asInt());
        if (ssd.path("deviceId").isNumber()) cb.deviceId(ssd.path("deviceId").asInt());

        options.setAutoSsdExpertOffload(autoEnabled);
        options.setSsdExpertOffloadConfig(cb.build());
        return options;
    }

    /** Load a decoder graph from GGUF (via nd4j-ggml) or a native SameDiff format. */
    public static SameDiff loadDecoder(String modelPath) throws IOException {
        return loadDecoder(modelPath, null);
    }

    /** Load a decoder graph from GGUF (via nd4j-ggml) or a native SameDiff format with optional JSON options. */
    public static SameDiff loadDecoder(String modelPath, JsonNode opts) throws IOException {
        File modelFile = new File(modelPath);
        if (!modelFile.exists()) {
            throw new IOException("Model file not found: " + modelPath);
        }
        String name = modelFile.getName().toLowerCase(Locale.ROOT);
        if (name.endsWith(".gguf") || name.endsWith(".ggml")) {
            try {
                ConversionOptions conversionOptions = buildGgufConversionOptions(opts);
                return GGMLModelImport.importModel(modelFile, conversionOptions);
            } catch (Exception e) {
                throw new IOException("GGUF import failed for " + modelPath, e);
            }
        }
        if (name.endsWith(".sdz") || name.endsWith(".sdnb") || name.endsWith(".fb")) {
            return SameDiff.load(modelFile, false);
        }
        throw new IOException("Unsupported model format: " + modelPath
                + " (expected .gguf, .ggml, .sdz, .sdnb or .fb)");
    }

    /**
     * Resolve the canonical Hugging Face tokenizer. GGUF metadata is never used to
     * synthesize tokenizer assets: tokenization must come from the model repository's
     * tokenizer.json so its normalizer, pre-tokenizer, decoder, and added tokens stay
     * consistent with the published model configuration.
     *
     * @param modelPath     path to the model file
     * @param tokenizerPath optional explicit tokenizer file or directory
     * @return a ready {@link Tokenizer}
     * @throws IOException if no canonical tokenizer source is found or construction fails
     */
    public static Tokenizer resolveTokenizer(String modelPath, String tokenizerPath) throws IOException {
        if (tokenizerPath != null && !tokenizerPath.isEmpty()) {
            File f = new File(tokenizerPath);
            if (!f.exists()) {
                throw new IOException("Tokenizer path not found: " + tokenizerPath);
            }
            return f.isDirectory() ? HuggingFaceTokenizer.fromDirectory(f) : HuggingFaceTokenizer.fromFile(f);
        }

        File parent = new File(modelPath).getAbsoluteFile().getParentFile();
        File tokenizerJson = new File(parent, "tokenizer.json");
        if (tokenizerJson.isFile()) {
            log.debug("sdx-llm: loading canonical Hugging Face tokenizer from {}", tokenizerJson);
            return HuggingFaceTokenizer.fromDirectory(parent);
        }

        throw new IOException("Canonical Hugging Face tokenizer.json is required for " + modelPath
                + ". Provide tokenizerPath or place the repository tokenizer.json beside the model; "
                + "GGUF metadata tokenizer reconstruction is disabled.");
    }

    /**
     * Sampling options: {"preset":"greedy|precise|default|creative"} or explicit fields
     * {"temperature":0.8,"topK":40,"topP":0.9,"repetitionPenalty":1.1,"seed":42}.
     * Explicit fields imply doSample=true unless "doSample" says otherwise.
     */
    public static SamplingConfig parseSampling(JsonNode node) {
        if (node == null || node.isMissingNode() || node.isNull()) {
            return SamplingConfig.greedy();
        }
        String preset = node.path("preset").asText("");
        switch (preset.toLowerCase(Locale.ROOT)) {
            case "greedy":
                return SamplingConfig.greedy();
            case "precise":
                return SamplingConfig.precise();
            case "default":
                return SamplingConfig.defaultConfig();
            case "creative":
                return SamplingConfig.creative();
            case "":
                break;
            default:
                throw new IllegalArgumentException("Unknown sampling preset: " + preset);
        }
        if (!node.fieldNames().hasNext()) {
            return SamplingConfig.greedy();
        }
        SamplingConfig.SamplingConfigBuilder b = SamplingConfig.builder();
        if (node.has("temperature")) b.temperature(node.get("temperature").asDouble());
        if (node.has("topK")) b.topK(node.get("topK").asInt());
        if (node.has("topP")) b.topP(node.get("topP").asDouble());
        if (node.has("repetitionPenalty")) b.repetitionPenalty(node.get("repetitionPenalty").asDouble());
        if (node.has("seed")) b.seed(node.get("seed").asLong());
        b.doSample(node.path("doSample").asBoolean(true));
        return b.build();
    }

    /**
     * Run generation. Per-call option JSON may override {"maxNewTokens":N,"sampling":{...}}.
     * The pipeline (and its compiled DSP plan / KV state) is reused across calls.
     */
    public GenerationResult generate(String prompt, String optionsJson) throws IOException {
        int maxNewTokens = defaultMaxNewTokens;
        SamplingConfig sampling = defaultSampling;
        if (optionsJson != null && !optionsJson.isEmpty()) {
            JsonNode opts = MAPPER.readTree(optionsJson);
            maxNewTokens = opts.path("maxNewTokens").asInt(maxNewTokens);
            if (opts.has("sampling")) {
                sampling = parseSampling(opts.get("sampling"));
            }
        }
        GenerationResult result = pipeline.generate(prompt, maxNewTokens, sampling);
        lastResult = result;
        return result;
    }

    @Override
    public String generateText(String prompt, String optionsJson) throws IOException {
        return generate(prompt, optionsJson).getText();
    }

    /**
     * Run one complete structured chat turn. The imported tokenizer owns prompt
     * rendering, output normalization, reasoning blocks, and tool-call syntax.
     */
    public String generateChat(String requestJson, String optionsJson) throws IOException {
        ChatTemplate.Request request = parseChatRequest(requestJson);
        int maxNewTokens = defaultMaxNewTokens;
        SamplingConfig sampling = defaultSampling;
        if (optionsJson != null && !optionsJson.isEmpty()) {
            JsonNode opts = MAPPER.readTree(optionsJson);
            maxNewTokens = opts.path("maxNewTokens").asInt(maxNewTokens);
            if (opts.has("sampling")) {
                sampling = parseSampling(opts.get("sampling"));
            }
        }
        ChatGenerationResult result = pipeline.generateChat(request, maxNewTokens, sampling);
        return chatResultJson(result);
    }

    /** Decode streamed/raw assistant output through the imported model protocol. */
    public String parseChatResult(String requestJson, String rawText) throws IOException {
        ChatGenerationResult result = pipeline.parseChatOutput(
                parseChatRequest(requestJson), rawText);
        return chatResultJson(result);
    }

    static ChatTemplate.Request parseChatRequest(String requestJson) throws IOException {
        if (requestJson == null || requestJson.isBlank()) {
            throw new IllegalArgumentException("chat request JSON must not be blank");
        }
        JsonNode root = MAPPER.readTree(requestJson);
        if (root == null || !root.isObject()) {
            throw new IllegalArgumentException("chat request must be a JSON object");
        }
        JsonNode messagesNode = root.get("messages");
        if (messagesNode == null || !messagesNode.isArray()) {
            throw new IllegalArgumentException("chat request messages must be an array");
        }

        List<ChatTemplate.Message> messages = new ArrayList<>();
        for (JsonNode messageNode : messagesNode) {
            if (!messageNode.isObject()) {
                throw new IllegalArgumentException("chat message must be an object");
            }
            String role = requiredText(messageNode, "role");
            String content = messageNode.hasNonNull("content")
                    ? messageNode.get("content").asText() : null;
            List<ChatTemplate.ToolCall> calls = parseToolCalls(messageNode.get("tool_calls"));
            String toolCallId = optionalText(messageNode, "tool_call_id");
            String toolName = optionalText(messageNode, "name");
            messages.add(new ChatTemplate.Message(
                    role, content, null, calls, toolCallId, toolName));
        }

        List<ChatTemplate.Tool> tools = new ArrayList<>();
        JsonNode toolsNode = root.get("tools");
        if (toolsNode != null && !toolsNode.isNull()) {
            if (!toolsNode.isArray()) {
                throw new IllegalArgumentException("chat request tools must be an array");
            }
            for (JsonNode toolNode : toolsNode) {
                JsonNode function = toolNode.has("function") ? toolNode.get("function") : toolNode;
                if (function == null || !function.isObject()) {
                    throw new IllegalArgumentException("chat tool must be an object");
                }
                String name = requiredText(function, "name");
                String description = optionalText(function, "description");
                Map<String, Object> parameters = function.has("parameters")
                        ? MAPPER.convertValue(function.get("parameters"), Map.class)
                        : Map.of();
                tools.add(ChatTemplate.Tool.function(name, description, parameters));
            }
        }

        ChatTemplate.Request.Builder builder = ChatTemplate.Request.builder()
                .messages(messages)
                .tools(tools)
                .addGenerationPrompt(root.path("add_generation_prompt").asBoolean(true))
                .toolChoice(parseEnum(root, "tool_choice", ChatTemplate.ToolChoice.class,
                        ChatTemplate.ToolChoice.AUTO));
        if (root.hasNonNull("tool_definition_format")) {
            builder.toolDefinitionFormat(parseEnum(
                    root, "tool_definition_format", ChatTemplate.ToolDefinitionFormat.class, null));
        }
        if (root.hasNonNull("tool_call_format")) {
            builder.toolCallFormat(parseEnum(
                    root, "tool_call_format", ChatTemplate.ToolCallFormat.class, null));
        }
        if (root.has("template_arguments") && root.get("template_arguments").isObject()) {
            builder.templateArguments(MAPPER.convertValue(
                    root.get("template_arguments"), Map.class));
        }
        return builder.build();
    }

    private static List<ChatTemplate.ToolCall> parseToolCalls(JsonNode node) {
        if (node == null || node.isNull()) {
            return List.of();
        }
        if (!node.isArray()) {
            throw new IllegalArgumentException("message tool_calls must be an array");
        }
        List<ChatTemplate.ToolCall> calls = new ArrayList<>();
        for (JsonNode callNode : node) {
            JsonNode function = callNode.has("function") ? callNode.get("function") : callNode;
            if (function == null || !function.isObject()) {
                throw new IllegalArgumentException("message tool call must be an object");
            }
            String name = requiredText(function, "name");
            JsonNode args = function.has("arguments")
                    ? function.get("arguments") : function.get("args");
            Map<String, Object> arguments;

            if (args == null || args.isNull()) {
                arguments = Map.of();
            } else if (args.isTextual()) {
                try {
                    JsonNode parsed = MAPPER.readTree(args.asText());
                    if (parsed == null || !parsed.isObject()) {
                        throw new IllegalArgumentException("tool call arguments must be a JSON object");
                    }
                    arguments = MAPPER.convertValue(parsed, Map.class);
                } catch (IOException e) {
                    throw new IllegalArgumentException("tool call arguments were not valid JSON", e);
                }
            } else if (args.isObject()) {
                arguments = MAPPER.convertValue(args, Map.class);
            } else {
                throw new IllegalArgumentException("tool call arguments must be an object");
            }
            calls.add(ChatTemplate.ToolCall.function(
                    optionalText(callNode, "id"), name, arguments));
        }
        return List.copyOf(calls);
    }

    static String chatResultJson(ChatGenerationResult result) {
        ObjectNode root = MAPPER.createObjectNode();
        root.put("rawText", result.getRawText());
        root.put("content", result.getContent());
        root.put("reasoningContent", result.getReasoningContent());
        ArrayNode outputBlocks = root.putArray("outputBlocks");
        for (ChatTemplate.OutputBlock block : result.getOutputBlocks()) {
            ObjectNode value = outputBlocks.addObject();
            value.put("type", block.getType());
            value.put("content", block.getContent());
        }
        ArrayNode calls = root.putArray("toolCalls");
        for (ChatTemplate.ToolCall call : result.getToolCalls()) {
            ObjectNode value = calls.addObject();
            if (call.getId() != null) value.put("id", call.getId());
            value.put("name", call.getName());
            value.set("arguments", MAPPER.valueToTree(call.getArguments()));
        }
        ArrayNode errors = root.putArray("protocolErrors");
        for (String error : result.getParseErrors()) {
            errors.add(error);
        }
        return root.toString();
    }

    private static String requiredText(JsonNode node, String field) {
        String value = optionalText(node, field);
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException(field + " must not be blank");
        }
        return value;
    }

    private static String optionalText(JsonNode node, String field) {
        JsonNode value = node == null ? null : node.get(field);
        return value == null || value.isNull() ? null : value.asText();
    }

    private static <E extends Enum<E>> E parseEnum(
            JsonNode root, String field, Class<E> type, E defaultValue) {
        JsonNode value = root.get(field);
        if (value == null || value.isNull() || value.asText().isBlank()) {
            return defaultValue;
        }
        return Enum.valueOf(type, value.asText().trim().toUpperCase(Locale.ROOT));
    }

    /**
     * Render either an ordered message array or a complete structured chat context
     * through the tokenizer/model-owned MiniJinja template engine.
     */
    public String renderChatPrompt(String messagesOrContextJson,
                                   boolean addGenerationPrompt) throws IOException {
        if (messagesOrContextJson == null || messagesOrContextJson.isBlank()) {
            throw new IllegalArgumentException("chat messages/context JSON must not be blank");
        }
        JsonNode input = MAPPER.readTree(messagesOrContextJson);
        ObjectNode context;
        if (input.isArray()) {
            context = MAPPER.createObjectNode();
            context.set("messages", input);
        } else if (input.isObject()) {
            context = ((ObjectNode) input).deepCopy();
        } else {
            throw new IllegalArgumentException("chat input must be a JSON message array or context object");
        }
        context.put("add_generation_prompt", addGenerationPrompt);
        return tokenizer.applyChatTemplateContext(context.toString());
    }

    public int[] tokenize(String text, boolean addSpecialTokens) {
        Encoding encoding = tokenizer.encode(text, addSpecialTokens);
        return encoding.getIds();
    }

    public String detokenize(int[] ids, boolean skipSpecialTokens) {
        return tokenizer.decode(ids, skipSpecialTokens);
    }

    public Tokenizer tokenizer() {
        return tokenizer;
    }

    public SameDiff decoder() {
        return decoder;
    }

    /** Stats of the most recent {@link #generate}, as a stable JSON document. */
    public String lastResultJson() {
        GenerationResult r = lastResult;
        ObjectNode node = MAPPER.createObjectNode();
        if (r == null) {
            node.put("hasResult", false);
            return node.toString();
        }
        node.put("hasResult", true);
        node.put("generatedTokens", r.getGeneratedTokenCount());
        node.put("promptTokens", r.getPromptTokenCount());
        node.put("totalTokens", r.getTotalTokenCount());
        node.put("generationTimeMs", r.getGenerationTimeMs());
        node.put("tokensPerSecond", r.getTokensPerSecond());
        node.put("firstTokenLatencyMs", r.getFirstTokenLatencyMs());
        node.put("finishReason", String.valueOf(r.getFinishReason()));
        appendExpertStreamStats(node, pipeline.getExpertStreamStats());
        return node.toString();
    }

    /** Model/tokenizer summary for the CLI `info` command and C ABI introspection. */
    public String infoJson() {
        ObjectNode node = MAPPER.createObjectNode();
        node.put("variables", decoder.variables().size());
        node.put("inputs", String.join(",", decoder.inputs()));
        node.put("outputs", String.join(",", decoder.outputs()));
        node.put("vocabSize", tokenizer.getVocabSize());
        node.put("bosTokenId", tokenizer.getBosTokenId());
        node.put("eosTokenId", tokenizer.getEosTokenId());
        node.put("hasChatTemplate", tokenizer.getChatTemplate() != null);
        appendExpertStreamStats(node, pipeline.getExpertStreamStats());
        return node.toString();
    }

    private static void appendExpertStreamStats(ObjectNode parent, NativeExpertStreamStore.Stats stats) {
        if (stats == null) {
            return;
        }
        ObjectNode s = parent.putObject("expertStreamStats");
        s.put("tierMode", stats.getEffectiveTierMode().name());
        s.put("ioBackend", stats.ioBackendName());
        s.put("totalDeviceSlots", stats.getTotalDeviceSlots());
        s.put("activeDeviceSlots", stats.getActiveDeviceSlots());
        s.put("devicePoolBytes", stats.getDevicePoolBytes());
        s.put("totalHostSlots", stats.getTotalHostSlots());
        s.put("activeHostSlots", stats.getActiveHostSlots());
        s.put("hostPoolBytes", stats.getHostPoolBytes());
        s.put("tier0Hits", stats.getTier0Hits());
        s.put("tier1HostHits", stats.getTier1HostHits());
        s.put("tier2SsdMisses", stats.getTier2SsdMisses());
        s.put("tier0HitRate", stats.tier0HitRate());
        s.put("ssdAvoidanceRate", stats.ssdAvoidanceRate());
        s.put("ssdBytesRead", stats.getSsdBytesRead());
        s.put("effectiveSsdBandwidthGiBPerSec", stats.effectiveSsdBandwidthGiBPerSec());
        s.put("overlapWaves", stats.getOverlapWaves());
        s.put("multiWaveSplits", stats.getMultiWaveSplits());
        s.put("mirrorRingReads", stats.getMirrorRingReads());
        s.put("carSubstitutions", stats.getCarSubstitutions());
    }

    @Override
    public void clearDiagnostics() {
        DspDiagnostics.clear();
    }

    @Override
    public void flushDiagnostics() {
        DspDiagnostics.flushJsonReport();
    }

    @Override
    public void close() {
        RuntimeException failure = null;
        try {
            pipeline.close();
        } catch (RuntimeException e) {
            failure = e;
        }
        try {
            // The pipeline receives a preloaded decoder and therefore does not own its
            // SameDiff cache. Model unload is the safe boundary for explicitly purging it.
            decoder.clearDynamicShapePlanCache();
        } catch (RuntimeException e) {
            if (failure == null) failure = e;
            else failure.addSuppressed(e);
        }
        try {
            decoder.close();
        } catch (RuntimeException e) {
            if (failure == null) failure = e;
            else failure.addSuppressed(e);
        }
        if (failure != null) throw failure;
    }
}
