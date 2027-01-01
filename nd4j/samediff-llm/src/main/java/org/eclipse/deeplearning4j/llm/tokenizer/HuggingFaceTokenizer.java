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

package org.eclipse.deeplearning4j.llm.tokenizer;

import lombok.Getter;
import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.llm.config.TokenizerConfig;
import org.eclipse.deeplearning4j.model.download.ModelDownloader;
import org.eclipse.deeplearning4j.tokenizers.NativeTokenizer;
import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;
import org.nd4j.shade.jackson.databind.node.ObjectNode;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.text.Normalizer;
import java.util.*;

/**
 * HuggingFace tokenizer implementation using native Rust JNI bindings.
 *
 * <p>This tokenizer uses the HuggingFace tokenizers Rust library (v0.21) via JNI,
 * providing high-performance tokenization that is fully compatible with
 * the original Python implementation. This includes proper support for:</p>
 * <ul>
 *   <li>Byte-level BPE (used by GPT-2, Qwen, SmolDocling, etc.)</li>
 *   <li>SentencePiece/Unigram models (used by LLaMA, T5, etc.)</li>
 *   <li>WordPiece (used by BERT)</li>
 *   <li>All special token handling and chat templates</li>
 * </ul>
 *
 * <p><strong>IMPORTANT:</strong> This tokenizer requires the native tokenizers library
 * (nd4j-tokenizers module). Add the appropriate platform-specific dependency:</p>
 * <pre>{@code
 * <dependency>
 *     <groupId>org.eclipse.deeplearning4j</groupId>
 *     <artifactId>tokenizers-native</artifactId>
 *     <classifier>${javacpp.platform}</classifier>
 * </dependency>
 * }</pre>
 *
 * <p>Example usage:</p>
 * <pre>{@code
 * // Load from tokenizer.json file
 * HuggingFaceTokenizer tokenizer = HuggingFaceTokenizer.fromFile("path/to/tokenizer.json");
 *
 * // Encode text
 * Encoding encoding = tokenizer.encode("Hello, world!", true);
 * System.out.println("Token IDs: " + Arrays.toString(encoding.getIds()));
 *
 * // Decode back to text
 * String decoded = tokenizer.decode(encoding.getIds(), true);
 * System.out.println("Decoded: " + decoded);
 *
 * // Clean up
 * tokenizer.close();
 * }</pre>
 *
 * @author Eclipse Deeplearning4j Contributors
 */
@Slf4j
public class HuggingFaceTokenizer implements Tokenizer {

    // Flag indicating if native bindings are available
    private static final boolean NATIVE_AVAILABLE;
    private static final String NATIVE_VERSION;
    private static final String NATIVE_LOAD_ERROR;
    private static final ObjectMapper JSON_MAPPER = new ObjectMapper();
    private static final String GENERATION_CONFIG_FILE = "generation_config.json";
    private static final String ABSENT_MARKER_SUFFIX = ".absent";

    static {
        boolean nativeAvailable = false;
        String nativeVersion = "not available";
        String loadError = null;
        try {
            // Load through the one JavaCPP facade used by every runtime.
            // This keeps UTF-8 BytePointer overload selection compile-time checked.
            nativeVersion = getNativeVersionInternal();
            nativeAvailable = true;
            log.info("Tokenizers native library loaded, version: {}", nativeVersion);
        } catch (NoClassDefFoundError e) {
            loadError = "Native tokenizers library class definition error: " + e.getMessage();
            log.error(loadError, e);
        } catch (UnsatisfiedLinkError e) {
            loadError = "Native tokenizers library failed to load: " + e.getMessage() +
                       ". Ensure the native library is available for your platform.";
            log.error(loadError, e);
        }
        NATIVE_AVAILABLE = nativeAvailable;
        NATIVE_VERSION = nativeVersion;
        NATIVE_LOAD_ERROR = loadError;
    }

    // The single model-owned JavaCPP facade used by desktop and mobile.
    private final NativeTokenizer impl;
    @Getter private TokenizerConfig config;
    private final String tokenizerConfigJson;
    private final Map<String, Integer> addedTokenIdsByContent;
    private final Map<Integer, String> addedTokensById;
    private final Set<Integer> addedSpecialTokenIds;
    private final boolean applyNfcNormalization;
    private int padTokenId = -1;
    private int bosTokenId = -1;
    private int eosTokenId = -1;
    private Set<Integer> generationStopTokenIds = Collections.emptySet();
    private int unkTokenId = -1;
    private volatile boolean closed = false;

    /**
     * Private constructor - use factory methods.
     */
    private HuggingFaceTokenizer(NativeTokenizer impl, TokenizerConfig config,
                                 String tokenizerConfigJson, String tokenizerJson) {
        this.impl = impl;
        this.config = config;
        this.tokenizerConfigJson = tokenizerConfigJson;
        this.addedTokenIdsByContent = parseAddedTokenIds(tokenizerJson);
        Map<Integer, String> byId = new LinkedHashMap<>();
        this.addedTokenIdsByContent.forEach((content, id) -> byId.put(id, content));
        this.addedTokensById = Collections.unmodifiableMap(byId);
        this.addedSpecialTokenIds = parseSpecialTokenIds(tokenizerJson);
        this.applyNfcNormalization = requiresNfcNormalization(config, tokenizerConfigJson, tokenizerJson);
        initializeSpecialTokens(config);
    }

    /**
     * Check if native tokenizer bindings are available.
     *
     * @return true if native bindings are loaded
     */
    public static boolean isNativeAvailable() {
        return NATIVE_AVAILABLE;
    }

    /**
     * Get the version of the native tokenizers library.
     *
     * @return version string, or "not available" if native not loaded
     */
    public static String getNativeVersion() {
        return NATIVE_VERSION;
    }

    /**
     * Ensure native library is available, throwing if not.
     */
    private static void requireNative() {
        if (!NATIVE_AVAILABLE) {
            throw new TokenizerException(
                "Native tokenizers library is required but not available. " +
                (NATIVE_LOAD_ERROR != null ? NATIVE_LOAD_ERROR :
                 "Add nd4j-tokenizers dependency with platform classifier to your project.")
            );
        }
    }

    private static String getNativeVersionInternal() {
        return NativeTokenizer.nativeVersion();
    }

    /**
     * Create a tokenizer from a tokenizer.json file.
     *
     * @param path path to the tokenizer.json file
     * @return the tokenizer instance
     * @throws TokenizerException if loading fails or native library not available
     */
    public static HuggingFaceTokenizer fromFile(String path) {
        return fromFile(new File(path));
    }

    /**
     * Create a tokenizer from a tokenizer.json file.
     *
     * <p>This method requires the native tokenizers library. The native library
     * provides full compatibility with HuggingFace tokenizers including byte-level
     * BPE support for models like Qwen, GPT-2, and SmolDocling.</p>
     *
     * @param file the tokenizer.json file
     * @return the tokenizer instance
     * @throws TokenizerException if loading fails or native library not available
     */
    public static HuggingFaceTokenizer fromFile(File file) {
        requireNative();

        if (!file.exists()) {
            throw new TokenizerException("Tokenizer file not found: " + file.getAbsolutePath());
        }

        TokenizerConfig config = null;
        String tokenizerConfigJson = null;
        File parentDir = file.getParentFile();
        if (parentDir != null) {
            tokenizerConfigJson = loadTokenizerConfigJson(parentDir);
            if (tokenizerConfigJson != null) {
                try {
                    config = TokenizerConfig.fromJson(tokenizerConfigJson);
                } catch (Exception e) {
                    throw new TokenizerException("Invalid tokenizer_config.json: " + e.getMessage(), e);
                }
            }
        }

        String tokenizerJson;
        try {
            tokenizerJson = Files.readString(file.toPath());
        } catch (Exception e) {
            throw new TokenizerException("Could not load tokenizer.json: " + e.getMessage(), e);
        }
        NativeTokenizer impl = NativeTokenizer.fromFile(file.getAbsolutePath());
        log.debug("Created native tokenizer from: {}", file.getAbsolutePath());

        HuggingFaceTokenizer tokenizer = new HuggingFaceTokenizer(impl, config, tokenizerConfigJson, tokenizerJson);
        try {
            Set<Integer> stopIds = new LinkedHashSet<>();
            File generationFile = new File(parentDir, GENERATION_CONFIG_FILE);
            if (generationFile.isFile()) {
                JsonNode root = JSON_MAPPER.readTree(Files.readString(generationFile.toPath()));
                // Model-owned generation metadata fills missing roles only. It does not
                // infer roles from token spellings or change the post-processor's BOS policy.
                if (tokenizer.bosTokenId < 0) {
                    tokenizer.bosTokenId = tokenizer.generationTokenId(root, "bos_token_id");
                }
                if (tokenizer.padTokenId < 0) {
                    tokenizer.padTokenId = tokenizer.generationTokenId(root, "pad_token_id");
                }
                JsonNode eos = root.get("eos_token_id");
                if (eos != null && !eos.isNull()) {
                    Iterable<JsonNode> entries = eos.isArray() ? eos : Collections.singletonList(eos);
                    for (JsonNode entry : entries) {
                        if (!entry.isIntegralNumber() || !entry.canConvertToInt() || entry.intValue() < 0
                                || tokenizer.getToken(entry.intValue()) == null) {
                            throw new IllegalArgumentException("Invalid generation EOS token ID: " + entry);
                        }
                        stopIds.add(entry.intValue());
                    }
                }
            }
            if (parentDir != null) {
                addModelConfigEosTokenIds(new File(parentDir, "config.json"), tokenizer, stopIds);
            }
            if (tokenizerConfigJson != null && !tokenizerConfigJson.isBlank()) {
                addTokenizerConfigEotTokenId(tokenizerConfigJson, tokenizer, stopIds);
            }
            tokenizer.generationStopTokenIds = Collections.unmodifiableSet(stopIds);
            return tokenizer;
        } catch (Exception e) {
            tokenizer.close();
            throw new TokenizerException("Could not load generation_config.json: " + e.getMessage(), e);
        }
    }

    private static void addModelConfigEosTokenIds(
            File configFile, HuggingFaceTokenizer tokenizer, Set<Integer> target) {
        if (configFile == null || !configFile.isFile()) {
            return;
        }
        try {
            JsonNode root = JSON_MAPPER.readTree(Files.readString(configFile.toPath()));
            collectValidEosNodeIds(root.get("eos_token_id"), tokenizer, target);
            JsonNode textCfg = root.get("text_config");
            if (textCfg != null && textCfg.isObject()) {
                collectValidEosNodeIds(textCfg.get("eos_token_id"), tokenizer, target);
            }
        } catch (Exception ignored) {
            // Optional model config metadata; ignore malformed/non-HF configs.
        }
    }

    private static void collectValidEosNodeIds(
            JsonNode eos, HuggingFaceTokenizer tokenizer, Set<Integer> target) {
        if (eos == null || eos.isNull()) {
            return;
        }
        Iterable<JsonNode> entries = eos.isArray() ? eos : Collections.singletonList(eos);
        for (JsonNode entry : entries) {
            if (entry != null && entry.isIntegralNumber() && entry.canConvertToInt()) {
                int id = entry.intValue();
                if (id >= 0 && tokenizer.getToken(id) != null) {
                    target.add(id);
                }
            }
        }
    }

    private static void addTokenizerConfigEotTokenId(
            String tokenizerConfigJson, HuggingFaceTokenizer tokenizer, Set<Integer> target) {
        try {
            JsonNode root = JSON_MAPPER.readTree(tokenizerConfigJson);
            JsonNode eot = root.get("eot_token");
            if (eot == null || eot.isNull()) {
                return;
            }
            String tokenText = eot.isTextual() ? eot.asText() : eot.path("content").asText(null);
            if (tokenText != null && !tokenText.isEmpty()) {
                Integer id = tokenizer.getTokenId(tokenText);
                if (id != null && id >= 0) {
                    target.add(id);
                }
            }
        } catch (Exception ignored) {
            // Optional eot_token metadata; ignore if absent or unstructured.
        }
    }

    private int generationTokenId(JsonNode root, String role) {
        JsonNode value = root.get(role);
        if (value == null || value.isNull()) return -1;
        if (!value.isIntegralNumber() || !value.canConvertToInt() || value.intValue() < 0) {
            throw new IllegalArgumentException("Invalid generation " + role + ": " + value);
        }
        int id = value.intValue();
        String token = getToken(id);
        if (token == null || !Objects.equals(getTokenId(token), id)) {
            throw new IllegalArgumentException("Generation " + role + " does not resolve in vocabulary: " + id);
        }
        return id;
    }

    @Override
    public Set<Integer> getGenerationStopTokenIds() {
        Set<Integer> ids = new LinkedHashSet<>(Tokenizer.super.getGenerationStopTokenIds());
        ids.addAll(generationStopTokenIds);
        return Collections.unmodifiableSet(ids);
    }

    private static String loadTokenizerConfigJson(File parentDir) {
        File configFile = new File(parentDir, "tokenizer_config.json");
        if (!configFile.exists()) {
            return null;
        }
        try {
            String raw = Files.readString(configFile.toPath());
            File jinjaFile = new File(parentDir, "chat_template.jinja");
            if (jinjaFile.isFile()) {
                JsonNode parsed = JSON_MAPPER.readTree(raw);
                if (parsed instanceof ObjectNode) {
                    ObjectNode obj = (ObjectNode) parsed;
                    JsonNode existing = obj.get("chat_template");
                    if (existing == null || existing.isNull() || existing.asText("").isBlank()) {
                        String jinja = Files.readString(jinjaFile.toPath());
                        if (jinja != null && !jinja.isBlank()) {
                            obj.put("chat_template", jinja);
                            return JSON_MAPPER.writeValueAsString(obj);
                        }
                    }
                }
            }
            return raw;
        } catch (Exception e) {
            throw new TokenizerException("Could not load tokenizer_config.json: " + e.getMessage(), e);
        }
    }

    /**
     * Parse all added tokens that tokenizer.json marks as special. This is the
     * tokenizer-owned protocol vocabulary; it must not be inferred from model
     * names or hard-coded token strings in generation code.
     */
    static Set<Integer> parseSpecialTokenIds(String tokenizerJson) {
        if (tokenizerJson == null || tokenizerJson.isBlank()) {
            return Collections.emptySet();
        }
        try {
            JsonNode addedTokens = JSON_MAPPER.readTree(tokenizerJson).path("added_tokens");
            if (!addedTokens.isArray()) {
                return Collections.emptySet();
            }
            Set<Integer> ids = new LinkedHashSet<>();
            for (JsonNode token : addedTokens) {
                JsonNode id = token.get("id");
                if (token.path("special").asBoolean(false)
                        && id != null && id.canConvertToInt() && id.asInt() >= 0) {
                    ids.add(id.asInt());
                }
            }
            return Collections.unmodifiableSet(ids);
        } catch (Exception e) {
            throw new TokenizerException("Invalid tokenizer.json special-token metadata: "
                    + e.getMessage(), e);
        }
    }

    /** Retain every tokenizer-declared added token, including decodable protocol delimiters. */
    static Map<String, Integer> parseAddedTokenIds(String tokenizerJson) {
        if (tokenizerJson == null || tokenizerJson.isBlank()) {
            return Collections.emptyMap();
        }
        try {
            JsonNode addedTokens = JSON_MAPPER.readTree(tokenizerJson).path("added_tokens");
            if (!addedTokens.isArray()) {
                return Collections.emptyMap();
            }
            Map<String, Integer> byContent = new LinkedHashMap<>();
            Map<Integer, String> byId = new LinkedHashMap<>();
            for (JsonNode token : addedTokens) {
                JsonNode idNode = token.get("id");
                JsonNode contentNode = token.get("content");
                if (idNode == null || !idNode.canConvertToInt() || idNode.asInt() < 0
                        || contentNode == null || !contentNode.isTextual()) {
                    continue;
                }
                int id = idNode.asInt();
                String content = contentNode.asText();
                Integer priorId = byContent.putIfAbsent(content, id);
                String priorContent = byId.putIfAbsent(id, content);
                if ((priorId != null && priorId != id)
                        || (priorContent != null && !priorContent.equals(content))) {
                    throw new TokenizerException(
                            "Conflicting tokenizer.json added-token metadata for id=" + id
                                    + " content=" + content);
                }
            }
            return Collections.unmodifiableMap(byContent);
        } catch (TokenizerException e) {
            throw e;
        } catch (Exception e) {
            throw new TokenizerException("Invalid tokenizer.json added-token metadata: "
                    + e.getMessage(), e);
        }
    }


    /**
     * Create a tokenizer from a JSON string.
     *
     * <p>This method requires the native tokenizers library.</p>
     *
     * @param json the tokenizer JSON configuration
     * @return the tokenizer instance
     * @throws TokenizerException if parsing fails or native library not available
     */
    public static HuggingFaceTokenizer fromJson(String json) {
        requireNative();

        NativeTokenizer impl = NativeTokenizer.fromJson(json);
        log.debug("Created native tokenizer from JSON");

        return new HuggingFaceTokenizer(impl, null, null, json);
    }

    /**
     * Create a tokenizer from the canonical Hugging Face tokenizer.json and its
     * complete model-owned tokenizer_config.json. Callers that need chat behavior
     * must supply both files from the same model revision; this overload does not
     * synthesize tokenizer metadata.
     */
    public static HuggingFaceTokenizer fromJson(String tokenizerJson,
                                                String tokenizerConfigJson) {
        requireNative();
        TokenizerConfig config = null;
        if (tokenizerConfigJson != null && !tokenizerConfigJson.isBlank()) {
            try {
                config = TokenizerConfig.fromJson(tokenizerConfigJson);
            } catch (Exception e) {
                throw new TokenizerException("Invalid tokenizer_config.json: " + e.getMessage(), e);
            }
        }
        NativeTokenizer impl = NativeTokenizer.fromJson(tokenizerJson);
        log.debug("Created native tokenizer from JSON with model chat configuration");
        return new HuggingFaceTokenizer(impl, config, tokenizerConfigJson, tokenizerJson);
    }

    /**
     * Create a tokenizer from a model directory containing tokenizer.json.
     *
     * <p>This method requires the native tokenizers library.</p>
     *
     * @param modelDir the model directory
     * @return the tokenizer instance
     * @throws TokenizerException if loading fails or native library not available
     */
    public static HuggingFaceTokenizer fromDirectory(File modelDir) {
        File tokenizerFile = new File(modelDir, "tokenizer.json");
        if (!tokenizerFile.exists()) {
            throw new TokenizerException("tokenizer.json not found in: " + modelDir.getAbsolutePath());
        }
        return fromFile(tokenizerFile);
    }

    /**
     * Create a tokenizer from a model directory path.
     *
     * @param modelDirPath the model directory path
     * @return the tokenizer instance
     * @throws TokenizerException if loading fails or native library not available
     */
    public static HuggingFaceTokenizer fromDirectory(String modelDirPath) {
        return fromDirectory(new File(modelDirPath));
    }

    /**
     * Download and load a tokenizer from a Hugging Face model repository.
     * Files are cached under {@code cacheRoot/repositoryId} and reused on later calls.
     */
    public static HuggingFaceTokenizer fromPretrained(String repositoryId, File cacheRoot) {
        if (repositoryId == null || !repositoryId.matches("[A-Za-z0-9._-]+/[A-Za-z0-9._-]+")) {
            throw new TokenizerException("Invalid Hugging Face repository id: " + repositoryId);
        }
        if (cacheRoot == null) {
            throw new TokenizerException("Tokenizer cache root is required");
        }
        File repositoryCache = new File(cacheRoot, repositoryId);
        String baseUrl = "https://huggingface.co/" + repositoryId + "/resolve/main/";
        try {
            ModelDownloader.download(baseUrl + "tokenizer.json", "tokenizer.json", repositoryCache);
            // Hugging Face's tokenizer_config.json is part of the tokenizer contract for
            // chat models. Do not silently continue without it: the permissive path can
            // instantiate a tokenizer that encodes bytes but cannot honor the model's
            // special-token/chat-template configuration.
            ModelDownloader.download(baseUrl + "tokenizer_config.json", "tokenizer_config.json", repositoryCache);
            downloadOptionalRepositoryFile(baseUrl, GENERATION_CONFIG_FILE, repositoryCache);
            return fromDirectory(repositoryCache);
        } catch (IOException e) {
            throw new TokenizerException("Failed to download the complete Hugging Face tokenizer from "
                    + repositoryId + " (tokenizer.json and tokenizer_config.json are required; "
                    + GENERATION_CONFIG_FILE + " is required when the repository publishes it)", e);
        }
    }

    /**
     * generation_config.json is optional in the Hugging Face layout, but when published it owns the
     * BOS/PAD fill-ins and the complete terminal set (Gemma 4: {1, 106, 50}); skipping it silently
     * drops stop tokens. Only a definitive Hub 404 records absence; authorization, network and
     * integrity failures propagate. The marker keeps the cached repository loadable offline,
     * mirroring the Hub client's .no_exist entries.
     */
    private static void downloadOptionalRepositoryFile(String baseUrl, String fileName, File repositoryCache)
            throws IOException {
        File absent = new File(repositoryCache, fileName + ABSENT_MARKER_SUFFIX);
        if (absent.isFile()) {
            return;
        }
        try {
            ModelDownloader.download(baseUrl + fileName, fileName, repositoryCache);
        } catch (ModelDownloader.RemoteFileNotFoundException notPublished) {
            Files.createDirectories(repositoryCache.toPath());
            Files.write(absent.toPath(), new byte[0]);
            log.info("{} is not published at {}; recorded {}", fileName, baseUrl, absent.getName());
        }
    }

    /** Load a repository tokenizer from the standard DL4J user cache. */
    public static HuggingFaceTokenizer fromPretrained(String repositoryId) {
        return fromPretrained(repositoryId,
                new File(System.getProperty("user.home"), ".cache/dl4j/tokenizers"));
    }

    @Override
    public Encoding encode(String text, boolean addSpecialTokens) {
        checkNotClosed();
        String normalized = normalizeInputForEncoding(text, applyNfcNormalization);
        NativeTokenizer.EncodedText encoded = impl.encodeWithTokens(normalized, addSpecialTokens);
        int[] attentionMask = new int[encoded.ids().length];
        Arrays.fill(attentionMask, 1);
        return Encoding.builder()
                .ids(encoded.ids())
                .tokens(encoded.tokens())
                .attentionMask(attentionMask)
                .build();
    }

    /**
     * Encodes directly to the unsigned int64 token representation consumed by
     * SDX, through the same model-owned tokenizer used by desktop callers.
     */
    public long[] encodeLong(String text, boolean addSpecialTokens) {
        checkNotClosed();
        String normalized = normalizeInputForEncoding(text, applyNfcNormalization);
        return impl.encodeLong(normalized, addSpecialTokens);
    }

    @Override
    public List<Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens) {
        checkNotClosed();
        List<Encoding> results = new ArrayList<>(texts.size());
        for (String text : texts) {
            results.add(encode(text, addSpecialTokens));
        }
        return results;
    }

    @Override
    public String decode(int[] ids, boolean skipSpecialTokens) {
        checkNotClosed();
        return impl.decode(ids, skipSpecialTokens);
    }

    /** Decode SDX int64 token IDs through this same tokenizer handle. */
    public String decode(long[] ids, boolean skipSpecialTokens) {
        checkNotClosed();
        return impl.decode(ids, skipSpecialTokens);
    }

    /** Creates a stateful decoder owned by this tokenizer implementation. */
    public DecodeStream newDecodeStream(boolean skipSpecialTokens) {
        checkNotClosed();
        return new DecodeStream(impl.newDecodeStream(skipSpecialTokens));
    }

    @Override
    public List<String> decodeBatch(List<int[]> idsBatch, boolean skipSpecialTokens) {
        checkNotClosed();
        List<String> results = new ArrayList<>(idsBatch.size());
        for (int[] ids : idsBatch) {
            results.add(impl.decode(ids, skipSpecialTokens));
        }
        return results;
    }

    @Override
    public int getVocabSize() {
        checkNotClosed();
        long size = impl.vocabSize();
        if (size < 0 || size > Integer.MAX_VALUE) {
            throw new TokenizerException("Native tokenizer returned an invalid vocabulary size: " + size);
        }
        return (int) size;
    }

    @Override
    public Integer getTokenId(String token) {
        checkNotClosed();
        Integer addedId = addedTokenIdsByContent.get(token);
        if (addedId != null) {
            return addedId;
        }
        int nativeId = impl.tokenToId(token);
        return nativeId < 0 ? null : nativeId;
    }

    @Override
    public String getToken(int id) {
        checkNotClosed();
        String addedToken = addedTokensById.get(id);
        if (addedToken != null) {
            return addedToken;
        }
        return impl.idToToken(id);
    }

    @Override
    public Map<String, Integer> getVocab() {
        checkNotClosed();
        if (addedTokenIdsByContent.isEmpty()) {
            throw new UnsupportedOperationException(
                    "The generated tokenizer binding does not expose vocabulary enumeration");
        }
        return addedTokenIdsByContent;
    }

    @Override
    public Map<String, Integer> getAddedTokens() {
        return addedTokenIdsByContent;
    }

    @Override
    public int getPadTokenId() {
        return padTokenId;
    }

    @Override
    public int getBosTokenId() {
        return bosTokenId;
    }

    @Override
    public int getEosTokenId() {
        return eosTokenId;
    }

    @Override
    public int getUnkTokenId() {
        return unkTokenId;
    }

    @Override
    public Set<Integer> getSpecialTokenIds() {
        Set<Integer> ids = new LinkedHashSet<>(addedSpecialTokenIds);
        ids.addAll(Tokenizer.super.getSpecialTokenIds());
        return Collections.unmodifiableSet(ids);
    }

    @Override
    public boolean isValid() {
        return !closed && impl.isValid();
    }

    /**
     * Check if this tokenizer is using native bindings.
     *
     * @return always true, as this implementation requires native bindings
     */
    public boolean isUsingNative() {
        return true;
    }

    @Override
    public String getChatTemplate() {
        return config != null ? config.getChatTemplate() : null;
    }

    @Override
    public Boolean getConfiguredAddBosToken() {
        return config != null ? config.getAddBosToken() : null;
    }

    @Override
    public String applyChatTemplate(List<ChatTemplate.Message> messages,
                                    boolean addGenerationPrompt) {
        return applyChatTemplate(ChatTemplate.Request.builder()
                .messages(messages)
                .addGenerationPrompt(addGenerationPrompt)
                .build(), null);
    }

    @Override
    public String applyChatTemplate(ChatTemplate.Request request,
                                    String chatTemplateOverride) {
        checkNotClosed();
        String renderConfig = tokenizerConfigJson;
        if (chatTemplateOverride != null && !chatTemplateOverride.isBlank()) {
            renderConfig = tokenizerConfigWithChatTemplate(chatTemplateOverride);
        } else if (renderConfig == null || renderConfig.isBlank()
                || config == null || !config.hasChatTemplate()) {
            throw new IllegalStateException(
                    "Tokenizer import does not provide tokenizer_config.json with a chat_template");
        }
        return impl.applyChatTemplateContext(
                renderConfig, ChatTemplate.requestContextJson(request));
    }

    private String tokenizerConfigWithChatTemplate(String chatTemplate) {
        try {
            JsonNode parsed = tokenizerConfigJson == null || tokenizerConfigJson.isBlank()
                    ? JSON_MAPPER.createObjectNode()
                    : JSON_MAPPER.readTree(tokenizerConfigJson);
            if (!(parsed instanceof ObjectNode)) {
                throw new TokenizerException("tokenizer_config.json must contain a JSON object");
            }
            ((ObjectNode) parsed).put("chat_template", chatTemplate);
            return JSON_MAPPER.writeValueAsString(parsed);
        } catch (TokenizerException e) {
            throw e;
        } catch (Exception e) {
            throw new TokenizerException(
                    "Could not apply imported model chat template: " + e.getMessage(), e);
        }
    }

    @Override
    public String applyChatTemplateContext(String contextJson) {
        checkNotClosed();
        if (tokenizerConfigJson == null || tokenizerConfigJson.isBlank()
                || config == null || !config.hasChatTemplate()) {
            throw new IllegalStateException(
                    "Tokenizer import does not provide tokenizer_config.json with a chat_template");
        }
        return impl.applyChatTemplateContext(tokenizerConfigJson, contextJson);
    }

    @Override
    public String getBosToken() {
        String token = config != null ? config.getBosToken() : null;
        return token != null ? token : Tokenizer.super.getBosToken();
    }

    @Override
    public String getEosToken() {
        String token = config != null ? config.getEosToken() : null;
        return token != null ? token : Tokenizer.super.getEosToken();
    }

    private void initializeSpecialTokens(TokenizerConfig tokenizerConfig) {
        if (tokenizerConfig == null) {
            return;
        }
        bosTokenId = resolveSpecialToken(tokenizerConfig.getBosToken());
        int candidateEos = resolveSpecialToken(tokenizerConfig.getEosToken());
        eosTokenId = isControlEogToken(tokenizerConfig.getEosToken(), candidateEos, addedSpecialTokenIds)
                ? candidateEos : -1;
        padTokenId = resolveSpecialToken(tokenizerConfig.getPadToken());
        unkTokenId = resolveSpecialToken(tokenizerConfig.getUnkToken());
    }

    /**
     * Port of llama.cpp PR #36296: treat literal {@code "</s>"} as an end-of-generation token only
     * when it is declared as a special/control token in {@code added_tokens} (when special-token
     * metadata is present). Prevents premature stop on HTML {@code </s>} in Gemma-3 / Qwen models.
     */
    public static boolean isControlEogToken(String tokenText, int tokenId, Set<Integer> specialTokenIds) {
        if (tokenId < 0) {
            return false;
        }
        if ("</s>".equals(tokenText) && specialTokenIds != null && !specialTokenIds.isEmpty()) {
            return specialTokenIds.contains(tokenId);
        }
        return true;
    }

    /**
     * Port of llama.cpp PR #36256: detect EXAONE 4.5 / K-EXAONE / Raon-1 BPE tokenizers that
     * require Unicode NFC normalization on decomposed text (e.g. macOS Hangul) when
     * {@code tokenizer.json} does not already configure a native NFC normalizer.
     */
    public static boolean requiresNfcNormalization(TokenizerConfig config,
                                                   String tokenizerConfigJson,
                                                   String tokenizerJson) {
        if (tokenizerJson != null && !tokenizerJson.isBlank()) {
            try {
                JsonNode normalizer = JSON_MAPPER.readTree(tokenizerJson).path("normalizer");
                if (!normalizer.isMissingNode() && !normalizer.isNull()
                        && normalizer.toString().contains("\"NFC\"")) {
                    return false;
                }
            } catch (Exception ignored) {
                // Fall through to metadata heuristic.
            }
        }
        StringBuilder probe = new StringBuilder();
        if (config != null && config.getTokenizerClass() != null) {
            probe.append(config.getTokenizerClass()).append(' ');
        }
        if (tokenizerConfigJson != null) {
            probe.append(tokenizerConfigJson);
        }
        String lower = probe.toString().toLowerCase(Locale.ROOT);
        return lower.contains("k-exaone")
                || lower.contains("exaone-4.5")
                || lower.contains("exaone_4_5")
                || lower.contains("exaone-moe")
                || lower.contains("exaone_moe")
                || lower.contains("raon-1")
                || lower.contains("normalizer.nfc");
    }

    /**
     * Applies Unicode NFC normalization before BPE encoding when {@code applyNfc} is true.
     */
    public static String normalizeInputForEncoding(String text, boolean applyNfc) {
        if (!applyNfc || text == null || text.isEmpty()) {
            return text;
        }
        return Normalizer.isNormalized(text, Normalizer.Form.NFC)
                ? text : Normalizer.normalize(text, Normalizer.Form.NFC);
    }

    private int resolveSpecialToken(String token) {
        if (token == null || token.isEmpty()) {
            return -1;
        }
        Integer tokenId = getTokenId(token);
        return tokenId == null ? -1 : tokenId;
    }

    /** Public streaming decoder that retains the same native tokenizer state. */
    public static final class DecodeStream implements AutoCloseable {
        private final NativeTokenizer.DecodeStream delegate;

        private DecodeStream(NativeTokenizer.DecodeStream delegate) {
            this.delegate = delegate;
        }

        public String step(long tokenId) {
            return delegate.step(tokenId);
        }

        @Override
        public void close() {
            delegate.close();
        }
    }

    @Override
    public void close() {
        if (!closed) {
            impl.close();
            closed = true;
        }
    }

    private void checkNotClosed() {
        if (closed) {
            throw new IllegalStateException("Tokenizer has been closed");
        }
    }

}
