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

import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Interface for text tokenizers used in LLM applications.
 *
 * This interface provides methods for encoding text into token IDs,
 * decoding token IDs back to text, and accessing vocabulary information.
 * Implementations may use HuggingFace tokenizers, SentencePiece, or other
 * tokenization backends.
 *
 * <p>Example usage:</p>
 * <pre>{@code
 * Tokenizer tokenizer = HuggingFaceTokenizer.fromFile("tokenizer.json");
 *
 * // Encode text
 * Encoding encoding = tokenizer.encode("Hello, world!", true);
 * int[] ids = encoding.getIds();
 *
 * // Decode back to text
 * String text = tokenizer.decode(ids, true);
 * }</pre>
 *
 * @author Eclipse Deeplearning4j Contributors
 */
public interface Tokenizer extends AutoCloseable {

    /**
     * Encode text into tokens.
     *
     * @param text the input text to encode
     * @param addSpecialTokens whether to add special tokens (e.g., [CLS], [SEP])
     * @return the encoding result containing token IDs and metadata
     */
    Encoding encode(String text, boolean addSpecialTokens);

    /**
     * Encode text with default special token handling (adds special tokens).
     *
     * @param text the input text to encode
     * @return the encoding result
     */
    default Encoding encode(String text) {
        return encode(text, true);
    }

    /**
     * Encode a raw user prompt for generation, applying the configured chat template when available.
     * Pre-rendered chat text must be passed explicitly to {@link #encode(String, boolean)} with
     * special-token insertion disabled; this method never guesses protocol state from prompt text.
     *
     * @param prompt raw user prompt
     * @return encoded prompt
     */
    default Encoding encodePrompt(String prompt) {
        return encodePrompt(prompt, null);
    }

    /**
     * Encode a raw user prompt for generation with an optional chat-template override.
     *
     * @param prompt raw user prompt
     * @param chatTemplateOverride template to use instead of the tokenizer configuration, or null
     * @return encoded prompt
     */
    default Encoding encodePrompt(String prompt, String chatTemplateOverride) {
        return encodePrompt(prompt, chatTemplateOverride, null, null, -1);
    }

    /**
     * Encode a raw user prompt for generation, with full control over chat-template
     * arguments and the BOS decision.
     *
     * <p>The BOS decision is resolved via {@link #resolveAddBos(Boolean)}: an explicit
     * {@code metadataAddBos} wins, then the tokenizer's own configured
     * {@code add_bos_token} (e.g. {@code tokenizer_config.json}), then the post-processor
     * probe {@link #addsLeadingBos()}. The BOS id itself prefers the tokenizer's own
     * {@link #getBosTokenId()}; when the tokenizer does not declare one, {@code metadataBosId}
     * is used instead so container-format metadata (e.g. GGUF) is not silently discarded.</p>
     *
     * @param prompt raw user prompt
     * @param chatTemplateOverride template to use instead of the tokenizer configuration, or null
     * @param templateArgs extra chat-template render arguments (e.g. {@code bos_token}/
     *        {@code eos_token} overrides sourced from container metadata), or null
     * @param metadataAddBos explicit {@code add_bos_token} declaration from model/container
     *        metadata, or null when the metadata does not declare it
     * @param metadataBosId fallback BOS token id to use when the tokenizer itself has none
     * @return encoded prompt, with exactly one leading BOS when the resolved decision calls for it
     */
    default Encoding encodePrompt(
            String prompt,
            String chatTemplateOverride,
            Map<String, Object> templateArgs,
            Boolean metadataAddBos,
            int metadataBosId) {
        String template = chatTemplateOverride == null || chatTemplateOverride.isBlank()
                ? getChatTemplate()
                : chatTemplateOverride;
        boolean addBos = resolveAddBos(metadataAddBos);
        int bosId = getBosTokenId() >= 0 ? getBosTokenId() : metadataBosId;
        if (template != null && !template.isBlank()) {
            ChatTemplate.Request.Builder requestBuilder = ChatTemplate.Request.builder()
                    .messages(Collections.singletonList(ChatTemplate.Message.user(prompt)))
                    .addGenerationPrompt(true);
            if (templateArgs != null && !templateArgs.isEmpty()) {
                requestBuilder.templateArguments(templateArgs);
            }
            String formatted = applyChatTemplate(requestBuilder.build(), chatTemplateOverride);
            return ensureLeadingBos(encode(formatted, false), bosId, addBos);
        }
        return ensureLeadingBos(encode(prompt, true), bosId, addBos);
    }

    /**
     * Whether this tokenizer's own post-processor emits a leading BOS token when encoding
     * with special tokens (e.g. LFM2/Llama-family single-sequence templates do; Qwen's does not).
     * Determined empirically from a one-token probe so no per-model hardcoding is needed.
     */
    default boolean addsLeadingBos() {
        int bosId = getBosTokenId();
        if (bosId < 0) return false;
        Encoding probe = encode("a", true);
        int[] ids = probe.getIds();
        return ids != null && ids.length > 0 && ids[0] == bosId;
    }

    /**
     * Tokenizer-declared {@code add_bos_token} flag (e.g. parsed from {@code tokenizer_config.json}),
     * independent of the empirical post-processor probe. Implementations that load such config
     * should override this; the default reports "not declared" so callers fall through to
     * {@link #addsLeadingBos()}.
     *
     * @return {@code Boolean.TRUE}/{@code Boolean.FALSE} when explicitly configured, or
     *         {@code null} when the tokenizer has no such declaration
     */
    default Boolean getConfiguredAddBosToken() {
        return null;
    }

    /**
     * Resolve whether a leading BOS token should be added, using a fixed precedence: an
     * explicit container/model-metadata declaration wins outright; otherwise the tokenizer's
     * own configured {@code add_bos_token} wins; otherwise fall back to the empirical
     * post-processor probe. This is the single authority for the BOS decision so no caller
     * has to re-implement the precedence order.
     *
     * @param metadataAddBos explicit declaration from model/container metadata, or null
     * @return whether a leading BOS token should be present
     */
    default boolean resolveAddBos(Boolean metadataAddBos) {
        if (metadataAddBos != null) {
            return metadataAddBos;
        }
        Boolean configured = getConfiguredAddBosToken();
        if (configured != null) {
            return configured;
        }
        return addsLeadingBos();
    }

    /**
     * Prepend the BOS token to an encoding when this tokenizer's convention requires a
     * leading BOS and the encoding does not already start with one (a BOS literal present
     * in the prompt text encodes to its id and is detected here, so no double-BOS).
     */
    default Encoding ensureLeadingBos(Encoding enc) {
        return ensureLeadingBos(enc, getBosTokenId(), addsLeadingBos());
    }

    /**
     * Prepend {@code bosId} to an encoding when {@code addBos} is true and the encoding does
     * not already start with it (a BOS literal present in the prompt text encodes to its id
     * and is detected here, so no double-BOS). Unlike {@link #ensureLeadingBos(Encoding)},
     * the BOS id and the add-decision are supplied by the caller, so container-format
     * metadata can resolve both even when the tokenizer itself has no BOS id or no
     * post-processor-driven opinion.
     *
     * @param enc the encoding to patch
     * @param bosId the BOS token id to insert, or negative when none is resolvable
     * @param addBos whether a leading BOS token should be present
     */
    default Encoding ensureLeadingBos(Encoding enc, int bosId, boolean addBos) {
        if (!addBos || bosId < 0) return enc;
        int[] ids = enc.getIds();
        if (ids == null || (ids.length > 0 && ids[0] == bosId)) return enc;

        int[] newIds = new int[ids.length + 1];
        newIds[0] = bosId;
        System.arraycopy(ids, 0, newIds, 1, ids.length);

        int[] mask = enc.getAttentionMask();
        int[] newMask = new int[newIds.length];
        newMask[0] = 1;
        if (mask != null) System.arraycopy(mask, 0, newMask, 1, mask.length);
        else java.util.Arrays.fill(newMask, 1);

        String bosToken;
        try {
            bosToken = getToken(bosId);
        } catch (Exception e) {
            bosToken = null;
        }
        String[] tokens = enc.getTokens();
        String[] newTokens = new String[newIds.length];
        newTokens[0] = bosToken != null ? bosToken : "";
        if (tokens != null) System.arraycopy(tokens, 0, newTokens, 1, tokens.length);

        int[] typeIds = enc.getTypeIds();
        int[] newTypeIds = null;
        if (typeIds != null) {
            newTypeIds = new int[newIds.length];
            System.arraycopy(typeIds, 0, newTypeIds, 1, typeIds.length);
        }

        return Encoding.builder()
                .ids(newIds)
                .tokens(newTokens)
                .attentionMask(newMask)
                .typeIds(newTypeIds)
                .build();
    }

    /**
     * Encode multiple texts in batch.
     *
     * @param texts the list of texts to encode
     * @param addSpecialTokens whether to add special tokens
     * @return list of encoding results
     */
    List<Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens);

    /**
     * Decode token IDs back to text.
     *
     * @param ids the token IDs to decode
     * @param skipSpecialTokens whether to skip special tokens in output
     * @return the decoded text
     */
    String decode(int[] ids, boolean skipSpecialTokens);

    /**
     * Decode token IDs with default handling (skips special tokens).
     *
     * @param ids the token IDs to decode
     * @return the decoded text
     */
    default String decode(int[] ids) {
        return decode(ids, true);
    }

    /**
     * Decode multiple token sequences in batch.
     *
     * @param idsBatch list of token ID arrays to decode
     * @param skipSpecialTokens whether to skip special tokens
     * @return list of decoded texts
     */
    List<String> decodeBatch(List<int[]> idsBatch, boolean skipSpecialTokens);

    /**
     * Get the vocabulary size.
     *
     * @return the number of tokens in the vocabulary
     */
    int getVocabSize();

    /**
     * Get the token ID for a given token string.
     *
     * @param token the token string
     * @return the token ID, or null if not found
     */
    Integer getTokenId(String token);

    /**
     * Get the token string for a given token ID.
     *
     * @param id the token ID
     * @return the token string, or null if not found
     */
    String getToken(int id);

    /**
     * Get the configured chat template for this tokenizer, if one was loaded
     * from tokenizer_config.json or model metadata.
     *
     * @return the chat template string, or null if none is configured
     */
    default String getChatTemplate() {
        return null;
    }

    /**
     * Get the BOS token text, if available.
     *
     * @return the BOS token text, or an empty string if it cannot be resolved
     */
    default String getBosToken() {
        try {
            int id = getBosTokenId();
            return id >= 0 ? getToken(id) : "";
        } catch (Exception e) {
            return "";
        }
    }

    /**
     * Get the EOS token text, if available.
     *
     * @return the EOS token text, or an empty string if it cannot be resolved
     */
    default String getEosToken() {
        try {
            int id = getEosTokenId();
            return id >= 0 ? getToken(id) : "";
        } catch (Exception e) {
            return "";
        }
    }

    /**
     * Apply the tokenizer's configured chat template to messages.
     *
     * @param messages the conversation messages
     * @param addGenerationPrompt whether to append the assistant generation prompt
     * @return formatted chat prompt
     */
    default String applyChatTemplate(List<ChatTemplate.Message> messages, boolean addGenerationPrompt) {
        String template = getChatTemplate();
        if (template == null || template.isBlank()) {
            throw new IllegalStateException("Tokenizer does not provide a chat template");
        }
        return new ChatTemplate(template, getBosToken(), getEosToken())
                .apply(messages, addGenerationPrompt);
    }

    /**
     * Apply the tokenizer's configured chat template to a structured request,
     * retaining tool definitions and tool-call replay state.
     */
    default String applyChatTemplate(ChatTemplate.Request request) {
        return applyChatTemplate(request, null);
    }

    /**
     * Apply a structured request with an optional chat-template override.
     *
     * <p>This mirrors {@link #encodePrompt(String, String)}: a non-blank
     * pipeline/model override takes precedence, otherwise the tokenizer-owned
     * template is used.</p>
     *
     * @param request structured chat request
     * @param chatTemplateOverride template to use instead of tokenizer configuration, or null
     * @return formatted chat prompt
     */
    default String applyChatTemplate(ChatTemplate.Request request, String chatTemplateOverride) {
        String template = chatTemplateOverride == null || chatTemplateOverride.isBlank()
                ? getChatTemplate()
                : chatTemplateOverride;
        if (template == null || template.isBlank()) {
            throw new IllegalStateException("Neither the pipeline nor tokenizer provides a chat template");
        }
        return new ChatTemplate(template, getBosToken(), getEosToken()).apply(request);
    }

    /**
     * Render a complete model chat-template context. Tokenizers backed by a full
     * Hugging Face template engine override this method; there is intentionally no
     * lossy role/content fallback for structured tools or model-specific arguments.
     */
    default String applyChatTemplateContext(String contextJson) {
        throw new UnsupportedOperationException(
                "Tokenizer does not provide native structured chat-template rendering");
    }

    /**
     * Get the full vocabulary mapping.
     *
     * @return map from token strings to token IDs
     */
    Map<String, Integer> getVocab();

    /**
     * Get tokens explicitly declared by the tokenizer as added vocabulary.
     *
     * <p>Added tokens are not synonymous with special tokens: model protocols may
     * deliberately keep a delimiter decodable while still declaring it as one
     * atomic vocabulary item. Importers and generation code must retain that
     * distinction instead of discarding entries whose {@code special} flag is
     * false.</p>
     *
     * @return immutable mapping from added-token text to token ID
     */
    default Map<String, Integer> getAddedTokens() {
        return java.util.Collections.emptyMap();
    }

    /**
     * Get the padding token ID.
     *
     * @return the PAD token ID, or -1 if not defined
     */
    int getPadTokenId();

    /**
     * Get the beginning-of-sequence token ID.
     *
     * @return the BOS token ID, or -1 if not defined
     */
    int getBosTokenId();

    /**
     * Get the end-of-sequence token ID.
     *
     * @return the EOS token ID, or -1 if not defined
     */
    int getEosTokenId();

    /**
     * Get the unknown token ID.
     *
     * @return the UNK token ID, or -1 if not defined
     */
    int getUnkTokenId();

    /**
     * Get every token ID that the tokenizer declares as special/control syntax.
     * Constraints use this set to prevent model protocol markers from being
     * accepted as ordinary content. Implementations with richer tokenizer
     * metadata should override this method and include all added special tokens.
     *
     * @return immutable set of special token IDs
     */
    /** Model-owned terminal IDs, including a generation_config.json EOS list when available. */
    default Set<Integer> getGenerationStopTokenIds() {
        int eos = getEosTokenId();
        return eos >= 0 ? Collections.singleton(eos) : Collections.emptySet();
    }

    default Set<Integer> getSpecialTokenIds() {
        Set<Integer> ids = new LinkedHashSet<>();
        int pad = getPadTokenId();
        int bos = getBosTokenId();
        int eos = getEosTokenId();
        int unk = getUnkTokenId();
        if (pad >= 0) ids.add(pad);
        if (bos >= 0) ids.add(bos);
        if (eos >= 0) ids.add(eos);
        if (unk >= 0) ids.add(unk);
        return Collections.unmodifiableSet(ids);
    }

    /**
     * Resolve atomic tokens emitted by the active chat template after a completed assistant turn.
     *
     * <p>Chat models commonly terminate an assistant turn with a template-owned control token that
     * is distinct from the model container's EOS token. The tokenizer is the authoritative source
     * for both the rendered template and added/special-token identities, so generation code must not
     * guess this from a model name or hard-coded marker. A probe assistant message isolates the
     * rendered suffix, then only tokenizer-declared atomic tokens in that suffix become stops.</p>
     *
     * @param chatTemplateOverride active imported/pipeline template, or {@code null} for tokenizer metadata
     * @return immutable assistant-turn stop-token IDs
     */
    default Set<Integer> getChatTemplateStopTokenIds(String chatTemplateOverride) {
        String template = chatTemplateOverride == null || chatTemplateOverride.isBlank()
                ? getChatTemplate() : chatTemplateOverride;
        if (template == null || template.isBlank()) {
            return Collections.emptySet();
        }

        String boundary = "DL4J_ASSISTANT_TURN_BOUNDARY_7F3A91";
        ChatTemplate.Request probe = ChatTemplate.Request.builder()
                .messages(List.of(
                        ChatTemplate.Message.user("DL4J chat-template stop-token probe"),
                        ChatTemplate.Message.assistant(boundary)))
                .addGenerationPrompt(false)
                .build();
        String rendered = applyChatTemplate(probe, chatTemplateOverride);
        int boundaryStart = rendered.lastIndexOf(boundary);
        if (boundaryStart < 0) {
            throw new IllegalStateException(
                    "Chat template did not preserve assistant probe content; cannot resolve turn terminator");
        }
        String suffix = rendered.substring(boundaryStart + boundary.length());
        if (suffix.isEmpty()) {
            return Collections.emptySet();
        }

        Set<Integer> stops = new LinkedHashSet<>();
        for (Map.Entry<String, Integer> added : getAddedTokens().entrySet()) {
            String token = added.getKey();
            Integer id = added.getValue();
            if (id != null && id >= 0 && token != null && !token.trim().isEmpty()
                    && suffix.contains(token)) {
                stops.add(id);
            }
        }
        for (Integer id : getSpecialTokenIds()) {
            if (id == null || id < 0 || stops.contains(id)) {
                continue;
            }
            String token = getToken(id);
            if (token == null || token.isEmpty()) {
                token = decode(new int[]{id}, false);
            }
            if (token != null && !token.trim().isEmpty() && suffix.contains(token)) {
                stops.add(id);
            }
        }
        return Collections.unmodifiableSet(stops);
    }

    /**
     * Check if the tokenizer is still valid and usable.
     *
     * @return true if the tokenizer can be used
     */
    boolean isValid();

    /**
     * Validate that all token IDs in an encoding are within the vocabulary range.
     * Throws {@link TokenizerException} if any token ID is out of bounds.
     *
     * @param encoding the encoding to validate
     * @param vocabSize the vocabulary size to validate against (typically from the model's embedding table)
     * @throws TokenizerException if any token ID is {@code >= vocabSize} or {@code < 0}
     */
    default void validateTokenIds(Encoding encoding, int vocabSize) {
        if (encoding == null || encoding.getIds() == null) return;
        int[] ids = encoding.getIds();
        for (int i = 0; i < ids.length; i++) {
            if (ids[i] < 0 || ids[i] >= vocabSize) {
                throw new TokenizerException(
                        "Token ID " + ids[i] + " at position " + i + " is out of vocabulary range [0, " +
                        vocabSize + "). This typically means the tokenizer vocabulary does not match the model's " +
                        "embedding table, or the input text contains characters not supported by this model.");
            }
        }
    }

    /**
     * Check if the encoding has an unusually high proportion of unknown tokens,
     * which indicates the input text is likely in a language not supported by this model.
     *
     * @param encoding the encoding to check
     * @param threshold the maximum acceptable ratio of UNK tokens (0.0 to 1.0). Recommended: 0.5
     * @throws TokenizerException if UNK ratio exceeds the threshold
     */
    default void validateLanguageSupport(Encoding encoding, double threshold) {
        if (encoding == null || encoding.getIds() == null || encoding.getIds().length == 0) return;
        int unkId = getUnkTokenId();
        if (unkId < 0) return; // No UNK token defined, can't check

        int[] ids = encoding.getIds();
        int unkCount = 0;
        for (int id : ids) {
            if (id == unkId) unkCount++;
        }

        double unkRatio = (double) unkCount / ids.length;
        if (unkRatio > threshold) {
            throw new TokenizerException(
                    "Input text produced " + unkCount + "/" + ids.length + " unknown tokens (" +
                    String.format("%.1f%%", unkRatio * 100) + "), exceeding threshold of " +
                    String.format("%.0f%%", threshold * 100) + ". " +
                    "This model's tokenizer likely does not support the language of the input text. " +
                    "Consider using a multilingual model instead.");
        }
    }
}
