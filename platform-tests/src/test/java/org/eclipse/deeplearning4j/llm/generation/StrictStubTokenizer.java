/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.llm.generation;

import org.eclipse.deeplearning4j.llm.tokenizer.ChatTemplate;
import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;

import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Strict concrete {@link Tokenizer} fake for pipeline contract tests. It answers only what a
 * {@link GenerationPipeline} needs to be constructed (no special or added tokens) and, when
 * configured with prompt ids, {@code encodePrompt}. Every other call — abstract or default —
 * fails with an {@link AssertionError} naming the unexpected access, so a test detects any
 * tokenizer use beyond the contract under test.
 */
final class StrictStubTokenizer implements Tokenizer {

    private final int[] promptIds;

    /** Tokenizer that only supports pipeline construction; {@code encodePrompt} is unexpected. */
    StrictStubTokenizer() {
        this(null);
    }

    /** Tokenizer whose {@code encodePrompt} returns {@code promptIds} (shared, not copied). */
    StrictStubTokenizer(int[] promptIds) {
        this.promptIds = promptIds;
    }

    private static AssertionError unexpected(String method) {
        return new AssertionError("Unexpected tokenizer access: " + method);
    }

    @Override
    public Set<Integer> getSpecialTokenIds() {
        return Collections.emptySet();
    }

    @Override
    public Map<String, Integer> getAddedTokens() {
        return Collections.emptyMap();
    }

    @Override
    public Encoding encodePrompt(String prompt) {
        return encodePrompt(prompt, null);
    }

    @Override
    public Encoding encodePrompt(String prompt, String chatTemplateOverride) {
        if (promptIds == null) {
            throw unexpected("encodePrompt");
        }
        return Encoding.builder().ids(promptIds).build();
    }

    @Override
    public Encoding encodePrompt(String prompt, String chatTemplateOverride,
                                 Map<String, Object> templateArgs,
                                 Boolean metadataAddBos, int metadataBosId) {
        return encodePrompt(prompt, chatTemplateOverride);
    }

    @Override public Encoding encode(String text, boolean addSpecialTokens) { throw unexpected("encode"); }
    @Override public Encoding encode(String text) { throw unexpected("encode"); }
    @Override public boolean addsLeadingBos() { throw unexpected("addsLeadingBos"); }
    @Override public Encoding ensureLeadingBos(Encoding enc) { throw unexpected("ensureLeadingBos"); }
    @Override public List<Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens) { throw unexpected("encodeBatch"); }
    @Override public String decode(int[] ids, boolean skipSpecialTokens) { throw unexpected("decode"); }
    @Override public String decode(int[] ids) { throw unexpected("decode"); }
    @Override public List<String> decodeBatch(List<int[]> idsBatch, boolean skipSpecialTokens) { throw unexpected("decodeBatch"); }
    @Override public int getVocabSize() { throw unexpected("getVocabSize"); }
    @Override public Integer getTokenId(String token) { throw unexpected("getTokenId"); }
    @Override public String getToken(int id) { throw unexpected("getToken"); }
    @Override public String getChatTemplate() { throw unexpected("getChatTemplate"); }
    @Override
    public String getBosToken() {
        if (promptIds == null) {
            throw unexpected("getBosToken");
        }
        return "";
    }
    @Override
    public String getEosToken() {
        if (promptIds == null) {
            throw unexpected("getEosToken");
        }
        return "";
    }
    @Override public String applyChatTemplate(List<ChatTemplate.Message> messages, boolean addGenerationPrompt) { throw unexpected("applyChatTemplate"); }
    @Override public String applyChatTemplate(ChatTemplate.Request request) { throw unexpected("applyChatTemplate"); }
    @Override public String applyChatTemplate(ChatTemplate.Request request, String chatTemplateOverride) { throw unexpected("applyChatTemplate"); }
    @Override public String applyChatTemplateContext(String contextJson) { throw unexpected("applyChatTemplateContext"); }
    @Override public Map<String, Integer> getVocab() { throw unexpected("getVocab"); }
    @Override
    public int getPadTokenId() {
        if (promptIds == null) {
            throw unexpected("getPadTokenId");
        }
        return -1;
    }
    @Override public int getBosTokenId() { throw unexpected("getBosTokenId"); }
    @Override public int getEosTokenId() { throw unexpected("getEosTokenId"); }
    @Override public int getUnkTokenId() { throw unexpected("getUnkTokenId"); }
    @Override public Set<Integer> getGenerationStopTokenIds() { throw unexpected("getGenerationStopTokenIds"); }
    @Override public Set<Integer> getChatTemplateStopTokenIds(String chatTemplateOverride) { throw unexpected("getChatTemplateStopTokenIds"); }
    @Override public void validateTokenIds(Encoding encoding, int vocabSize) { throw unexpected("validateTokenIds"); }
    @Override public void validateLanguageSupport(Encoding encoding, double threshold) { throw unexpected("validateLanguageSupport"); }
    @Override public boolean isValid() { throw unexpected("isValid"); }
    @Override public void close() { throw unexpected("close"); }
}
