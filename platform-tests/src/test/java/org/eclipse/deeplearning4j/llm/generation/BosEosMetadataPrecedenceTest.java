/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.llm.generation;

import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.tokenizer.ChatTemplate;
import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.HuggingFaceTokenizer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Focused CPU-only coverage for the BOS/EOS metadata precedence hierarchy added to
 * {@link org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer} and {@link GenerationPipeline}:
 * explicit container/model metadata (e.g. GGUF {@code tokenizer.ggml.add_bos_token}) must win
 * over the tokenizer's own {@code tokenizer_config.json}, which in turn wins over the empirical
 * post-processor probe, and a metadata-supplied BOS id must be usable even when the tokenizer
 * itself declares none. Uses the same minimal {@code tokenizer.json} fixture pattern as
 * {@link GemmaChatInputContractTest}: no real model weights, no downloads, no ND4J init.
 */
class BosEosMetadataPrecedenceTest {

    private static final String WORD_LEVEL_VOCAB =
            "{\"version\":\"1.0\",\"model\":{\"type\":\"WordLevel\","
                    + "\"vocab\":{\"[UNK]\":0,\"bos\":1,\"hello\":2},\"unk_token\":\"[UNK]\"}}";

    @Test
    void explicitMetadataAddBosTrueInsertsExactlyOneLeadingBosOnRawAndTemplatePaths(@TempDir Path root)
            throws Exception {
        Files.writeString(root.resolve("tokenizer.json"), WORD_LEVEL_VOCAB);
        Files.writeString(root.resolve("tokenizer_config.json"), "{\"bos_token\":\"bos\"}");
        try (var tokenizer = HuggingFaceTokenizer.fromFile(root.resolve("tokenizer.json").toFile())) {
            assertEquals(1, tokenizer.getBosTokenId());
            assertFalse(tokenizer.addsLeadingBos(), "fixture has no post-processor BOS insertion");

            // Raw path: no chat template configured, metadata explicitly requests add_bos=true.
            int[] rawIds = tokenizer.encodePrompt("hello", null, null, Boolean.TRUE, -1).getIds();
            assertArrayEquals(new int[]{1, 2}, rawIds, "exactly one leading BOS on the raw path");

            // Template path: same explicit metadata decision, routed through a chat template
            // (a literal template with no variables isolates BOS insertion from rendering).
            int[] templateIds = tokenizer.encodePrompt("hello", "hello", null, Boolean.TRUE, -1).getIds();
            assertArrayEquals(new int[]{1, 2}, templateIds, "exactly one leading BOS on the template path");
        }
    }

    @Test
    void metadataAddBosFalseSuppressesLeadingBosEvenWhenTokenizerConfiguresOne(@TempDir Path root)
            throws Exception {
        Files.writeString(root.resolve("tokenizer.json"), WORD_LEVEL_VOCAB);
        Files.writeString(root.resolve("tokenizer_config.json"),
                "{\"bos_token\":\"bos\",\"add_bos_token\":true}");
        try (var tokenizer = HuggingFaceTokenizer.fromFile(root.resolve("tokenizer.json").toFile())) {
            assertEquals(1, tokenizer.getBosTokenId());
            assertEquals(Boolean.TRUE, tokenizer.getConfiguredAddBosToken(),
                    "fixture declares add_bos_token so the lower-precedence tier is exercised too");

            int[] ids = tokenizer.encodePrompt("hello", null, null, Boolean.FALSE, -1).getIds();
            assertArrayEquals(new int[]{2}, ids,
                    "explicit metadata add_bos=false must win over the tokenizer's own configured flag");
        }
    }

    @Test
    void pretrainedCacheHonorsPublishedGenerationConfigAndRecordedAbsenceWithoutNetwork(@TempDir Path cacheRoot)
            throws Exception {
        Path published = Files.createDirectories(cacheRoot.resolve("dl4j-test/published"));
        Files.writeString(published.resolve("tokenizer.json"), WORD_LEVEL_VOCAB);
        Files.writeString(published.resolve("tokenizer_config.json"), "{}");
        Files.writeString(published.resolve("generation_config.json"),
                "{\"bos_token_id\":1,\"eos_token_id\":[2,0]}");
        try (var tokenizer = HuggingFaceTokenizer.fromPretrained("dl4j-test/published", cacheRoot.toFile())) {
            assertEquals(1, tokenizer.getBosTokenId(), "published generation config fills the missing BOS role");
            assertEquals(Set.of(2, 0), tokenizer.getGenerationStopTokenIds(),
                    "every published terminal must survive the pretrained cache path");
        }

        // A recorded Hub 404 keeps a cached repository loadable offline; no request is made.
        Path unpublished = Files.createDirectories(cacheRoot.resolve("dl4j-test/unpublished"));
        Files.writeString(unpublished.resolve("tokenizer.json"), WORD_LEVEL_VOCAB);
        Files.writeString(unpublished.resolve("tokenizer_config.json"), "{}");
        Files.writeString(unpublished.resolve("generation_config.json.absent"), "");
        try (var tokenizer = HuggingFaceTokenizer.fromPretrained("dl4j-test/unpublished", cacheRoot.toFile())) {
            assertEquals(-1, tokenizer.getBosTokenId());
            assertEquals(Set.of(), tokenizer.getGenerationStopTokenIds());
        }
    }

    @Test
    void bosAlreadyPresentInEncodingIsNotDoubled(@TempDir Path root) throws Exception {
        Files.writeString(root.resolve("tokenizer.json"), WORD_LEVEL_VOCAB);
        try (var tokenizer = HuggingFaceTokenizer.fromFile(root.resolve("tokenizer.json").toFile())) {
            Encoding alreadyPresent = Encoding.builder().ids(new int[]{1, 2}).build();
            Encoding result = tokenizer.ensureLeadingBos(alreadyPresent, 1, true);
            assertSame(alreadyPresent, result, "a BOS already in position 0 must not be duplicated");
            assertArrayEquals(new int[]{1, 2}, result.getIds());
        }
    }

    @Test
    void templateWithTrimmedBosPlaceholderRendersMetadataSuppliedBosWhenTokenizerHasNone(@TempDir Path root)
            throws Exception {
        Files.writeString(root.resolve("tokenizer.json"), WORD_LEVEL_VOCAB);
        // No tokenizer_config.json: the tokenizer itself declares no BOS at all, so the rendered
        // bos_token can only have come from container (GGUF) metadata, not tokenizer config.
        try (var tokenizer = HuggingFaceTokenizer.fromFile(root.resolve("tokenizer.json").toFile())) {
            assertEquals(-1, tokenizer.getBosTokenId(), "fixture intentionally has no tokenizer-owned BOS");

            var metadata = GenerationPipeline.ModelMetadata.of(1, -1, -1, null, null, Set.of(), Set.of());
            var arguments = GenerationPipeline.chatTemplateArguments(Map.of(), metadata, tokenizer);
            assertEquals("bos", arguments.get("bos_token"),
                    "container metadata must supply bos_token when the tokenizer declares none");

            String template = "{{- bos_token -}}";
            var request = ChatTemplate.Request.builder()
                    .messages(List.of(ChatTemplate.Message.user("hello")))
                    .templateArguments(arguments).build();
            String rendered = tokenizer.applyChatTemplate(request, template);
            assertEquals("bos", rendered, "template must render the metadata-supplied bos_token text");
        }
    }

    @Test
    void chatmlRequestWithLeadingBosTemplateRendersExactlyOnceWithNoNestedUserWrapping(@TempDir Path root)
            throws Exception {
        Files.writeString(root.resolve("tokenizer.json"), WORD_LEVEL_VOCAB);
        Files.writeString(root.resolve("tokenizer_config.json"), "{\"bos_token\":\"bos\"}");
        try (var tokenizer = HuggingFaceTokenizer.fromFile(root.resolve("tokenizer.json").toFile())) {
            assertEquals(1, tokenizer.getBosTokenId());

            // Same shape as real LFM2/Qwen GGUF tokenizer.chat_template values: a leading
            // bos_token emission followed by one <|im_start|>ROLE ... <|im_end|> turn per
            // message. This is the template a structured chat request (TestLLMBenchmarkSuite's
            // extraction branch via GenerationPipeline#generateChat) must render through exactly
            // once. The historical bug hand-formatted this same ChatML shape as literal text and
            // sent it through the raw generate(prompt) path; once the GGUF chat template is wired
            // into generation metadata, that raw text gets wrapped a second time as the content
            // of an outer user message, nesting a nested system/user/assistant turn structure
            // inside the real one.
            String template = "{{- bos_token -}}"
                    + "{% for message in messages %}<|im_start|>{{ message.role }}\n"
                    + "{{ message.content }}<|im_end|>\n{% endfor %}"
                    + "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

            var request = ChatTemplate.Request.builder()
                    .messages(List.of(
                            ChatTemplate.Message.system("Return data as a JSON object."),
                            ChatTemplate.Message.user("hello")))
                    .addGenerationPrompt(true)
                    .build();

            String rendered = tokenizer.applyChatTemplate(request, template);

            assertEquals(
                    "bos<|im_start|>system\nReturn data as a JSON object.<|im_end|>\n"
                            + "<|im_start|>user\nhello<|im_end|>\n"
                            + "<|im_start|>assistant\n",
                    rendered,
                    "exactly one leading bos_token, one system turn, one user turn, and one "
                            + "assistant generation prompt, rendered by the real template alone");

            // Regression guard for the double-wrap bug: stuffing a hand-formatted ChatML string
            // into a single outer user message would surface here as a *second*, nested
            // "<|im_start|>user" inside the rendered output.
            int firstUserTurn = rendered.indexOf("<|im_start|>user");
            assertTrue(firstUserTurn >= 0, "must contain exactly one user turn");
            assertEquals(-1, rendered.indexOf("<|im_start|>user", firstUserTurn + 1),
                    "no nested <|im_start|>user wrapping");
        }
    }

    @Test
    void metadataEosUsedWhenTokenizerHasNone() {
        assertEquals(42, GenerationPipeline.selectEosTokenId(null, 42, -1),
                "imported container metadata EOS must be used when the tokenizer declares none");
        assertEquals(7, GenerationPipeline.selectEosTokenId(null, -1, 7),
                "tokenizer EOS is the last fallback when metadata declares none");
        SamplingConfig explicitOverride = SamplingConfig.builder().eosTokenId(99).build();
        assertEquals(99, GenerationPipeline.selectEosTokenId(explicitOverride, 42, 7),
                "an explicit request-level EOS override wins over both metadata and tokenizer");
    }
}
