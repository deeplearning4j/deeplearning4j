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

package org.eclipse.deeplearning4j.llm.generation.constraint;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.llm.tokenizer.HuggingFaceTokenizer;
import org.eclipse.deeplearning4j.llm.tokenizer.SentencePieceTokenizer;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;

import java.text.Normalizer;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.IntFunction;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies llama.cpp Watch 2026-12-31 Proposal #1:
 * <ul>
 *   <li>PR #36319: lazy per-vocab codepoint prefix trie in {@link ConstraintPieceTable} and
 *       {@link ConstraintVocabCache} (bit-exact with brute-force linear scan + large-vocab speedup)</li>
 *   <li>PR #36296: treat {@code </s>} as EOG only when marked as a control/special token</li>
 *   <li>PR #36256: Unicode NFC normalization for EXAONE 4.5 / K-EXAONE BPE</li>
 * </ul>
 */
@Slf4j
@Tag(TagNames.JAVA_ONLY)
@Tag(TagNames.BACKEND_FREE)
@DisplayName("Constraint vocab prefix trie (PR #36319), </s> control EOG (PR #36296), and EXAONE NFC (PR #36256)")
public class ConstraintPrefixTrieAndTokenizerTest {

    @Test
    @DisplayName("Prefix trie produces bit-exact allowed masks vs linear scan across all TextConstraint implementations")
    void prefixTrieBitExactAcrossAllConstraints() {
        String[] pieces = new String[]{
                null, "", "{", "}", "[", "]", ":", ",", "\"", " ", "  ", "\n",
                " {", "  \"", " \"name\"", "\"name\"", "\"city\"", "name", "city",
                "\"Paris\"", "Paris", "true", "false", "null", "123", "-4.5",
                "<tool_call>", "</tool_call>", "<function=get_weather>\n", "<parameter=city>\n",
                "</parameter>\n", "</function>\n", "{\"name\": \"get_weather\", \"arguments\": {",
                "get_weather", "search", "weather", "hello", "world", "</s>",
                "😀", "😀a", "한글", "한글테스트", " {\"tool\":", "\"tool\"",
                " {", // duplicate piece at a later token ID
                "   "
        };
        ConstraintPieceTable table = ConstraintPieceTable.build("test-tok", pieces.length, id -> pieces[id]);
        IntFunction<String> rawLookup = id -> pieces[id];

        Map<String, Object> schema = new LinkedHashMap<>();
        schema.put("type", "object");
        Map<String, Object> props = new LinkedHashMap<>();
        props.put("city", Map.of("type", "string"));
        schema.put("properties", props);
        schema.put("required", List.of("city"));

        List<TextConstraint> constraints = List.of(
                new JsonObjectConstraint(),
                new JsonSchemaConstraint(schema),
                new ToolCallConstraint(List.of("get_weather", "search")),
                new NativeToolCallConstraint(List.of("get_weather", "search")),
                new XmlToolCallConstraint(
                        List.of("get_weather", "search"),
                        Map.of("get_weather", List.of("city"), "search", List.of("query")),
                        Map.of("get_weather", schema, "search", schema))
        );
        List<String> states = List.of(
                "",
                " ",
                "{",
                "{\"city\":",
                "{\"city\": ",
                "{\"city\": \"Par",
                "<tool_call>\n",
                "<tool_call>\n<function=get_weather>\n<parameter=city>\n",
                "{\"name\": \"get_weather\", \"arguments\": "
        );

        for (TextConstraint constraint : constraints) {
            for (String emitted : states) {
                ConstraintVocabCache trieCache = new ConstraintVocabCache();
                ConstraintVocabCache linearCache = new ConstraintVocabCache();

                boolean[] trieAllowed = trieCache.getAllowedTokens(constraint, emitted, pieces.length, table);
                int[] trieIds = trieCache.getAllowedTokenIds(constraint, emitted, pieces.length, table);

                boolean[] linearAllowed = linearCache.getAllowedTokens(constraint, emitted, pieces.length, rawLookup);
                int[] linearIds = linearCache.getAllowedTokenIds(constraint, emitted, pieces.length, rawLookup);

                assertArrayEquals(linearAllowed, trieAllowed,
                        "Allowed mask mismatch for " + constraint.type() + " at state='" + emitted + "'");
                assertArrayEquals(linearIds, trieIds,
                        "Allowed IDs mismatch for " + constraint.type() + " at state='" + emitted + "'");
            }
        }
    }

    @Test
    @DisplayName("Prefix trie accelerates full-vocab JSON constraint scan on 152K-token vocabulary")
    void prefixTrieSpeedupOn152kVocab() {
        final int vocabSize = 152_064;
        String[] pieces = new String[vocabSize];
        pieces[0] = "{";
        pieces[1] = " {";
        pieces[2] = "}";
        pieces[3] = "\"";
        pieces[4] = " \"";
        pieces[5] = ":";
        pieces[6] = ",";
        pieces[7] = " ";
        pieces[8] = "\n";
        pieces[9] = "\"city\"";
        pieces[10] = "\"Paris\"";
        for (int i = 11; i < vocabSize; i++) {
            // Realistic BPE vocabulary dominated by alphabetic/word/CJK tokens sharing prefixes.
            int bucket = i % 26;
            char lead = (char) ('a' + bucket);
            char second = (char) ('a' + ((i / 26) % 26));
            pieces[i] = "" + lead + second + "_tok_" + i;
        }
        ConstraintPieceTable table = ConstraintPieceTable.build("qwen3-sim", vocabSize, id -> pieces[id]);
        IntFunction<String> rawLookup = id -> pieces[id];
        TextConstraint json = new JsonObjectConstraint();

        // Warm up trie build once (simulating persistent per-model cache)
        ConstraintPieceTable.PrefixTrie trie = table.getPrefixTrie();
        assertTrue(trie.nodeCount() > 0 && trie.nodeCount() <= vocabSize * 2);

        String emitted = "{\"city\"";

        long t0 = System.nanoTime();
        ConstraintVocabCache.Entry linear =
                ConstraintVocabCache.computeAllowedTokensLinear(json, emitted, vocabSize, rawLookup);
        long linearNs = System.nanoTime() - t0;

        ConstraintVocabCache trieCache = new ConstraintVocabCache();
        long t1 = System.nanoTime();
        int[] trieIds = trieCache.getAllowedTokenIds(json, emitted, vocabSize, table);
        long trieNs = System.nanoTime() - t1;

        assertArrayEquals(linear.allowedIds, trieIds, "152K vocab trie scan must be bit-exact with linear scan");
        double speedup = (double) linearNs / Math.max(1L, trieNs);
        log.info("152K-vocab JSON constraint scan: linear={} ms, prefixTrie={} ms, speedup={}x (allowed={})",
                String.format("%.3f", linearNs / 1e6),
                String.format("%.3f", trieNs / 1e6),
                String.format("%.1f", speedup),
                trieIds.length);
        assertTrue(trieNs < linearNs,
                "Expected prefix trie (" + trieNs + " ns) to beat linear scan (" + linearNs + " ns)");
    }

    @Test
    @DisplayName("SentencePiece and HuggingFace EOG guards treat </s> as EOG only when marked control/special")
    void endOfGenerationGuardForHtmlClosingStrikeTag() {
        Map<String, Integer> vocab = new LinkedHashMap<>();
        vocab.put("<unk>", 0);
        vocab.put("<s>", 1);
        vocab.put("</s>", 2);
        vocab.put("hello", 3);
        Map<String, Float> scores = Map.of("<unk>", 0f, "<s>", 0f, "</s>", 0f, "hello", -1f);

        // Case 1: </s> is a normal/user-defined HTML token (not in controlTokenIds) -> NOT EOG
        SentencePieceTokenizer normalHtmlTok = SentencePieceTokenizer.fromVocab(vocab, scores, Set.of(0, 1));
        assertEquals(-1, normalHtmlTok.getEosTokenId());
        assertFalse(normalHtmlTok.isEndOfGenerationToken(2));

        // Case 2: </s> is marked as a control token -> IS EOG
        SentencePieceTokenizer controlEosTok = SentencePieceTokenizer.fromVocab(vocab, scores, Set.of(0, 1, 2));
        assertEquals(2, controlEosTok.getEosTokenId());
        assertTrue(controlEosTok.isEndOfGenerationToken(2));

        // HuggingFace helper parity
        assertFalse(HuggingFaceTokenizer.isControlEogToken("</s>", 2, Set.of(1, 106)));
        assertTrue(HuggingFaceTokenizer.isControlEogToken("</s>", 2, Set.of(1, 2)));
        assertTrue(HuggingFaceTokenizer.isControlEogToken("<|im_end|>", 151645, Set.of(151645)));
    }

    @Test
    @DisplayName("EXAONE 4.5 / K-EXAONE NFC normalizer composes NFD Hangul before BPE encoding")
    void exaoneNfcNormalizerComposesDecomposedHangul() {
        String composed = "한글 테스트";
        String decomposed = Normalizer.normalize(composed, Normalizer.Form.NFD);
        assertFalse(composed.equals(decomposed), "Test fixture must differ in NFD vs NFC");

        String exaoneCfgJson = "{\"tokenizer_class\":\"PreTrainedTokenizerFast\",\"name_or_path\":\"LGAI-EXAONE/K-EXAONE-236B-A23B\"}";
        String bpeNoNormJson = "{\"normalizer\":null,\"model\":{\"type\":\"BPE\"}}";
        String bpeWithNfcJson = "{\"normalizer\":{\"type\":\"NFC\"},\"model\":{\"type\":\"BPE\"}}";

        assertTrue(HuggingFaceTokenizer.requiresNfcNormalization(null, exaoneCfgJson, bpeNoNormJson));
        assertFalse(HuggingFaceTokenizer.requiresNfcNormalization(null, exaoneCfgJson, bpeWithNfcJson),
                "Skip redundant host NFC when tokenizer.json already runs native NFC normalizer");

        String normalized = HuggingFaceTokenizer.normalizeInputForEncoding(decomposed, true);
        assertEquals(composed, normalized);
        assertEquals(decomposed, HuggingFaceTokenizer.normalizeInputForEncoding(decomposed, false));
    }
}
