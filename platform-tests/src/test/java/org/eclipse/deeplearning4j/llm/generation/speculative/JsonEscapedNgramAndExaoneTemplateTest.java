/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  ******************************************************************************
 */

package org.eclipse.deeplearning4j.llm.generation.speculative;

import org.eclipse.deeplearning4j.llm.generation.batch.ContinuousBatchEngine;
import org.eclipse.deeplearning4j.llm.template.ExaoneFamilyChatTemplate;
import org.eclipse.deeplearning4j.llm.template.Family;
import org.eclipse.deeplearning4j.llm.template.FamilyChatOptions;
import org.eclipse.deeplearning4j.llm.template.FamilyChatTemplates;
import org.eclipse.deeplearning4j.llm.template.FamilyMessage;
import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies:
 * <ol>
 *   <li>JSON-escaped prompt n-gram fallback in {@link NgramSpeculator} (llama.cpp PR #36404)
 *       and {@link ContinuousBatchEngine.NgramBatchProposer}.</li>
 *   <li>EXAONE 4.0 and EXAONE Deep chat template formatting and {@code <thought>} reasoning
 *       detection in {@link ExaoneFamilyChatTemplate} (llama.cpp PR #35104).</li>
 * </ol>
 */
@Tag(TagNames.BACKEND_FREE)
public class JsonEscapedNgramAndExaoneTemplateTest {

    /**
     * Minimal deterministic BPE-like tokenizer whose token boundaries intentionally shift when
     * newlines/quotes are JSON-escaped (so literal token-ID matching fails while JSON-escaped
     * prompt n-gram fallback recovers the exact escaped continuation).
     */
    private static final class BoundaryShiftingTokenizer implements Tokenizer {
        private final Map<String, Integer> vocab = new HashMap<>();
        private final List<String> idToPiece = new ArrayList<>();
        final AtomicInteger decodeCalls = new AtomicInteger();

        BoundaryShiftingTokenizer() {
            // Multi-char tokens for unescaped code vs different multi-char tokens for JSON-escaped code
            String[] pieces = {
                    "\n    ", "\\n", "\\\"", "\\t", "\\\\",
                    "public ", "class ", "void ", "return ", "String ", "int ",
                    "compute(", "x + y", "\",", "\": \"", "{\"content\": \"",
                    "Hello", "world", "alpha", "beta", "gamma"
            };
            for (String p : pieces) {
                addPiece(p);
            }
            for (int c = 0; c < 128; c++) {
                addPiece(String.valueOf((char) c));
            }
        }

        private void addPiece(String p) {
            if (!vocab.containsKey(p)) {
                vocab.put(p, idToPiece.size());
                idToPiece.add(p);
            }
        }

        @Override
        public Encoding encode(String text, boolean addSpecialTokens) {
            List<Integer> ids = new ArrayList<>();
            int i = 0;
            while (i < text.length()) {
                int bestLen = 1;
                int bestId = vocab.getOrDefault(text.substring(i, i + 1), 0);
                for (int len = Math.min(16, text.length() - i); len >= 2; len--) {
                    Integer id = vocab.get(text.substring(i, i + len));
                    if (id != null) {
                        bestLen = len;
                        bestId = id;
                        break;
                    }
                }
                ids.add(bestId);
                i += bestLen;
            }
            int[] arr = new int[ids.size()];
            for (int k = 0; k < ids.size(); k++) arr[k] = ids.get(k);
            return Encoding.builder().ids(arr).build();
        }

        @Override
        public List<Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens) {
            List<Encoding> out = new ArrayList<>(texts.size());
            for (String t : texts) out.add(encode(t, addSpecialTokens));
            return out;
        }

        @Override
        public String decode(int[] ids, boolean skipSpecialTokens) {
            decodeCalls.incrementAndGet();
            StringBuilder sb = new StringBuilder();
            for (int id : ids) {
                if (id >= 0 && id < idToPiece.size()) {
                    sb.append(idToPiece.get(id));
                }
            }
            return sb.toString();
        }

        @Override
        public List<String> decodeBatch(List<int[]> idsBatch, boolean skipSpecialTokens) {
            List<String> out = new ArrayList<>(idsBatch.size());
            for (int[] ids : idsBatch) out.add(decode(ids, skipSpecialTokens));
            return out;
        }

        @Override
        public int getVocabSize() {
            return idToPiece.size();
        }

        @Override
        public Integer getTokenId(String token) {
            return vocab.get(token);
        }

        @Override
        public String getToken(int id) {
            return (id >= 0 && id < idToPiece.size()) ? idToPiece.get(id) : null;
        }

        @Override
        public Map<String, Integer> getVocab() {
            return vocab;
        }

        @Override
        public int getPadTokenId() {
            return -1;
        }

        @Override
        public int getBosTokenId() {
            return -1;
        }

        @Override
        public int getEosTokenId() {
            return -1;
        }

        @Override
        public int getUnkTokenId() {
            return -1;
        }

        @Override
        public boolean isValid() {
            return true;
        }

        @Override
        public void close() {
        }
    }

    private static List<Integer> toList(int[] arr) {
        List<Integer> list = new ArrayList<>(arr.length);
        for (int v : arr) list.add(v);
        return list;
    }

    @Test
    void testJsonEscapedFallbackRecoversToolCallSourceCopyBurst() {
        BoundaryShiftingTokenizer tok = new BoundaryShiftingTokenizer();
        String promptSource =
                "File: Demo.java\n"
                + "public class Demo {\n"
                + "    public static String greet(String name) {\n"
                + "        return \"Hi, \" + name + \"!\";\n"
                + "    }\n"
                + "}\n"
                + "Assistant tool call:\n"
                + "{\"tool\": \"write_file\", \"content\": \"public class Demo {\\n"
                + "    public static String greet(String name) {\\n"
                + "        return \\\"Hi";

        List<Integer> seq = toList(tok.encode(promptSource, false).getIds());

        // Wide suffix-copy speculator (up to 32 tokens): literal lookup misses because the trailing
        // 3-gram spans the JSON-escaped '\"' token (\\\" + H + i), which never occurred in the
        // unescaped source prompt where '\"' was a raw quote.
        NgramSpeculator spec = NgramSpeculator.withWideSuffixCopy(3, 6, 32);
        int[] literalOnly = spec.speculate(seq);
        assertEquals(0, literalOnly.length, "Literal token-ID lookup should miss across JSON escape boundary");

        int[] recovered = spec.speculate(seq, tok);
        assertTrue(recovered.length >= 6, "Expected JSON-escaped fallback to recover >=6 tokens, got " + recovered.length);
        String decoded = tok.decode(recovered, false);
        assertTrue(decoded.startsWith(", \\\" + name + \\\"!\\\";\\n    }\\n}"),
                "Recovered continuation should be properly JSON-escaped, got: " + decoded);

        // Also verify ContinuousBatchEngine.NgramBatchProposer forwards tokenizer cleanly
        ContinuousBatchEngine.NgramBatchProposer proposer = new ContinuousBatchEngine.NgramBatchProposer(3, tok);
        int[] batchProposed = proposer.propose(0, seq, seq.get(seq.size() - 1), null, 12);
        assertTrue(batchProposed.length > 0);
        assertTrue(tok.decode(batchProposed, false).startsWith(", \\\" + name"));
    }

    @Test
    void testLiteralHitSkipsJsonFallbackAndHandlesEdgeCases() {
        BoundaryShiftingTokenizer tok = new BoundaryShiftingTokenizer();

        // 1. Literal hit must short-circuit with zero tokenizer.decode calls
        List<Integer> literalSeq = toList(tok.encode("alpha beta gamma delta alpha beta gamma", false).getIds());
        NgramSpeculator spec = new NgramSpeculator(3, 4);
        int[] lit = spec.speculate(literalSeq, tok);
        assertTrue(lit.length > 0);
        assertEquals(0, tok.decodeCalls.get(), "Literal hit must not invoke tokenizer.decode");

        // 2. Closed JSON string value must NOT trigger fallback
        List<Integer> closedSeq = toList(tok.encode(
                "public class Foo {\n    int x = 1;\n}\n{\"content\": \"public class Foo {\\n\"}", false).getIds());
        assertArrayEquals(new int[0], spec.speculateJsonEscapedFallback(closedSeq, tok, 8));

        // 3. Trailing incomplete escape ('\') must safely return empty instead of corrupting escapes
        List<Integer> incompleteEscape = toList(tok.encode(
                "public class Foo {\n    int x = 1;\n}\n{\"content\": \"public class Foo {\\", false).getIds());
        assertArrayEquals(new int[0], spec.speculateJsonEscapedFallback(incompleteEscape, tok, 8));
    }

    @Test
    void testExaone4AndExaoneDeepTemplatesAndReasoningDetection() {
        assertEquals(Family.EXAONE, FamilyChatTemplates.forFamily(Family.EXAONE).family());

        List<FamilyMessage> msgs = List.of(
                FamilyMessage.system("You are EXAONE."),
                FamilyMessage.user("Solve 2+2")
        );

        // EXAONE 4.0 with thinking enabled
        String exaone4Think = FamilyChatTemplates.exaone4().apply(
                msgs, FamilyChatOptions.builder().addGenerationPrompt(true).enableThinking(true).build());
        assertEquals(
                "[|system|]You are EXAONE.[|endofturn|]\n"
                + "[|user|]Solve 2+2[|endofturn|]\n"
                + "[|assistant|]<thought>\n",
                exaone4Think);
        assertTrue(ExaoneFamilyChatTemplate.detectsReasoningTemplate(exaone4Think));

        // EXAONE 4.0 with thinking disabled emits empty closed <thought> block
        String exaone4NoThink = FamilyChatTemplates.exaone4().apply(
                msgs, FamilyChatOptions.builder().addGenerationPrompt(true).enableThinking(false).build());
        assertTrue(exaone4NoThink.endsWith("[|assistant|]<thought>\n\n</thought>\n"));

        // EXAONE Deep always opens <thought>\n even when enableThinking=false
        String exaoneDeep = FamilyChatTemplates.exaoneDeep().apply(
                msgs, FamilyChatOptions.builder().addGenerationPrompt(true).enableThinking(false).build());
        assertTrue(exaoneDeep.endsWith("[|assistant|]<thought>\n"));

        // Reasoning parser: full block, prompt-opened block, streaming unclosed block, plain text
        ExaoneFamilyChatTemplate.ParsedReasoning full = ExaoneFamilyChatTemplate.parseReasoning(
                "<thought>\n2 plus 2 equals 4.\n</thought>\nThe answer is 4.[|endofturn|]", false);
        assertTrue(full.hasReasoning());
        assertEquals("2 plus 2 equals 4.", full.getReasoning());
        assertEquals("The answer is 4.", full.getContent());

        ExaoneFamilyChatTemplate.ParsedReasoning promptOpened = ExaoneFamilyChatTemplate.parseReasoning(
                "Step 1: add.\n</thought>\n4", true);
        assertTrue(promptOpened.hasReasoning());
        assertEquals("Step 1: add.", promptOpened.getReasoning());
        assertEquals("4", promptOpened.getContent());

        ExaoneFamilyChatTemplate.ParsedReasoning streaming = ExaoneFamilyChatTemplate.parseReasoning(
                "<thought>\nStill thinking...", false);
        assertTrue(streaming.hasReasoning());
        assertEquals("Still thinking...", streaming.getReasoning());
        assertEquals("", streaming.getContent());

        ExaoneFamilyChatTemplate.ParsedReasoning plain = ExaoneFamilyChatTemplate.parseReasoning("Plain answer", false);
        assertFalse(plain.hasReasoning());
        assertEquals("Plain answer", plain.getContent());
    }
}
