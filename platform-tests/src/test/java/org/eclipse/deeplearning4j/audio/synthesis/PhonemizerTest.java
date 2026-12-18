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

package org.eclipse.deeplearning4j.audio.synthesis;

import org.eclipse.deeplearning4j.audio.piper.PiperTokenizer;
import org.eclipse.deeplearning4j.audio.piper.PiperVoiceConfig;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class PhonemizerTest {

    @Test
    void preservingPunctuationRetainsClauseAndSentenceMarkers() throws Exception {
        List<String> seenClauses = new ArrayList<>();
        Phonemizer mockClause = (clause, lang) -> {
            seenClauses.add(clause);
            return "PH(" + clause + ")";
        };
        Phonemizer ph = Phonemizer.preservingPunctuation(mockClause);

        String out = ph.phonemize("Hello, world! How are you? Fine \u2014 really; yes: done.", "en-us");
        assertEquals(
                "PH(Hello), PH(world)! PH(How are you)? PH(Fine), PH(really); PH(yes): PH(done).",
                out);
        assertEquals(
                List.of("Hello", "world", "How are you", "Fine", "really", "yes", "done"),
                seenClauses);
    }

    @Test
    void preservingPunctuationKeepsNumbersTimesAcronymsAndEllipsisIntact() throws Exception {
        List<String> seenClauses = new ArrayList<>();
        Phonemizer mockClause = (clause, lang) -> {
            seenClauses.add(clause);
            return "PH(" + clause + ")";
        };
        Phonemizer ph = Phonemizer.preservingPunctuation(mockClause);

        String out = ph.phonemize(
                "In the U.S.A., 1,000 items cost 3.14 at 3:30 for 10\u201320 days \u2013 wait\u2026 really?!",
                "en-us");
        assertEquals(
                "PH(In the U.S.A.), PH(1,000 items cost 3.14 at 3:30 for 10\u201320 days), PH(wait)... PH(really)?!",
                out);
        assertEquals(
                List.of("In the U.S.A.", "1,000 items cost 3.14 at 3:30 for 10\u201320 days", "wait", "really"),
                seenClauses);
    }

    @Test
    void preservingPunctuationSkipsSilentQuotesAndHandlesPunctuationOnlyInput() throws Exception {
        List<String> seenClauses = new ArrayList<>();
        Phonemizer mockClause = (clause, lang) -> {
            seenClauses.add(clause);
            return clause.replace("\"", "").replace("(", "").replace(")", "").trim();
        };
        Phonemizer ph = Phonemizer.preservingPunctuation(mockClause);

        assertEquals("Hello, she said.", ph.phonemize("\"Hello,\" she said.", "en-us"));
        assertEquals("Wait, really?", ph.phonemize("(Wait, really?)", "en-us"));
        assertEquals("", ph.phonemize("   ", "en-us"));

        seenClauses.clear();
        assertEquals("!", ph.phonemize("!", "en-us"));
        assertEquals("...", ph.phonemize("\u2026", "en-us"));
        assertTrue(seenClauses.isEmpty(), "Punctuation-only input must not invoke clause phonemizer");
    }

    @Test
    void withIpaOverridesAttachesEnglishPossessiveInsteadOfSendingBareApostropheS() throws Exception {
        List<String> baseInputs = new ArrayList<>();
        Phonemizer base = Phonemizer.preservingPunctuation((clause, lang) -> {
            baseInputs.add(clause);
            return "BASE(" + clause + ")";
        });
        Phonemizer wrapped = Phonemizer.withIpaOverrides(base);

        // Voiced vowel final -> /z/
        assertEquals(
                "min.d\u0292u\u02d0z BASE(coat), BASE(right)?",
                wrapped.phonemize("[[min.d\u0292u\u02d0]]'s coat, right?", "en-us"));
        // Curly right single quotation mark + inline markdown syntax
        assertEquals(
                "BASE(That is) min.d\u0292u\u02d0z.",
                wrapped.phonemize("That is [Min-ju](/min.d\u0292u\u02d0/)\u2019s.", "en-us"));
        // Voiceless obstruent final -> /s/ (including aspirated stop)
        assertEquals(
                "b\u0251\u02d0ks BASE(and) p\u02b0s",
                wrapped.phonemize("[[b\u0251\u02d0k]]'s and [[p\u02b0]]'s", "en-us"));
        // Sibilant final -> /ɪz/
        assertEquals(
                "k\u0279\u02c8\u026as\u026az BASE(and) d\u0292\u02c8\u028cd\u0292\u026az BASE(and) b\u0251\u02d0\u0283\u026az",
                wrapped.phonemize("[[k\u0279\u02c8\u026as]]'s and [[d\u0292\u02c8\u028cd\u0292]]'s and [[b\u0251\u02d0\u0283]]'s", "en-us"));

        for (String seen : baseInputs) {
            assertFalse(seen.startsWith("'s") || seen.startsWith("\u2019s"),
                    "Possessive 's must never be forwarded standalone to base phonemizer, saw: " + seen);
        }
    }

    @Test
    void withPronunciationReplacementsHandlesPossessiveProperNoun() throws Exception {
        PronunciationReplacer replacer = PronunciationReplacer.of(Map.of("Min-ju", "/min.d\u0292u\u02d0/"));
        Phonemizer base = Phonemizer.preservingPunctuation((clause, lang) -> "BASE(" + clause + ")");
        Phonemizer combined = Phonemizer.withPronunciationReplacements(base, replacer);

        String out = combined.phonemize("Min-ju's coat, really?", "en-us");
        assertEquals("min.d\u0292u\u02d0z BASE(coat), BASE(really)?", out);
    }

    @Test
    void espeakNgPreservesPunctuationAndPossessiveIpaOverrides() throws Exception {
        Assumptions.assumeTrue(isEspeakNgAvailable(), "espeak-ng not installed on PATH");

        Phonemizer espeak = Phonemizer.espeakNg();
        String ipa = espeak.phonemize("Hello, world! How are you? Fine \u2014 really.", "en-us");
        assertTrue(ipa.contains(","), "Expected comma preserved in IPA: " + ipa);
        assertTrue(ipa.contains("!"), "Expected exclamation preserved in IPA: " + ipa);
        assertTrue(ipa.contains("?"), "Expected question mark preserved in IPA: " + ipa);
        assertTrue(ipa.endsWith("."), "Expected final period preserved in IPA: " + ipa);
        assertFalse(ipa.contains(" ,") || ipa.contains(" !") || ipa.contains(" ?") || ipa.contains(" ."),
                "Unexpected space before punctuation in IPA: " + ipa);

        // Verify PiperTokenizer encodes preserved punctuation tokens and splits at sentence boundaries
        PiperTokenizer tokenizer = new PiperTokenizer(minimalPiperConfig());
        long[] ids = tokenizer.encodePhonemes(ipa);
        assertTrue(containsId(ids, 8), "Expected comma token ID (8) in Piper ids for: " + ipa);
        assertTrue(containsId(ids, 4), "Expected exclamation token ID (4) in Piper ids for: " + ipa);
        assertTrue(containsId(ids, 13), "Expected question mark token ID (13) in Piper ids for: " + ipa);
        assertTrue(containsId(ids, 10), "Expected period token ID (10) in Piper ids for: " + ipa);

        List<String> chunks = tokenizer.chunkPhonemes(ipa, 18);
        assertTrue(chunks.size() >= 2, "Expected PiperTokenizer to split multi-sentence IPA into chunks: " + chunks);
        assertTrue(chunks.get(0).endsWith("!") || chunks.get(0).endsWith("?") || chunks.get(0).endsWith(","),
                "Expected chunk boundary to land on preserved punctuation: " + chunks);

        // Verify pronunciation override + possessive 's does not pronounce letter "S" (ˈɛs)
        PronunciationReplacer replacer = PronunciationReplacer.of(Map.of("Min-ju", "/min.d\u0292u\u02d0/"));
        Phonemizer withGlossary = Phonemizer.withPronunciationReplacements(espeak, replacer);
        String possessiveIpa = withGlossary.phonemize("Min-ju's coat, really?", "en-us");
        assertTrue(possessiveIpa.startsWith("min.d\u0292u\u02d0z "),
                "Expected voiced possessive /z/ attached directly to override: " + possessiveIpa);
        assertFalse(possessiveIpa.contains("\u02c8\u025bs"),
                "Must not pronounce possessive 's as letter S: " + possessiveIpa);
        assertTrue(possessiveIpa.contains(",") && possessiveIpa.endsWith("?"),
                "Expected punctuation preserved alongside override: " + possessiveIpa);
    }

    private static boolean isEspeakNgAvailable() {
        try {
            Process p = new ProcessBuilder("espeak-ng", "--version")
                    .redirectErrorStream(true)
                    .start();
            return p.waitFor(5, TimeUnit.SECONDS) && p.exitValue() == 0;
        } catch (IOException | InterruptedException e) {
            if (e instanceof InterruptedException) {
                Thread.currentThread().interrupt();
            }
            return false;
        }
    }

    private static boolean containsId(long[] ids, long target) {
        for (long id : ids) {
            if (id == target) {
                return true;
            }
        }
        return false;
    }

    private static PiperVoiceConfig minimalPiperConfig() {
        Map<String, int[]> pidMap = new LinkedHashMap<>();
        pidMap.put("_", new int[]{0});
        pidMap.put("^", new int[]{1});
        pidMap.put("$", new int[]{2});
        pidMap.put(" ", new int[]{3});
        pidMap.put("!", new int[]{4});
        pidMap.put(",", new int[]{8});
        pidMap.put(".", new int[]{10});
        pidMap.put(":", new int[]{11});
        pidMap.put(";", new int[]{12});
        pidMap.put("?", new int[]{13});
        String samplePhonemes = "abcdefghijklmnopqrstuvwxyz\u0251\u0259\u025c\u026a\u0279\u028a\u02c8\u02cc\u02d0";
        int nextId = 20;
        for (int i = 0; i < samplePhonemes.length(); i++) {
            pidMap.putIfAbsent(String.valueOf(samplePhonemes.charAt(i)), new int[]{nextId++});
        }
        return new PiperVoiceConfig(
                22_050, "medium", "en-us", "espeak", 1,
                0.667f, 1.0f, 0.8f, Map.of(), pidMap, Map.of());
    }
}
