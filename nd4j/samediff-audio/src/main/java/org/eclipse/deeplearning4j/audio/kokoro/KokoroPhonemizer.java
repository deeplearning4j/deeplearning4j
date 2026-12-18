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

package org.eclipse.deeplearning4j.audio.kokoro;

import org.eclipse.deeplearning4j.audio.synthesis.Phonemizer;

import java.util.Objects;

/**
 * Grapheme-to-phoneme (G2P) frontend for Kokoro TTS.
 *
 * <p>Extends the shared {@link Phonemizer} contract. Callers can supply pre-phonemized IPA via
 * {@link #passthrough()}, invoke a local {@code espeak-ng} installation via {@link #espeakNg()},
 * wrap any backend with inline pronunciation overrides via {@link #withIpaOverrides(Phonemizer)},
 * or plug in a custom G2P backend.</p>
 */
@FunctionalInterface
public interface KokoroPhonemizer extends Phonemizer {

    /**
     * Treat the input string as already-phonemized IPA text.
     */
    static KokoroPhonemizer passthrough() {
        Phonemizer delegate = Phonemizer.passthrough();
        return delegate::phonemize;
    }

    /**
     * Wrap a base phonemizer to preserve inline IPA overrides verbatim while phonemizing
     * surrounding prose through {@code base}. Supports both {@code [[IPA]]} and
     * {@code [word](/IPA/)} override spans (e.g. for CJK/Korean glossary proper nouns).
     */
    static KokoroPhonemizer withIpaOverrides(Phonemizer base) {
        Phonemizer wrapped = Phonemizer.withIpaOverrides(Objects.requireNonNull(base, "base"));
        return wrapped::phonemize;
    }

    /**
     * Phonemize text via the system {@code espeak-ng} executable on {@code PATH}.
     */
    static KokoroPhonemizer espeakNg() {
        Phonemizer delegate = Phonemizer.espeakNg();
        return delegate::phonemize;
    }

    /**
     * Phonemize text via an explicit {@code espeak-ng} executable path.
     */
    static KokoroPhonemizer espeakNg(String executable) {
        Phonemizer delegate = Phonemizer.espeakNg(executable);
        return delegate::phonemize;
    }
}
