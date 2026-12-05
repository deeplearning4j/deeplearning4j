/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * {@code kernelSpecCoverageFingerprint()} (ADR-0202 Decision 6): the key the coverage sweep files its cells under,
 * which a batch-shared catalog report records so a reader can refuse a file rendered under another dispatch state.
 * It must name the sweep's inputs, read the same twice in an unchanged state, change with a dispatch-epoch input
 * ({@code allowHelpers}, CoreConfig::publishHelperConfig), and come back when that input is restored, since its hashes
 * are hashes of values.
 */
@Tag("dsp")
@Isolated("Flips the process-wide allowHelpers switch")
class KernelSpecCoverageFingerprintTest {

    private static final String ERROR = "KERNELSPEC_COVERAGE_FINGERPRINT_ERROR";

    private static String fingerprint() {
        String text = Nd4j.getNativeOps().kernelSpecCoverageFingerprint();
        assertNotNull(text, "kernelSpecCoverageFingerprint returned nothing");
        assertFalse(text.startsWith(ERROR), text);
        return text;
    }

    @Test
    void fingerprintNamesTheSweepInputsAndIsStable() {
        String text = fingerprint();
        assertTrue(text.startsWith("rows="), text);
        assertTrue(text.contains("\nengine="), "no registered lane in the fingerprint: " + text);
        assertTrue(text.contains("\ndispatch="), text);
        assertTrue(text.contains("\ninputs="), text);
        assertEquals(text, fingerprint(), "two reads of an unchanged state differ");
    }

    @Test
    void aDispatchInputChangesItAndRestoringItRestoresIt() {
        Environment environment = Nd4j.getEnvironment();
        boolean previous = environment.helpersAllowed();
        String before = fingerprint();
        try {
            environment.allowHelpers(!previous);
            assertNotEquals(before, fingerprint(),
                    "allowHelpers is a dispatch-epoch input of the coverage sweep, so flipping it must change the key");
        } finally {
            environment.allowHelpers(previous);
        }
        assertEquals(before, fingerprint(), "the key hashes values: restoring allowHelpers must restore it");
    }
}
