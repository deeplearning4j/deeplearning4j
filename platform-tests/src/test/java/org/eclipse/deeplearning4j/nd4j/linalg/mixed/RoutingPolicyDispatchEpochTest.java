/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import java.nio.charset.StandardCharsets;
import java.util.function.Consumer;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.BeforeAll;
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
 * ADR-0168 section 3: the per-op routing policy (ADR-0167's three levels) is a dispatch-epoch input. Its owner,
 * RoutingPolicy, reports every level's rule text at initialization and on every setText/clear, so each key that
 * folds the dispatch fingerprint (the native plan cache, segment and disk identities, the coverage sweep's cells)
 * moves with a rule change and returns with its removal. The ROUTING_POLICY hash in
 * {@code kernelSpecCoverageFingerprint()}'s {@code inputs=} line must be FNV-1a over DispatchEpoch's canonical text,
 * {@code <component>=<bytes>:<value>;} for eagerHelper, dspGraphLane and dspLaneRoute in that order, of the three
 * levels' current text, including before anything in this JVM set a rule: an unset policy reads {@code ""}, never
 * the not-yet-reported {@code "?"}.
 */
@Tag("dsp")
@Isolated("Sets and clears the process-wide per-op routing policy")
class RoutingPolicyDispatchEpochTest {

    private static final String ERROR = "KERNELSPEC_COVERAGE_FINGERPRINT_ERROR";
    private static final Pattern ROUTING_INPUT = Pattern.compile("ROUTING_POLICY=([0-9a-f]{16});");

    private static String initialRoutingHash;
    private static String initialExpectedHash;

    @BeforeAll
    static void readTheInitialRoutingInput() {
        // Surefire forks a fresh JVM per class: nothing in this one has set a rule yet.
        initialRoutingHash = routingHash(fingerprint());
        initialExpectedHash = expectedRoutingHash(Nd4j.getEnvironment());
    }

    @Test
    void anUntouchedPolicyReportsItsLevelsAtInitialization() {
        assertEquals(initialExpectedHash, initialRoutingHash,
                "before any rule was set, the ROUTING_POLICY input must be the hash of the levels' current text (an "
                        + "unset level reports \"\"), not DispatchEpoch's not-yet-reported \"?\"");
    }

    @Test
    void anEagerHelperRuleMovesTheEpochAndItsRemovalRestoresIt() {
        Environment env = Nd4j.getEnvironment();
        assertRuleMovesTheEpoch("nd4j.helpers.opPriority", env::opHelperPriority, env::setOpHelperPriority,
                "declarable/matmul=native");
    }

    @Test
    void aGraphLaneRuleMovesTheEpochAndItsRemovalRestoresIt() {
        Environment env = Nd4j.getEnvironment();
        assertRuleMovesTheEpoch("nd4j.dsp.opBackendPriority", env::dspOpBackendPriority, env::setDspOpBackendPriority,
                "declarable/matmul=native");
    }

    @Test
    void aLaneRouteRuleMovesTheEpochAndItsRemovalRestoresIt() {
        Environment env = Nd4j.getEnvironment();
        assertRuleMovesTheEpoch("nd4j.dsp.opLaneRoute", env::dspOpLaneRoute, env::setDspOpLaneRoute,
                "declarable/add=translated");
    }

    private static void assertRuleMovesTheEpoch(String level, Supplier<String> current, Consumer<String> set,
                                                String rule) {
        Environment env = Nd4j.getEnvironment();
        String previous = current.get();
        try {
            set.accept("");
            String unset = fingerprint();
            assertEquals(expectedRoutingHash(env), routingHash(unset), level + ": cleared");

            set.accept(rule);
            assertEquals(rule, current.get(), level);
            String withRule = fingerprint();
            assertEquals(expectedRoutingHash(env), routingHash(withRule), level + ": rule '" + rule + "'");
            assertNotEquals(unset, withRule,
                    level + ": a rule is a dispatch-epoch input, so setting one must change the coverage fingerprint");

            set.accept("");
            assertEquals(unset, fingerprint(),
                    level + ": the epoch hashes values, so removing the rule must restore the fingerprint");
        } finally {
            set.accept(previous == null ? "" : previous);
        }
    }

    private static String fingerprint() {
        String text = Nd4j.getNativeOps().kernelSpecCoverageFingerprint();
        assertNotNull(text, "kernelSpecCoverageFingerprint returned nothing");
        assertFalse(text.startsWith(ERROR), text);
        return text;
    }

    private static String routingHash(String fingerprint) {
        int inputs = fingerprint.indexOf("\ninputs=");
        assertTrue(inputs >= 0, "no inputs= line: " + fingerprint);
        Matcher matcher = ROUTING_INPUT.matcher(fingerprint.substring(inputs));
        assertTrue(matcher.find(), "no ROUTING_POLICY input: " + fingerprint);
        return matcher.group(1);
    }

    /** DispatchEpoch's ROUTING_POLICY hash of the three levels' current text (DispatchEpoch.cpp reportComponent). */
    private static String expectedRoutingHash(Environment env) {
        String canonical = component("eagerHelper", env.opHelperPriority())
                + component("dspGraphLane", env.dspOpBackendPriority())
                + component("dspLaneRoute", env.dspOpLaneRoute());
        long hash = 0xcbf29ce484222325L;
        for (byte b : canonical.getBytes(StandardCharsets.UTF_8)) {
            hash ^= (b & 0xff);
            hash *= 0x100000001b3L;
        }
        return String.format("%016x", hash);
    }

    private static String component(String name, String value) {
        String text = value == null ? "" : value;
        return name + "=" + text.getBytes(StandardCharsets.UTF_8).length + ":" + text + ";";
    }
}
