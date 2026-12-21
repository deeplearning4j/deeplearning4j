/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.llm.generation;

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.lang.reflect.Proxy;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class GenerationPipelineOutputCleanupTest {

    private static final class FakeArray {
        final AtomicBoolean closed = new AtomicBoolean(false);
        final AtomicInteger closeCalls = new AtomicInteger(0);
        final INDArray proxy;

        FakeArray() {
            this.proxy = (INDArray) Proxy.newProxyInstance(
                    INDArray.class.getClassLoader(),
                    new Class<?>[]{INDArray.class},
                    (p, method, args) -> {
                        switch (method.getName()) {
                            case "wasClosed":
                                return closed.get();
                            case "close":
                                closed.set(true);
                                closeCalls.incrementAndGet();
                                return null;
                            case "hashCode":
                                return System.identityHashCode(p);
                            case "equals":
                                return p == (args != null && args.length == 1 ? args[0] : null);
                            case "toString":
                                return "FakeINDArray@" + Integer.toHexString(System.identityHashCode(p));
                            default:
                                throw new UnsupportedOperationException(method.getName());
                        }
                    });
        }
    }

    @Test
    void closeOutputsExceptClosesUnretainedPrefixAndKvOutputsWhileKeepingDonors() {
        FakeArray kvKey = new FakeArray();
        FakeArray kvVal = new FakeArray();
        FakeArray gdnOut = new FakeArray();
        FakeArray gdnPrefix = new FakeArray();
        FakeArray convPrefix = new FakeArray();
        FakeArray targetHidden = new FakeArray();
        FakeArray alreadyClosed = new FakeArray();
        alreadyClosed.proxy.close();

        Map<String, INDArray> decodeOutputs = new LinkedHashMap<>();
        decodeOutputs.put("k_rope_3", kvKey.proxy);
        decodeOutputs.put("v_heads_3", kvVal.proxy);
        decodeOutputs.put("gdn_state_out_0", gdnOut.proxy);
        decodeOutputs.put("gdn_state_prefix_0", gdnPrefix.proxy);
        decodeOutputs.put("conv_state_prefix_0", convPrefix.proxy);
        decodeOutputs.put("target_hidden_states", targetHidden.proxy);
        decodeOutputs.put("lm_logits", alreadyClosed.proxy);

        GenerationPipeline.closeOutputsExcept(
                decodeOutputs,
                Arrays.asList(gdnOut.proxy, targetHidden.proxy));

        assertTrue(kvKey.closed.get(), "k_rope output must be closed");
        assertTrue(kvVal.closed.get(), "v_heads output must be closed");
        assertTrue(gdnPrefix.closed.get(), "gdn_state_prefix output must be closed to avoid ~736 MB/turn leak");
        assertTrue(convPrefix.closed.get(), "conv_state_prefix output must be closed to avoid per-turn leak");
        assertFalse(gdnOut.closed.get(), "retained recurrent copy donor must stay open");
        assertFalse(targetHidden.closed.get(), "retained MTP target hidden state must stay open");
        assertEquals(1, alreadyClosed.closeCalls.get(), "already-closed outputs must not be double-closed");
    }

    @Test
    void closeOutputsExceptWithEmptyKeptClosesAllOutputs() {
        FakeArray prefix = new FakeArray();
        FakeArray kv = new FakeArray();
        Map<String, INDArray> outputs = new LinkedHashMap<>();
        outputs.put("gdn_state_prefix_0", prefix.proxy);
        outputs.put("k_rope_3", kv.proxy);

        GenerationPipeline.closeOutputsExcept(outputs, Collections.emptyList());

        assertTrue(prefix.closed.get());
        assertTrue(kv.closed.get());
    }

    @Test
    void resolvedStreamChunkTokensUsesSpeculativeDefaultAndRespectsOverride() {
        String prev = System.getProperty(GenerationPipeline.STREAM_CHUNK_TOKENS_PROP);
        try {
            System.clearProperty(GenerationPipeline.STREAM_CHUNK_TOKENS_PROP);
            assertEquals(GenerationPipeline.DEFAULT_STREAM_CHUNK_TOKENS,
                    GenerationPipeline.resolvedStreamChunkTokens(192, 0));
            assertEquals(GenerationPipeline.DEFAULT_SPECULATIVE_STREAM_CHUNK_TOKENS,
                    GenerationPipeline.resolvedStreamChunkTokens(192, 4));
            assertEquals(12, GenerationPipeline.resolvedStreamChunkTokens(12, 4));

            System.setProperty(GenerationPipeline.STREAM_CHUNK_TOKENS_PROP, "20");
            assertEquals(20, GenerationPipeline.resolvedStreamChunkTokens(192, 4));
            assertEquals(20, GenerationPipeline.resolvedStreamChunkTokens(192, 0));
        } finally {
            if (prev == null) {
                System.clearProperty(GenerationPipeline.STREAM_CHUNK_TOKENS_PROP);
            } else {
                System.setProperty(GenerationPipeline.STREAM_CHUNK_TOKENS_PROP, prev);
            }
        }
    }
}
