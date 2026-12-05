/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.llm.generation;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Contract tests for {@code GenerationPipeline.resolveFixedBufferMaxKvLen}: the ONE derivation of
 * the physical KV/mask envelope of a fixed-buffer plan, shared by the fixed-buffer sizing and both
 * reuse guards (one-shot and session).
 *
 * <p>Regression context:</p>
 * <ul>
 *   <li>r35: the one-shot guard computed {@code min(promptLen + maxNewTokens, kvCap)} inline while
 *       the allocator used the FULL configured envelope (expected ~4700 vs actual 8192), so reuse
 *       never fired.</li>
 *   <li>Without {@code maxKvCacheLength} the sizing took {@code max(maxPrefill, prompt + capacity)}
 *       while the guards expected {@code maxPrefill + capacity}, so every prompt shorter than
 *       maxPrefill missed and re-froze. The envelope is now prompt-independent and carries the
 *       decode window's W - 1 headroom rows.</li>
 * </ul>
 */
class FixedBufferMaxKvLenResolverTest {

    private GenerationPipelineConfig config(int maxPrefill, int kvCap) {
        return GenerationPipelineConfig.builder()
                .maxPrefillLength(maxPrefill)
                .maxKvCacheLength(kvCap)
                .build();
    }

    @Test
    void configuredEnvelopeWinsOverRequestedDecodeCapacityAndWindow() {
        // The FP&A capture profile: prefill 4352, KV envelope 8192. A request with a 4159-token
        // prompt and 256 new tokens must expect the FULL 8192 envelope, not 4159+256.
        assertEquals(8192L, GenerationPipeline.resolveFixedBufferMaxKvLen(config(4352, 8192), 256, 1));
        assertEquals(8192L, GenerationPipeline.resolveFixedBufferMaxKvLen(config(4352, 8192), 4096, 1));
        assertEquals(8192L, GenerationPipeline.resolveFixedBufferMaxKvLen(config(4352, 8192), 3833, 1));
        // The configured envelope already carries the window: the sizing clamps the decode budget
        // to kvCap - prompt - (W - 1) instead of growing the buffer.
        assertEquals(8192L, GenerationPipeline.resolveFixedBufferMaxKvLen(config(4352, 8192), 256, 4));
    }

    @Test
    void withoutConfiguredCapEnvelopeIsPrefillPlusCapacityPlusWindowHeadroom() {
        assertEquals(4352L + 512L, GenerationPipeline.resolveFixedBufferMaxKvLen(config(4352, 0), 512, 1));
        assertEquals(4096L + 128L, GenerationPipeline.resolveFixedBufferMaxKvLen(config(4096, 0), 128, 1));
        assertEquals(4352L + 512L + 3L, GenerationPipeline.resolveFixedBufferMaxKvLen(config(4352, 0), 512, 4));
        assertEquals(64L + 60L + 4L, GenerationPipeline.resolveFixedBufferMaxKvLen(config(64, 0), 60, 5));
    }

    @Test
    void envelopeCoversEveryAdmittedPromptLength() {
        // The envelope has no prompt input. It must still hold the rows the sizing needs for EVERY
        // admitted prompt (1..maxPrefill): prompt + capacity + (W - 1).
        int maxPrefill = 64;
        GenerationPipelineConfig noCap = config(maxPrefill, 0);
        for (int window = 1; window <= 5; window++) {
            for (int capacity : new int[]{0, 1, 60, 512}) {
                long envelope = GenerationPipeline.resolveFixedBufferMaxKvLen(noCap, capacity, window);
                for (int prompt = 1; prompt <= maxPrefill; prompt++) {
                    long needed = (long) prompt + capacity + (window - 1L);
                    assertTrue(envelope >= needed, "W=" + window + " capacity=" + capacity + " prompt="
                            + prompt + " needs " + needed + " rows but the envelope is " + envelope);
                }
                assertTrue(envelope >= maxPrefill, "the padded prefill must fit the envelope");
            }
        }
    }

    @Test
    void zeroDecodeCapacityStillUsesFullConfiguredEnvelope() {
        assertEquals(8192L, GenerationPipeline.resolveFixedBufferMaxKvLen(config(4352, 8192), 0, 1));
    }

    @Test
    void rejectsNonFixedBufferConfig() {
        assertThrows(IllegalArgumentException.class,
                () -> GenerationPipeline.resolveFixedBufferMaxKvLen(config(0, 8192), 256, 1));
        assertThrows(IllegalArgumentException.class,
                () -> GenerationPipeline.resolveFixedBufferMaxKvLen(config(-1, 8192), 256, 1));
    }

    @Test
    void rejectsNegativeDecodeCapacity() {
        assertThrows(IllegalArgumentException.class,
                () -> GenerationPipeline.resolveFixedBufferMaxKvLen(config(4352, 8192), -1, 1));
    }

    @Test
    void rejectsWindowBelowOneRow() {
        assertThrows(IllegalArgumentException.class,
                () -> GenerationPipeline.resolveFixedBufferMaxKvLen(config(4352, 0), 256, 0));
        assertThrows(IllegalArgumentException.class,
                () -> GenerationPipeline.resolveFixedBufferMaxKvLen(config(4352, 8192), 256, -1));
    }

    @Test
    void rejectsNullConfig() {
        assertThrows(NullPointerException.class,
                () -> GenerationPipeline.resolveFixedBufferMaxKvLen(null, 256, 1));
    }
}
