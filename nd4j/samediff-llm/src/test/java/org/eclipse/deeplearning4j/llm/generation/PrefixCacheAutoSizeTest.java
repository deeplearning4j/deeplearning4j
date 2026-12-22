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

package org.eclipse.deeplearning4j.llm.generation;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class PrefixCacheAutoSizeTest {

    private static final long MIB = 1024L * 1024L;
    private static final long GIB = 1024L * MIB;

    @Test
    void highVramFullAttentionScalesUpTo4GiBCap() {
        // Spark GB10 + 52-layer 30B dense model: 42 GiB available post-weights, 6.5 GiB KV, 2 GiB act -> 33.5 GiB headroom.
        GenerationRuntimeBudget.RuntimeEnvelope envelope = new GenerationRuntimeBudget.RuntimeEnvelope(
                1048576, 126976, 131072, 2048,
                52L * GIB, (long) (6.5 * GIB), 2L * GIB, 42L * GIB,
                GenerationRuntimeBudget.SizingMode.AUTO, "test-spark");

        long budget = GenerationPipeline.resolvePrefixCacheDefaultBytes(envelope);
        assertEquals(4L * GIB, budget,
                "High-VRAM full-attention model must scale prefix cache up to 4 GiB, not starve at 128 MiB");
    }

    @Test
    void midVramHostRespectsQuarterHeadroom() {
        // 4.5 GiB available, 2 GiB KV + 512 MiB act = 2.5 GiB working -> 2 GiB headroom -> headroom/4 = 512 MiB.
        GenerationRuntimeBudget.RuntimeEnvelope envelope = new GenerationRuntimeBudget.RuntimeEnvelope(
                32768, 15360, 16384, 512,
                10L * GIB, 2L * GIB, 512L * MIB, 4L * GIB + 512L * MIB,
                GenerationRuntimeBudget.SizingMode.AUTO, "test-mid");

        long budget = GenerationPipeline.resolvePrefixCacheDefaultBytes(envelope);
        assertEquals(512L * MIB, budget,
                "Mid-VRAM host with 2 GiB headroom must allocate headroom/4 = 512 MiB");
    }

    @Test
    void constrainedHostClampsTo64MiBFloor() {
        // 448 MiB available, 256 MiB KV + 64 MiB act = 320 MiB working -> 128 MiB headroom -> clamped to 64 MiB floor.
        GenerationRuntimeBudget.RuntimeEnvelope envelope = new GenerationRuntimeBudget.RuntimeEnvelope(
                8192, 3072, 4096, 256,
                2L * GIB, 256L * MIB, 64L * MIB, 448L * MIB,
                GenerationRuntimeBudget.SizingMode.AUTO, "test-constrained");

        long budget = GenerationPipeline.resolvePrefixCacheDefaultBytes(envelope);
        assertEquals(64L * MIB, budget);
    }

    @Test
    void smallKvHybridModelCapsAt512MiBStandardCeiling() {
        // Hybrid GDN model with small 256 MiB KV envelope even on high-VRAM host.
        GenerationRuntimeBudget.RuntimeEnvelope envelope = new GenerationRuntimeBudget.RuntimeEnvelope(
                131072, 61440, 65536, 2048,
                16L * GIB, 256L * MIB, 512L * MIB, 40L * GIB,
                GenerationRuntimeBudget.SizingMode.AUTO, "test-hybrid");

        long budget = GenerationPipeline.resolvePrefixCacheDefaultBytes(envelope);
        assertEquals(512L * MIB, budget);
    }
}
