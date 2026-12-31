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

package org.eclipse.deeplearning4j.llm.generation.batch;

import org.eclipse.deeplearning4j.llm.generation.GenerationPipeline;
import org.eclipse.deeplearning4j.llm.generation.GenerationResult;
import org.eclipse.deeplearning4j.llm.generation.kvcache.PagedKVCache;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;

/**
 * Verifies Round 188 Task 1 BOS-token parity in {@link ContinuousBatchEngine#submit(String, int, SamplingConfig, ContinuousBatchEngine.TokenStreamCallback)}:
 * when model metadata declares {@code addBosToken=true} (e.g. Gemma-4 GGUF), {@code submit(String)}
 * applies {@link Tokenizer#ensureLeadingBos(Encoding, int, Boolean)} without double-prepending BOS,
 * and respects {@code addBosToken=false}.
 */
public class ContinuousBatchEngineBosTest {

    private static final int VOCAB = 32;
    private static final int BOS_ID = 2;
    private static final int EOS_ID = 1;

    private static Tokenizer stubTokenizer(int[] encodedIds) {
        return new Tokenizer() {
            @Override
            public Encoding encode(String text, boolean addSpecialTokens) {
                return Encoding.builder().ids(encodedIds).build();
            }

            @Override
            public String decode(int[] ids, boolean skipSpecialTokens) {
                StringBuilder sb = new StringBuilder();
                for (int id : ids) {
                    if (sb.length() > 0) sb.append(' ');
                    sb.append(id);
                }
                return sb.toString();
            }

            @Override
            public List<Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens) {
                return Collections.singletonList(encode("", addSpecialTokens));
            }

            @Override
            public List<String> decodeBatch(List<int[]> idsBatch, boolean skipSpecialTokens) {
                return Collections.singletonList("");
            }

            @Override
            public int getVocabSize() {
                return VOCAB;
            }

            @Override
            public Integer getTokenId(String token) {
                return null;
            }

            @Override
            public String getToken(int id) {
                return "tok_" + id;
            }

            @Override
            public Map<String, Integer> getVocab() {
                return Collections.emptyMap();
            }

            @Override
            public int getPadTokenId() {
                return 0;
            }

            @Override
            public int getBosTokenId() {
                return BOS_ID;
            }

            @Override
            public int getEosTokenId() {
                return EOS_ID;
            }

            @Override
            public int getUnkTokenId() {
                return 3;
            }

            @Override
            public boolean isValid() {
                return true;
            }

            @Override
            public void close() {
            }
        };
    }

    private static final class PromptCapturedSignal extends RuntimeException {
        private static final long serialVersionUID = 1L;
    }

    private static ContinuousBatchEngine.BatchStepBackend capturingBackend(AtomicReference<int[]> capturedPrompt) {
        return new ContinuousBatchEngine.BatchStepBackend() {
            @Override
            public boolean managesOwnKvState() {
                return true;
            }

            @Override
            public INDArray prefillChunk(int slotIdx, int[] chunkTokenIds, int startPosition, PagedKVCache[] layerCaches) {
                capturedPrompt.set(chunkTokenIds.clone());
                throw new PromptCapturedSignal();
            }

            @Override
            public INDArray decodeBatch(int[] activeSlots, int[] inputTokenIds, int[] positions,
                                        int bucketBatchSize, PagedKVCache[] layerCaches) {
                throw new PromptCapturedSignal();
            }
        };
    }

    private static ContinuousBatchConfig smallConfig() {
        return ContinuousBatchConfig.builder()
                .maxStreams(2)
                .maxContextLength(64)
                .blockSize(8)
                .prefillChunkSize(16)
                .availableMemoryBytesOverride(4L * 1024L * 1024L * 1024L)
                .enablePrefixSharing(false)
                .build();
    }

    @Test
    public void submitStringPrependsBosWhenMetadataRequestsAddBos() {
        AtomicReference<int[]> seen = new AtomicReference<>();
        Tokenizer tok = stubTokenizer(new int[]{10, 11, 12});
        GenerationPipeline.ModelMetadata meta = GenerationPipeline.ModelMetadata.of(
                        BOS_ID, EOS_ID, 0, Boolean.TRUE, null, Set.of(EOS_ID), Set.of(BOS_ID, EOS_ID))
                .withGeometry(64, 1, 1, 16, 1, 8, 0L, 2);

        try (ContinuousBatchEngine engine = new ContinuousBatchEngine(
                smallConfig(), capturingBackend(seen), tok, meta,
                1, 1, 8, DataType.FLOAT, Set.of(EOS_ID))) {
            CompletableFuture<GenerationResult> fut = engine.submit("hello", 2, SamplingConfig.greedy(), null);
            try {
                engine.drainAll();
            } catch (PromptCapturedSignal expected) {
                // captured in prefillChunk without requiring native Nd4j initialization
            }
            assertNotNull(seen.get(), "Backend prefillChunk must receive tokenized prompt");
            assertArrayEquals(new int[]{BOS_ID, 10, 11, 12}, seen.get(),
                    "submit(String) must prepend BOS when addBosToken=true and encode() omitted BOS");
            assertNotNull(fut);
        }
    }

    @Test
    public void submitStringDoesNotDuplicateExistingLeadingBos() {
        AtomicReference<int[]> seen = new AtomicReference<>();
        Tokenizer tok = stubTokenizer(new int[]{BOS_ID, 10, 11});
        GenerationPipeline.ModelMetadata meta = GenerationPipeline.ModelMetadata.of(
                        BOS_ID, EOS_ID, 0, Boolean.TRUE, null, Set.of(EOS_ID), Set.of(BOS_ID, EOS_ID))
                .withGeometry(64, 1, 1, 16, 1, 8, 0L, 2);

        try (ContinuousBatchEngine engine = new ContinuousBatchEngine(
                smallConfig(), capturingBackend(seen), tok, meta,
                1, 1, 8, DataType.FLOAT, Set.of(EOS_ID))) {
            CompletableFuture<GenerationResult> fut = engine.submit("hello", 2, SamplingConfig.greedy(), null);
            try {
                engine.drainAll();
            } catch (PromptCapturedSignal expected) {
                // captured in prefillChunk
            }
            assertNotNull(seen.get());
            assertArrayEquals(new int[]{BOS_ID, 10, 11}, seen.get(),
                    "submit(String) must not duplicate BOS when encode() already starts with BOS");
            assertNotNull(fut);
        }
    }

    @Test
    public void submitStringRespectsAddBosTokenFalse() {
        AtomicReference<int[]> seen = new AtomicReference<>();
        Tokenizer tok = stubTokenizer(new int[]{10, 11, 12});
        GenerationPipeline.ModelMetadata meta = GenerationPipeline.ModelMetadata.of(
                        BOS_ID, EOS_ID, 0, Boolean.FALSE, null, Set.of(EOS_ID), Set.of(BOS_ID, EOS_ID))
                .withGeometry(64, 1, 1, 16, 1, 8, 0L, 2);

        try (ContinuousBatchEngine engine = new ContinuousBatchEngine(
                smallConfig(), capturingBackend(seen), tok, meta,
                1, 1, 8, DataType.FLOAT, Set.of(EOS_ID))) {
            CompletableFuture<GenerationResult> fut = engine.submit("hello", 2, SamplingConfig.greedy(), null);
            try {
                engine.drainAll();
            } catch (PromptCapturedSignal expected) {
                // captured in prefillChunk
            }
            assertNotNull(seen.get());
            assertArrayEquals(new int[]{10, 11, 12}, seen.get(),
                    "submit(String) must not prepend BOS when metadata declares addBosToken=false");
            assertNotNull(fut);
        }
    }
}
