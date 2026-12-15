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

package org.eclipse.deeplearning4j.frameworks.samediff.dsp;

import org.eclipse.deeplearning4j.llm.generation.GenerationPipeline;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig;
import org.eclipse.deeplearning4j.llm.generation.GenerationRuntimeBudget;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KvCacheStrategy;
import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.AutoFitAdmissionPlanner;
import org.nd4j.autodiff.samediff.execution.PipelinedDecodeFeedbackController;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end integration tests verifying runtime wiring of:
 * <ul>
 *   <li>{@link AutoFitAdmissionPlanner} inside {@link GenerationRuntimeBudget} and {@link GenerationPipeline#create}</li>
 *   <li>{@link PipelinedDecodeFeedbackController} inside {@link GenerationPipeline}</li>
 * </ul>
 */
class DspRuntimeIntegrationsTest {

    private static final long GIB = 1024L * 1024L * 1024L;

    private static GenerationPipeline.ModelMetadata modelMeta(
            int declaredCtx, int layers, int attnLayers, long hidden, int kvHeads, int headDim, long weightBytes) {
        return GenerationPipeline.ModelMetadata.of(1, 2, 0, Boolean.TRUE, null,
                        Collections.singleton(2), Collections.singleton(1))
                .withGeometry(declaredCtx, layers, attnLayers, hidden, kvHeads, headDim, weightBytes, 2);
    }

    private static SameDiff minimalDecoderGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, 1, -1);
        SDVariable embedTable = sd.var("model.embed_tokens.weight", Nd4j.ones(DataType.FLOAT, 16, 8));
        SDVariable embedded = sd.gather("embedded", embedTable, inputIds, 0);
        SDVariable lmHead = sd.var("lm_head.weight", Nd4j.ones(DataType.FLOAT, 8, 16));
        sd.linalg().mmul("logits", embedded, lmHead);
        sd.setOutputs("logits");
        return sd;
    }

    private static Tokenizer minimalTokenizer() {
        return new Tokenizer() {
            @Override
            public Encoding encode(String text, boolean addSpecialTokens) {
                return Encoding.builder()
                        .ids(new int[]{1, 3, 4})
                        .tokens(new String[]{"<bos>", "hi", "there"})
                        .attentionMask(new int[]{1, 1, 1})
                        .build();
            }

            @Override
            public List<Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens) {
                List<Encoding> out = new ArrayList<>();
                for (String t : texts) {
                    out.add(encode(t, addSpecialTokens));
                }
                return out;
            }

            @Override
            public String decode(int[] ids, boolean skipSpecialTokens) {
                return Arrays.toString(ids);
            }

            @Override
            public List<String> decodeBatch(List<int[]> idsBatch, boolean skipSpecialTokens) {
                List<String> out = new ArrayList<>();
                for (int[] ids : idsBatch) {
                    out.add(decode(ids, skipSpecialTokens));
                }
                return out;
            }

            @Override
            public int getVocabSize() {
                return 16;
            }

            @Override
            public Integer getTokenId(String token) {
                return 3;
            }

            @Override
            public String getToken(int id) {
                return "tok_" + id;
            }

            @Override
            public Map<String, Integer> getVocab() {
                Map<String, Integer> v = new HashMap<>();
                for (int i = 0; i < 16; i++) {
                    v.put("tok_" + i, i);
                }
                return v;
            }

            @Override
            public int getPadTokenId() {
                return 0;
            }

            @Override
            public int getBosTokenId() {
                return 1;
            }

            @Override
            public int getEosTokenId() {
                return 2;
            }

            @Override
            public int getUnkTokenId() {
                return 0;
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

    @Test
    @DisplayName("GenerationRuntimeBudget attaches AutoFitAdmissionPlanner receipt and fails closed on impossible fixed budget")
    void runtimeBudgetAttachesAdmissionReceiptAndFailsClosed() {
        GenerationPipeline.ModelMetadata meta = modelMeta(131072, 32, 32, 4096, 8, 128, 5L * GIB);

        // Fitting 24 GiB host -> admitted with positive headroom
        GenerationRuntimeBudget.RuntimeEnvelope fitting = GenerationRuntimeBudget.plan(
                meta, KvCacheStrategy.STATIC, 0, 3, 24L * GIB, true, 0, 0, 0, true);
        AutoFitAdmissionPlanner.AdmissionReceipt fitReceipt = fitting.getAdmissionReceipt();
        assertNotNull(fitReceipt, "RuntimeEnvelope must attach AutoFitAdmissionPlanner receipt");
        assertTrue(fitReceipt.isAdmitted(), "24 GiB host must admit 5 GiB model: " + fitReceipt.getRefusalReason());
        assertTrue(fitReceipt.getHeadroomBytes() >= 0L);

        // Impossible fixed 131K context on 4 GiB host -> refused without shrinking override
        GenerationRuntimeBudget.RuntimeEnvelope impossible = GenerationRuntimeBudget.plan(
                meta, KvCacheStrategy.STATIC, 0, 3, 4L * GIB, true, 0, 131072, 0, true);
        AutoFitAdmissionPlanner.AdmissionReceipt failReceipt = impossible.getAdmissionReceipt();
        assertNotNull(failReceipt);
        assertFalse(failReceipt.isAdmitted(), "Impossible fixed 131K context on 4 GiB must fail closed");
        assertNotNull(failReceipt.getRefusalReason());
    }

    @Test
    @DisplayName("GenerationPipeline enforces failClosedMemoryAdmission and runs PipelinedDecodeFeedbackController")
    void generationPipelineEnforcesFailClosedAdmissionAndRunsPipelinedDecode() throws Exception {
        // 1. Fail-closed admission refusal on impossible manual KV length (512M tokens)
        GenerationPipeline.ModelMetadata hugeKvMeta = modelMeta(131072, 32, 32, 4096, 8, 128, 0L);
        try (SameDiff decoder = minimalDecoderGraph();
             Tokenizer tokenizer = minimalTokenizer()) {
            GenerationPipelineConfig impossibleCfg = GenerationPipelineConfig.builder()
                    .decoder(decoder)
                    .tokenizer(tokenizer)
                    .modelMetadata(hugeKvMeta)
                    .maxKvCacheLength(500_000_000)
                    .failClosedMemoryAdmission(true)
                    .graphOptimizerEnabled(false)
                    .build();
            IllegalStateException ex = assertThrows(IllegalStateException.class,
                    () -> GenerationPipeline.create(impossibleCfg));
            assertTrue(ex.getMessage().contains("Fail-closed memory admission refused"),
                    "Unexpected message: " + ex.getMessage());
        }

        // 2. Fitting config succeeds, exposes admission receipt, and runs multi-lane pipelined decode with rollback
        GenerationPipeline.ModelMetadata smallMeta = modelMeta(4096, 2, 2, 8, 2, 4, 1024L * 1024L);
        try (SameDiff decoder = minimalDecoderGraph();
             Tokenizer tokenizer = minimalTokenizer()) {
            GenerationPipelineConfig cfg = GenerationPipelineConfig.builder()
                    .decoder(decoder)
                    .tokenizer(tokenizer)
                    .modelMetadata(smallMeta)
                    .maxKvCacheLength(2048)
                    .failClosedMemoryAdmission(true)
                    .decodePipelineDepth(3)
                    .graphOptimizerEnabled(false)
                    .build();
            try (GenerationPipeline pipeline = GenerationPipeline.create(cfg)) {
                assertNotNull(pipeline.getAdmissionReceipt());
                assertTrue(pipeline.getAdmissionReceipt().isAdmitted());

                List<PipelinedDecodeFeedbackController.LaneSpec> lanes = Arrays.asList(
                        new PipelinedDecodeFeedbackController.LaneSpec(10, 4, 4, 8, 99, 1L),
                        new PipelinedDecodeFeedbackController.LaneSpec(20, 4, 4, 4, 99, 2L)
                );

                // Deterministic token stream: lane 0 hits stop=99 at kvPos 6 (step 2), lane 1 hits maxTokens=4
                int[] lane0Seq = new int[]{11, 12, 99, 13, 14, 15, 16, 17};
                int[] lane1Seq = new int[]{21, 22, 23, 24, 25, 26};
                Map<Integer, Integer> rolledBackKv = new HashMap<>();

                PipelinedDecodeFeedbackController.StepBackend backend = new PipelinedDecodeFeedbackController.StepBackend() {
                    @Override
                    public int[] submitStep(boolean[] activeMask, int[] kvPositions, int[] rngPositions) {
                        int[] out = new int[2];
                        if (activeMask[0]) {
                            int idx = Math.min(lane0Seq.length - 1, Math.max(0, kvPositions[0] - 4));
                            out[0] = lane0Seq[idx];
                        }
                        if (activeMask[1]) {
                            int idx = Math.min(lane1Seq.length - 1, Math.max(0, kvPositions[1] - 4));
                            out[1] = lane1Seq[idx];
                        }
                        return out;
                    }

                    @Override
                    public void rollbackLane(int lane, int targetKvPos, int targetRngPos) {
                        rolledBackKv.put(lane, targetKvPos);
                    }
                };

                // Run depth=1 baseline vs configured depth=3 through GenerationPipeline
                List<PipelinedDecodeFeedbackController.CommittedToken> syncTokens =
                        pipeline.runPipelinedDecode(lanes, 1, backend);
                rolledBackKv.clear();
                List<PipelinedDecodeFeedbackController.CommittedToken> pipelinedTokens =
                        pipeline.runPipelinedDecode(lanes, backend);

                assertEquals(syncTokens.size(), pipelinedTokens.size(),
                        "Pipelined decode must commit exact same token count as synchronous depth=1");
                for (int i = 0; i < syncTokens.size(); i++) {
                    assertEquals(syncTokens.get(i).getLane(), pipelinedTokens.get(i).getLane());
                    assertEquals(syncTokens.get(i).getToken(), pipelinedTokens.get(i).getToken());
                }
                assertNotNull(pipeline.getLastPipelinedDecodeStats());
                assertTrue(pipeline.getLastPipelinedDecodeStats().getOverrunRollbacks() > 0,
                        "Pipeline depth=3 must exercise deterministic overrun rollback");
                assertEquals(Integer.valueOf(7), rolledBackKv.get(0),
                        "Lane 0 must roll back to exact stop-token kvPos (4 + 3 = 7)");
                assertEquals(Integer.valueOf(8), rolledBackKv.get(1),
                        "Lane 1 must roll back to exact maxTokens kvPos (4 + 4 = 8)");
            }
        }
    }
}
