/*
 * ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 * *****************************************************************************
 */
package org.nd4j.dsp.runtime;

import org.eclipse.deeplearning4j.llm.generation.SdxTextGenerationConfig;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.serde.SDZSerializer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Sampled-token contract through the public SDX text-generation API: an in-test tiny bundle
 * (vocab 8, one BSHD KV layer, no real model) opened with
 * {@code SdxRuntime.loadModel(...).createTextSession()}.
 *
 * <p>Every vocabulary id is a stop (EOS) id and {@code minNewTokens > 0}, so stop suppression in
 * the native sampler masks EVERY column of the first sampled row. {@code token_sample} returns
 * {@code V} and the native session ({@code SdxGenerationSession.cpp} sampleFromLogits) must fail
 * the generation with the no-candidate terminal, surfaced by {@link SdxTextSession} as an
 * {@link IllegalStateException}, instead of emitting token 0. The control (no suppression) emits
 * the row's real greedy winner.</p>
 *
 * <p>Graph rules this bundle satisfies (native session creation rejects otherwise): every public
 * metadata input feeds the logits (unreachable placeholders drop out of the compiled plan
 * signature); the logits output is {@code lm_logits_last} {@code [1,1,V]}; KV inputs are
 * {@code past_key_values.0.key/value} {@code [1,-1,H,D]}. Session load must converge the fixed
 * plan to REPLAYING; the control session is created and run first, so a load/convergence failure
 * surfaces there and is never mistaken for the no-candidate assertion.</p>
 */
class SdxTextSessionNoCandidateTest {
    private static final int VOCAB = 8;
    private static final String NO_CANDIDATE = "Every logit in the row is masked";

    @TempDir
    Path tempDir;

    @Test
    void fullyMaskedFirstRowFailsGenerationWithNoCandidate() throws Exception {
        Nd4j.getEnvironment();  // load the ND4J backend before the backend-neutral SDX transport
        Path bundle = writeTinyBundle(tempDir.resolve("all-stop-ids"));

        try (SdxRuntime runtime = SdxRuntime.create();
             SdxRuntime.SdxModel model = runtime.loadModel(bundle.toString(), options())) {
            // Control: no suppression - greedy picks the largest logit (id VOCAB-1), a stop id,
            // so generation ends after at most that one token and never fails.
            try (SdxTextSession session = model.createTextSession()) {
                SdxTextSession.GenerationResult result = session.generate(
                        new long[]{1}, new SdxTextSession.GenerationOptions(2), null, null);
                assertTrue(result.tokenCount() <= 1, "a stop id ends generation");
                if (result.tokenCount() == 1) {
                    assertEquals(VOCAB - 1, result.tokenIds()[0], "greedy winner of the unmasked row");
                }
            }

            // Contract: suppression masks every column (all ids are stop ids, 0 of 2 generated).
            try (SdxTextSession session = model.createTextSession()) {
                List<Long> emitted = new ArrayList<>();
                IllegalStateException e = assertThrows(IllegalStateException.class,
                        () -> session.generate(new long[]{1},
                                new SdxTextSession.GenerationOptions(2).minNewTokens(2),
                                emitted::add, null),
                        "a fully masked row must fail generation, not emit token 0");
                assertTrue(e.getMessage().contains(NO_CANDIDATE), e.getMessage());
                assertTrue(e.getMessage().contains("token_sample returned token " + VOCAB), e.getMessage());
                assertTrue(emitted.isEmpty(), "no token may reach the callback: " + emitted);
            }
        }
    }

    private static SdxRuntime.ModelOptions options() {
        return new SdxRuntime.ModelOptions()
                .backend(SdxRuntime.SDX_BACKEND_AUTO)
                .strictBackend(true)
                .allowRuntimeJit(true);
    }

    /** Writes model.sdz + text-generation.json + manifest.json for the tiny graph. */
    private static Path writeTinyBundle(Path dir) throws Exception {
        Files.createDirectories(dir);
        SameDiff graph = SameDiff.create();
        SDVariable ids = graph.placeHolder("input_ids", DataType.INT64, 1, -1);
        SDVariable mask = graph.placeHolder("_causal_mask", DataType.FLOAT, 1, 1, -1, -1);
        SDVariable positionOffset = graph.placeHolder("position_offset", DataType.INT64);
        SDVariable cachePosition = graph.placeHolder("cache_position", DataType.INT64);
        SDVariable actualLength = graph.placeHolder("actual_sequence_length", DataType.INT64);
        SDVariable key = graph.placeHolder("past_key_values.0.key", DataType.FLOAT, 1, -1, 2, 4);
        SDVariable value = graph.placeHolder("past_key_values.0.value", DataType.FLOAT, 1, -1, 2, 4);
        graph.identity("k_rope_0", key);
        graph.identity("v_heads_0", value);

        // Every public input reaches the logits with a finite contribution of exactly zero (the
        // mask is read through a comparison so -inf entries never turn into NaN).
        SDVariable touch = ids.castTo(DataType.FLOAT).sum()
                .add(positionOffset.castTo(DataType.FLOAT).sum())
                .add(cachePosition.castTo(DataType.FLOAT).sum())
                .add(actualLength.castTo(DataType.FLOAT).sum())
                .add(mask.gt(-1.0).castTo(DataType.FLOAT).sum())
                .add(key.sum())
                .add(value.sum())
                .mul(0.0);
        float[] row = new float[VOCAB];
        for (int v = 0; v < VOCAB; v++) {
            row[v] = v + 1;  // strictly increasing: greedy winner is VOCAB-1
        }
        SDVariable base = graph.constant("logit_base",
                Nd4j.create(row, new long[]{1, 1, VOCAB}, DataType.FLOAT));
        graph.identity("lm_logits_last", base.add(touch));
        graph.setOutputs(Arrays.asList("k_rope_0", "v_heads_0", "lm_logits_last"));

        List<Integer> allIds = new ArrayList<>();
        for (int v = 0; v < VOCAB; v++) {
            allIds.add(v);
        }
        SdxTextGenerationConfig.Options config = SdxTextGenerationConfig.Options.builder()
                .contextLength(16)
                .maxPrefillLength(8)
                .padId(0)
                .eosIds(allIds)
                .maxNewTokens(2)
                .minNewTokens(0)
                .temperature(0.0)
                .topK(0)
                .topP(1.0)
                .build();
        SdxTextGenerationConfig.write(graph, config, dir.resolve("text-generation.json"));
        SDZSerializer.save(graph, dir.resolve("model.sdz").toFile(), false, Collections.emptyMap());
        // Only modelPath/configPath are required; no "targets" so the session compiles the plan
        // for the loaded backend instead of looking for a prebuilt per-target plan.
        String manifest = "{\n"
                + "  \"formatVersion\": 1,\n"
                + "  \"modelPath\": \"model.sdz\",\n"
                + "  \"configPath\": \"text-generation.json\"\n"
                + "}\n";
        Files.write(dir.resolve("manifest.json"), manifest.getBytes(StandardCharsets.UTF_8));
        return dir;
    }
}
