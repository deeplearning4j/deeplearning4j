/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.llm.generation;

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.*;

/** Pure admission tests: no model, device allocation, or native decode is needed. */
class TestGenerationPipelinePrefillCapacity {
    private static GenerationPipelineConfig fixedConfig() {
        return GenerationPipelineConfig.builder().maxPrefillLength(512).chatTemplate("template").build();
    }

    @Test
    void acceptsWithinAndEqualBoundary() {
        GenerationPipelineConfig config = fixedConfig();
        assertDoesNotThrow(() -> GenerationPipeline.requirePrefillCapacity(config, 1));
        assertDoesNotThrow(() -> GenerationPipeline.requirePrefillCapacity(config, 511));
        assertDoesNotThrow(() -> GenerationPipeline.requirePrefillCapacity(config, 512));
        assertEquals(512, config.getMaxPrefillLength());
    }

    @Test
    void rejectsOversizedInsteadOfTruncatingOrGrowingCapacity() {
        GenerationPipelineConfig config = fixedConfig();
        for (int length : new int[]{513, 1264}) {
            IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
                    () -> GenerationPipeline.requirePrefillCapacity(config, length));
            assertTrue(error.getMessage().contains(Integer.toString(length)));
            assertTrue(error.getMessage().contains("maxPrefillLength=512"));
        }
        assertEquals(512, config.getMaxPrefillLength());
    }

    @Test
    void dynamicPrefillHasNoFixedBufferLimit() {
        GenerationPipelineConfig config = GenerationPipelineConfig.builder().maxPrefillLength(0).build();
        assertDoesNotThrow(() -> GenerationPipeline.requirePrefillCapacity(config, 1264));
    }

    @Test
    void textAndSessionRejectBeforeDeviceOrStateAccess() throws Exception {
        int[] ids = new int[1264];
        ids[0] = 17;
        // Decoder deliberately absent: admission must happen before device access.
        GenerationPipeline pipeline = admissionOnlyPipeline(new StrictStubTokenizer(ids));
        assertThrows(IllegalArgumentException.class, () -> pipeline.generate("prompt", 1));
        assertThrows(IllegalArgumentException.class, () -> pipeline.startSession("prompt", 1));
        assertThrows(IllegalArgumentException.class, () -> pipeline.generateStream("prompt", 1, s -> fail()));
        assertEquals(1264, ids.length);
        assertEquals(17, ids[0]);
    }

    @Test
    void embeddingPromptRejectsBeforeReadingOrSlicingEmbeddings() throws Exception {
        GenerationPipeline pipeline = admissionOnlyPipeline(new StrictStubTokenizer());
        // Null embeddings: any read or slice before the prompt-id admission check would raise a
        // NullPointerException instead of the expected IllegalArgumentException.
        INDArray embeddings = null;
        assertThrows(IllegalArgumentException.class, () -> pipeline.generate(embeddings, new int[1264], 1));
    }

    @Test
    void oversizedEmbeddingSequenceAlsoRejectsBeforeNativeWork() throws Exception {
        GenerationPipeline pipeline = admissionOnlyPipeline(new StrictStubTokenizer());
        // Real (tiny) array whose sequence axis exceeds capacity. The pipeline has no decoder,
        // so any native work before the embedding-length admission check would fail with a
        // NullPointerException rather than the expected IllegalArgumentException.
        try (INDArray embeddings = Nd4j.create(DataType.FLOAT, 1, 1264, 1)) {
            assertEquals(1264L, embeddings.size(1));
            assertThrows(IllegalArgumentException.class, () -> pipeline.generate(embeddings, new int[512], 1));
        }
    }

    /** Admission-only pipeline: no decoder, so anything past admission cannot reach a device. */
    private static GenerationPipeline admissionOnlyPipeline(StrictStubTokenizer tokenizer) {
        return GenerationPipeline.forTesting(null, tokenizer, ModelIOConfig.builder().build(), fixedConfig());
    }
}
