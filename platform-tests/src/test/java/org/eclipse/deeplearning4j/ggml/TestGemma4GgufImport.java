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

package org.eclipse.deeplearning4j.ggml;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader.DownloadResult;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader.LLMModel;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader.QuantType;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.ggml.GGMLModelImport;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.BaseNd4jTestWithBackends;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Gemma 4 GGUF model download and import (gemma-4-E2B-it Q4_K_M, ~3.1 GB).
 *
 * These tests fetch and import a full model, so they are tagged as downloads / large resources /
 * long-running and live apart from the Gemma 4 op tests (TestGemma4Ops), which run on small
 * synthetic tensors. Default CI excludes these tags.
 *
 * Run examples:
 *   cd platform-tests && mvn test -Dbackend.artifactId=nd4j-native -Dtest=TestGemma4GgufImport 2>&1 | tee /tmp/gemma-import.log
 *   cd platform-tests && mvn test -Dbackend.artifactId=nd4j-native -Dtest=TestGemma4GgufImport#testGemmaGGUFImport 2>&1 | tee /tmp/gemma-import.log
 */
@Slf4j
@NativeTag
@Tag(TagNames.SAMEDIFF)
@Tag(TagNames.DOWNLOADS)
@Tag(TagNames.LARGE_RESOURCES)
@Tag(TagNames.LONG_TEST)
public class TestGemma4GgufImport extends BaseNd4jTestWithBackends {

    @Override
    public char ordering() {
        return 'c';
    }

    @Test
    @DisplayName("Gemma 4 GGUF Import: download + import smallest Gemma 4 model")
    public void testGemmaGGUFImport() throws Exception {
        // Download smallest Gemma 4 model (gemma-4-E2B-it Q4_K_M, ~3.1GB)
        LLMModel gemmaModel = LLMModel.GEMMA4_E2B;
        QuantType quant = QuantType.Q4_K_M;

        log.info("Downloading {} with {} quantization...", gemmaModel.getName(), quant);
        long t0 = System.currentTimeMillis();
        DownloadResult downloadResult = LLMModelDownloader.download(gemmaModel, quant);
        long downloadMs = System.currentTimeMillis() - t0;

        assertTrue(downloadResult.getModelFile().exists(),
                "Model file not found: " + downloadResult.getModelFile());
        assertTrue(downloadResult.getModelFile().length() > 0, "Model file is empty");
        log.info("Downloaded: {} ({} bytes) in {}ms (cached={})",
                downloadResult.getModelFile().getName(),
                downloadResult.getFileSizeBytes(),
                downloadMs, !downloadResult.isDownloadedNow());

        // Import GGUF → SameDiff with FP16 to avoid memory blow-up
        log.info("Importing GGUF model...");
        t0 = System.currentTimeMillis();
        ConversionOptions options = ConversionOptions.builder()
                .quantizationMode(ConversionOptions.QuantizationMode.DEQUANTIZE_TO_FLOAT16)
                .build();
        SameDiff model = GGMLModelImport.importModel(
                downloadResult.getModelFile().getAbsolutePath(), options);
        long importMs = System.currentTimeMillis() - t0;

        assertNotNull(model, "Imported model must not be null");
        int opCount = model.ops() != null ? model.ops().length : 0;
        int varCount = model.variables().size();
        log.info("Import: {}ms, {} ops, {} variables", importMs, opCount, varCount);

        assertTrue(opCount > 0, "Imported model should have ops");
        assertTrue(varCount > 0, "Imported model should have variables");

        // Inspect model metadata
        GGMLMetadata metadata = GGMLModelImport.inspectModel(
                downloadResult.getModelFile().getAbsolutePath());
        assertNotNull(metadata, "Metadata must not be null");
        log.info("Architecture: {}", metadata.getArchitecture());
        log.info("Num layers: {}", metadata.getNumLayers());
        log.info("Hidden size: {}", metadata.getHiddenSize());
        log.info("Num attention heads: {}", metadata.getNumAttentionHeads());
        log.info("Vocab size: {}", metadata.getVocabSize());

        // Verify it's a Gemma model
        String arch = metadata.getArchitecture();
        assertNotNull(arch, "Architecture metadata must be present");
        assertTrue(arch.toLowerCase().contains("gemma"),
                "Architecture should be gemma, got: " + arch);

        model.close();
        log.info("Gemma GGUF import test passed");
    }

    @Test
    @DisplayName("Gemma 4 GGUF Import: download only (verify cache)")
    public void testGemmaGGUFDownload() throws Exception {
        LLMModel gemmaModel = LLMModel.GEMMA4_E2B;
        QuantType quant = QuantType.Q4_K_M;

        log.info("Downloading {} with {} quantization...", gemmaModel.getName(), quant);
        DownloadResult result = LLMModelDownloader.download(gemmaModel, quant);

        assertTrue(result.getModelFile().exists(), "Model file should exist");
        assertTrue(result.getFileSizeBytes() > 100_000_000, "Model file should be > 100MB");

        log.info("Model file: {} ({} MB)",
                result.getModelFile().getAbsolutePath(),
                result.getFileSizeBytes() / (1024 * 1024));

        // Verify URL generation
        String expectedUrl = "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf";
        assertEquals(expectedUrl, gemmaModel.getUrl(quant), "URL generation must be correct");

        // Second download should be cached
        long t0 = System.currentTimeMillis();
        DownloadResult cached = LLMModelDownloader.download(gemmaModel, quant);
        long cachedMs = System.currentTimeMillis() - t0;

        assertFalse(cached.isDownloadedNow(), "Second download should be from cache");
        assertTrue(cachedMs < 1000, "Cached download should be < 1 second, was " + cachedMs + "ms");
    }
}
