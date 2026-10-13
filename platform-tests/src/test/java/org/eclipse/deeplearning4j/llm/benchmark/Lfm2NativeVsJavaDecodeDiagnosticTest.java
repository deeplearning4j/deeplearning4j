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

package org.eclipse.deeplearning4j.llm.benchmark;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader.DownloadResult;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader.LLMModel;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader.QuantType;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipeline;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig;
import org.eclipse.deeplearning4j.llm.generation.GenerationResult;
import org.eclipse.deeplearning4j.llm.generation.constraint.ConstraintConfig;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.tokenizer.HuggingFaceTokenizer;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.eclipse.deeplearning4j.model.benchmark.BenchmarkConfig;
import org.eclipse.deeplearning4j.model.benchmark.BenchmarkConfigApplier;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.ggml.GGMLModelImport;
import org.nd4j.ggml.convert.ConversionOptions;

import java.io.File;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * ADR-0123 Phase 0 / LFM2 CUDA decode regression (P0) discriminator D1.
 *
 * <p>{@code TestLLMBenchmarkSuite#testReferencePromptAccuracy} (proc-573) showed LFM2-350M-Extract
 * producing config-invariant gibberish partway through an otherwise syntactically valid JSON
 * prefix when decoded through {@code GenerationPipeline}'s GGUF in-graph-KV path, which always
 * dispatches to the native {@code autoregressive_decode} C++/CUDA op
 * ({@code AUTOREGRESSIVE_DECODE_CUDA}) unless {@code SamplingConfig.hasConstraint()} is true.</p>
 *
 * <p>There is no no-op {@link ConstraintConfig} type (only {@code json_object}, {@code tool_call},
 * {@code native_tool_call}, {@code xml_tool_call}, {@code gemma_tool_call} are recognized — see
 * {@code ConstraintConfig.buildConstraint()}), so this test uses {@link ConstraintConfig#jsonObject()}
 * as the lever: it is the least semantically invasive option here because the extraction task
 * already requires JSON-object output, and JSON-syntax masking does not by itself constrain the
 * *content* placed inside string values — only brace/quote/comma structure. Setting a non-null
 * {@code constraintConfig} is documented (SamplingConfig.java) as the only existing mechanism that
 * diverts {@code GenerationPipeline} to the Java-side per-step decode loop
 * ({@code runInGraphConstrainedDecode}), bypassing the native CUDA decode loop entirely.</p>
 *
 * <p><b>Diagnosis only.</b> This is not a fix, and constraining decode must never be adopted as a
 * workaround for the regression. Interpretation of the result:</p>
 * <ul>
 *   <li>Java-only loop produces coherent, on-topic extraction text for both prompts &rarr; the
 *       regression lives in the native CUDA decode loop itself (AUTOREGRESSIVE_DECODE_CUDA /
 *       conv-state, KV, or position feedback specific to that loop).</li>
 *   <li>Java-only loop also degenerates into gibberish &rarr; the regression is upstream of the
 *       native/Java decode-loop split (shared model state, prefill, or a CUDA kernel both loops
 *       call into, e.g. {@code dot_product_attention_v2}, {@code fused_rope}, or
 *       {@code causal_conv1d}).</li>
 * </ul>
 *
 * <p>Run: {@code cd platform-tests && mvn test -Dtest=Lfm2NativeVsJavaDecodeDiagnosticTest
 * -Dbackend.artifactId=nd4j-cuda-12.9}</p>
 */
@Slf4j
public class Lfm2NativeVsJavaDecodeDiagnosticTest {

    /**
     * D5 dtype-split lever: {@code -Dlfm2.diag.quant=Q8_0} (or any {@link QuantType} name) selects
     * which published LFM2-350M-Extract GGUF quantization to download and import. Default is F16,
     * matching the benchmark matrix (proc-570/573) that first showed the regression. Comparing F16
     * (dense matmul, serialFma path) against Q8_0 (quantized ggml_qmatmul path) on the SAME CUDA
     * backend discriminates candidate 1 (F16 Mmul SERIAL_FMA / castWithPersistentCache) from a
     * CUDA kernel shared by both dtypes (attention, causal_conv1d, fused_rope).
     */
    private static final String QUANT_PROPERTY = "lfm2.diag.quant";
    private static final QuantType DEFAULT_QUANT = QuantType.F16;

    private static QuantType resolveQuant() {
        String raw = System.getProperty(QUANT_PROPERTY, DEFAULT_QUANT.name());
        try {
            return QuantType.valueOf(raw);
        } catch (IllegalArgumentException e) {
            throw new IllegalArgumentException("Unknown -D" + QUANT_PROPERTY + "=" + raw
                    + "; valid values: " + java.util.Arrays.toString(QuantType.values()), e);
        }
    }

    // D8a/D8b bisection knobs (ADR-0123 Phase 0 / LFM2 CUDA fp16 decode regression).
    //
    // BenchmarkConfigApplier.apply(config) unconditionally resets env.setTritonSkipKernels(false)
    // and env.setTritonExcludeOps("") (BenchmarkConfigApplier.java:122,130) and then, only if
    // config.isTriton() is true, re-derives both from the BenchmarkConfig instance passed in
    // (:153,152). That means a plain -Dnd4j.triton.skipKernels=true / ND4J_TRITON_SKIP_KERNELS
    // env override is silently clobbered the moment this test calls apply() -- the override must
    // be chained onto the BenchmarkConfig itself instead. BenchmarkConfig.optimal() always sets a
    // non-empty tritonIncludeTypes, so isTriton() is true here and the chained value survives.
    private static final String TRITON_SKIP_KERNELS_PROPERTY = "lfm2.diag.tritonSkipKernels";
    private static final String TRITON_EXCLUDE_OPS_PROPERTY = "lfm2.diag.tritonExcludeOps";

    private static boolean resolveTritonSkipKernels() {
        return Boolean.getBoolean(TRITON_SKIP_KERNELS_PROPERTY);
    }

    private static String resolveTritonExcludeOps() {
        return System.getProperty(TRITON_EXCLUDE_OPS_PROPERTY, "");
    }

    // Same two EXTRACTION_PROMPTS entries used by TestLLMBenchmarkSuite#testReferencePromptAccuracy
    // (proc-573), minus the third (kept to two to bound download/import/decode time for diagnosis).
    private static final String[] PROMPTS = {
            "Caenorhabditis elegans is a free-living transparent nematode about 1 mm in length that "
                    + "lives in temperate soil environments.",
            "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. It was constructed "
                    + "from 1887 to 1889 as the centerpiece of the 1889 World's Fair.",
    };

    /** Identical template to TestLLMBenchmarkSuite#formatExtractionPrompt (BOS-correct, confirmed proc-573). */
    private static String formatExtractionPrompt(String inputText) {
        return "<|startoftext|><|im_start|>system\n"
                + "Return data as a JSON object. Extract all key entities, attributes, and values from the input text.\n"
                + "<|im_end|>\n"
                + "<|im_start|>user\n"
                + inputText + "\n"
                + "<|im_end|>\n"
                + "<|im_start|>assistant\n";
    }

    @Test
    @DisplayName("D1: LFM2 Java-only constrained decode loop vs native CUDA decode loop")
    public void testJavaOnlyDecodeLoopCoherence() throws Exception {
        QuantType quant = resolveQuant();
        DownloadResult download = LLMModelDownloader.download(LLMModel.LFM2_350M_EXTRACT, quant);
        log.info("[D1] quant={} model file={} (cached={})", quant, download.getModelFile(), !download.isDownloadedNow());

        SameDiff model = GGMLModelImport.importModel(download.getModelFile().getAbsolutePath(),
                ConversionOptions.forInference());

        File tokenizerFile = LLMModelDownloader.downloadCustom(
                "https://huggingface.co/LiquidAI/LFM2-350M/resolve/main/tokenizer.json",
                "lfm2-350m-tokenizer.json");
        Tokenizer tokenizer = HuggingFaceTokenizer.fromFile(tokenizerFile.getAbsolutePath());

        int maxTokens = 256;
        BenchmarkConfig config = BenchmarkConfig.optimal()
                .executionMode(GraphExecutionMode.AUTO)
                .maxTokens(maxTokens)
                .tritonSkipKernels(resolveTritonSkipKernels())
                .tritonExcludeOps(resolveTritonExcludeOps());
        BenchmarkConfigApplier.resetModelState(model);
        BenchmarkConfigApplier.apply(config);
        model.setGraphExecutionMode(GraphExecutionMode.AUTO);
        model.setDspAutoCompileEnabled(true);
        model.setDspNativeAutoCompileEnabled(true);

        SamplingConfig constrainedGreedy = SamplingConfig.greedy().toBuilder()
                .constraintConfig(ConstraintConfig.jsonObject())
                .build();
        assertTrue(constrainedGreedy.hasConstraint(),
                "sanity check: constraintConfig must be set to force the Java decode branch");

        for (String promptText : PROMPTS) {
            String prompt = formatExtractionPrompt(promptText);
            try (GenerationPipeline pipeline = GenerationPipeline.create(
                    GenerationPipelineConfig.builder()
                            .decoder(model)
                            .tokenizer(tokenizer)
                            .samplingConfig(constrainedGreedy)
                            .maxNewTokens(maxTokens)
                            // GenerationPipeline.create() calls BenchmarkConfigApplier.apply() a
                            // SECOND time with resolveDefaultBenchmarkConfig() whenever
                            // getBenchmarkConfig() is null (GenerationPipeline.java:789-794),
                            // clobbering the skipKernels/excludeOps override already set on
                            // `config` above. Pass it through explicitly so it is the one in effect.
                            .benchmarkConfig(config)
                            .build())) {
                GenerationResult result = pipeline.generate(prompt, maxTokens);
                log.info("[D1-JAVA-LOOP] quant={} prompt='{}' tokens={} -> text='{}'",
                        quant, promptText.substring(0, Math.min(40, promptText.length())),
                        result.getGeneratedTokenCount(), result.getText());
                assertNotNull(result.getText(), "Java-only decode produced no text for: " + promptText);
                assertFalse(result.getText().isBlank(), "Java-only decode produced blank text for: " + promptText);
            }
        }
    }

    /**
     * D4 companion: the UNCONSTRAINED counterpart of {@link #testJavaOnlyDecodeLoopCoherence()}.
     * No {@code constraintConfig} is set, so {@code GenerationPipeline} takes its default branch
     * and dispatches to the native {@code autoregressive_decode} op (CPU or CUDA implementation,
     * selected by {@code -Dbackend.artifactId}). Run alongside the constrained test on the same
     * backend to see whether the native loop and the Java loop agree or diverge on that backend.
     */
    @Test
    @DisplayName("D4: LFM2 native autoregressive_decode loop coherence (unconstrained)")
    public void testNativeDecodeLoopCoherence() throws Exception {
        QuantType quant = resolveQuant();
        DownloadResult download = LLMModelDownloader.download(LLMModel.LFM2_350M_EXTRACT, quant);
        log.info("[D4] quant={} model file={} (cached={})", quant, download.getModelFile(), !download.isDownloadedNow());

        SameDiff model = GGMLModelImport.importModel(download.getModelFile().getAbsolutePath(),
                ConversionOptions.forInference());

        File tokenizerFile = LLMModelDownloader.downloadCustom(
                "https://huggingface.co/LiquidAI/LFM2-350M/resolve/main/tokenizer.json",
                "lfm2-350m-tokenizer.json");
        Tokenizer tokenizer = HuggingFaceTokenizer.fromFile(tokenizerFile.getAbsolutePath());

        int maxTokens = 256;
        BenchmarkConfig config = BenchmarkConfig.optimal()
                .executionMode(GraphExecutionMode.AUTO)
                .maxTokens(maxTokens)
                .tritonSkipKernels(resolveTritonSkipKernels())
                .tritonExcludeOps(resolveTritonExcludeOps());
        BenchmarkConfigApplier.resetModelState(model);
        BenchmarkConfigApplier.apply(config);
        model.setGraphExecutionMode(GraphExecutionMode.AUTO);
        model.setDspAutoCompileEnabled(true);
        model.setDspNativeAutoCompileEnabled(true);

        // No constraintConfig set here -> GenerationPipeline's default branch dispatches to the
        // native autoregressive_decode op instead of runInGraphConstrainedDecode's Java loop.
        SamplingConfig unconstrainedGreedy = SamplingConfig.greedy();
        assertFalse(unconstrainedGreedy.hasConstraint(),
                "sanity check: this run must take the native decode-loop branch, not the Java one");

        for (String promptText : PROMPTS) {
            String prompt = formatExtractionPrompt(promptText);
            try (GenerationPipeline pipeline = GenerationPipeline.create(
                    GenerationPipelineConfig.builder()
                            .decoder(model)
                            .tokenizer(tokenizer)
                            .samplingConfig(unconstrainedGreedy)
                            .maxNewTokens(maxTokens)
                            // See the matching comment in testJavaOnlyDecodeLoopCoherence(): without
                            // this, GenerationPipeline.create()'s own apply() resets skipKernels/
                            // excludeOps back to defaults before decode runs.
                            .benchmarkConfig(config)
                            .build())) {
                GenerationResult result = pipeline.generate(prompt, maxTokens);
                log.info("[D4-NATIVE-LOOP] quant={} prompt='{}' tokens={} -> text='{}'",
                        quant, promptText.substring(0, Math.min(40, promptText.length())),
                        result.getGeneratedTokenCount(), result.getText());
                assertNotNull(result.getText(), "Native decode loop produced no text for: " + promptText);
                assertFalse(result.getText().isBlank(), "Native decode loop produced blank text for: " + promptText);
            }
        }
    }
}
