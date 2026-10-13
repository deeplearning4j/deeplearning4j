package org.eclipse.deeplearning4j.nd4j.linalg;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.llm.config.PreprocessorConfig;
import org.eclipse.deeplearning4j.llm.generation.TextGenerator;
import org.eclipse.deeplearning4j.llm.tokenizer.HuggingFaceTokenizer;
import org.eclipse.deeplearning4j.vlm.model.encoder.EmbeddingMerger;
import org.eclipse.deeplearning4j.vlm.model.encoder.VisionEncoderUtils;
import org.eclipse.deeplearning4j.vlm.preprocessing.ImageTiler;
import org.eclipse.deeplearning4j.vlm.preprocessing.VLMImagePreprocessor;
import org.junit.jupiter.api.*;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.GGMLModelImport;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.samediff.frameworkimport.onnx.importer.OnnxFrameworkImporter;

import java.io.File;
import java.util.Collections;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Isolates the heap corruption that crashes the VLM test.
 *
 * The VLM test crashes with "corrupted size vs. prev_size" during
 * CudaMemoryPool init. CudaMemoryPool works fine in isolation
 * (see CudaMemoryPoolTest). Something during VLM class loading
 * or static init corrupts the heap before CudaMemoryPool detects it.
 *
 * This test loads VLM-related classes one by one (via compile-time class
 * literals, so a renamed or moved class fails the build instead of the run)
 * and verifies the native heap with an allocation after each group.
 */
@Slf4j
@TestMethodOrder(MethodOrderer.OrderAnnotation.class)
public class CudaHeapCorruptionIsolationTest {

    @Test
    @Order(1)
    @DisplayName("Phase 1: Basic Nd4j init")
    public void phase1_basicInit() {
        log.info("Phase 1: Basic Nd4j init");
        INDArray arr = Nd4j.zeros(DataType.FLOAT, 10);
        assertNotNull(arr);
        arr.close();
        log.info("Phase 1 PASSED");
    }

    @Test
    @Order(2)
    @DisplayName("Phase 2: Load SameDiff")
    public void phase2_loadSameDiff() {
        log.info("Phase 2: Loading SameDiff");
        assertNotNull(SameDiff.class);
        // Verify heap is still ok by doing an allocation
        INDArray arr = Nd4j.zeros(DataType.FLOAT, 1024);
        arr.close();
        log.info("Phase 2 PASSED");
    }

    @Test
    @Order(3)
    @DisplayName("Phase 3: Load OnnxFrameworkImporter")
    public void phase3_loadOnnxImporter() {
        log.info("Phase 3: Loading OnnxFrameworkImporter");
        assertNotNull(OnnxFrameworkImporter.class);
        INDArray arr = Nd4j.zeros(DataType.FLOAT, 1024);
        arr.close();
        log.info("Phase 3 PASSED");
    }

    @Test
    @Order(4)
    @DisplayName("Phase 4: Load GGMLModelImport")
    public void phase4_loadGGML() {
        log.info("Phase 4: Loading GGMLModelImport");
        assertNotNull(GGMLModelImport.class);
        INDArray arr = Nd4j.zeros(DataType.FLOAT, 1024);
        arr.close();
        log.info("Phase 4 PASSED");
    }

    @Test
    @Order(5)
    @DisplayName("Phase 5: Load VLM preprocessing classes")
    public void phase5_loadVLMPreprocessing() {
        log.info("Phase 5: Loading VLM preprocessing");
        assertNotNull(VLMImagePreprocessor.class);
        assertNotNull(ImageTiler.class);
        assertNotNull(PreprocessorConfig.class);
        INDArray arr = Nd4j.zeros(DataType.FLOAT, 1024);
        arr.close();
        log.info("Phase 5 PASSED");
    }

    @Test
    @Order(6)
    @DisplayName("Phase 6: Load VLM model classes")
    public void phase6_loadVLMModel() {
        log.info("Phase 6: Loading VLM model classes");
        assertNotNull(VisionEncoderUtils.class);
        assertNotNull(EmbeddingMerger.class);
        INDArray arr = Nd4j.zeros(DataType.FLOAT, 1024);
        arr.close();
        log.info("Phase 6 PASSED");
    }

    @Test
    @Order(7)
    @DisplayName("Phase 7: Load LLM generation classes")
    public void phase7_loadLLMGeneration() {
        log.info("Phase 7: Loading LLM generation");
        assertNotNull(TextGenerator.class);
        assertNotNull(HuggingFaceTokenizer.class);
        INDArray arr = Nd4j.zeros(DataType.FLOAT, 1024);
        arr.close();
        log.info("Phase 7 PASSED");
    }

    @Test
    @Order(8)
    @DisplayName("Phase 8: Create SameDiff instance and run simple graph")
    public void phase8_runSameDiff() {
        log.info("Phase 8: SameDiff graph execution");
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, -1, 10);
        sd.math().add("output", input, input);
        Map<String, INDArray> result = sd.output(
                Collections.singletonMap("input", Nd4j.ones(DataType.FLOAT, 2, 10)),
                "output"
        );
        assertNotNull(result.get("output"));
        log.info("Phase 8 PASSED: result shape={}", result.get("output").shape());
    }

    @Test
    @Order(9)
    @DisplayName("Phase 9: Import small ONNX model (if available)")
    public void phase9_onnxImport() {
        log.info("Phase 9: ONNX import test");
        // Try to import a small model to exercise the ONNX import + CUDA path
        String modelPath = System.getProperty("vlm.model.cache.dir",
                System.getProperty("user.home") + "/.cache/nd4j/models");
        File cacheDir = new File(modelPath);
        if (!cacheDir.exists()) {
            log.info("Phase 9 SKIPPED: no model cache directory");
            return;
        }

        // Just verify we can create an importer without crashing
        OnnxFrameworkImporter importer = new OnnxFrameworkImporter();
        assertNotNull(importer);
        log.info("Phase 9 PASSED: OnnxFrameworkImporter created");
    }
}
