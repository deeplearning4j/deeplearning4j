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

package org.eclipse.deeplearning4j.vlm;

import onnx.Onnx;
import org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper;
import org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.InputSpec;
import org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.OutputSpec;
import org.eclipse.deeplearning4j.vlm.model.loading.OnnxModelCache;
import org.eclipse.deeplearning4j.vlm.model.loading.SameDiffOptimizationCache;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;
import java.util.List;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TestSameDiffOptimizationCache {

    private static final String OPTIMIZER_ENABLED_PROPERTY = SameDiffOptimizationCache.OPTIMIZER_ENABLED_PROPERTY;
    private static final String TEST_FINGERPRINT = "sha256:test-cache-fingerprint";

    private String previousOptimizerEnabled;
    private String previousWeightDtype;
    private String previousFp16;
    private String previousBf16;
    private String previousFingerprint;

    @TempDir
    Path tempDir;

    @BeforeEach
    void setUp() throws Exception {
        previousOptimizerEnabled = System.getProperty(OPTIMIZER_ENABLED_PROPERTY);
        previousWeightDtype = System.getProperty("nd4j.optimizer.weightDtype");
        previousFp16 = System.getProperty("nd4j.optimizer.fp16");
        previousBf16 = System.getProperty("nd4j.optimizer.bf16");
        System.clearProperty(OPTIMIZER_ENABLED_PROPERTY);
        System.clearProperty("nd4j.optimizer.weightDtype");
        System.clearProperty("nd4j.optimizer.fp16");
        System.clearProperty("nd4j.optimizer.bf16");
        previousFingerprint = SameDiffOptimizationCache.swapOptimizerFingerprintForTesting(TEST_FINGERPRINT);
    }

    @AfterEach
    void tearDown() throws Exception {
        if (previousOptimizerEnabled == null) {
            System.clearProperty(OPTIMIZER_ENABLED_PROPERTY);
        } else {
            System.setProperty(OPTIMIZER_ENABLED_PROPERTY, previousOptimizerEnabled);
        }
        restoreProperty("nd4j.optimizer.weightDtype", previousWeightDtype);
        restoreProperty("nd4j.optimizer.fp16", previousFp16);
        restoreProperty("nd4j.optimizer.bf16", previousBf16);
        SameDiffOptimizationCache.swapOptimizerFingerprintForTesting(previousFingerprint);
    }

    @Test
    void hashedSidecarMarksOptimizedCacheValid() throws Exception {
        CacheFiles files = cacheFiles();
        SameDiffOptimizationCache.writeBuildFingerprint(files.optSdz);

        String sidecar = Files.readString(metaFile(files.optSdz).toPath());
        assertTrue(sidecar.equals("optimizerFingerprint=" + TEST_FINGERPRINT + "\n"));
        assertTrue(SameDiffOptimizationCache.hasValidOptimizedCache(files.onnx, files.baseSdz, false));
    }

    @Test
    void legacyMultilineBuildInfoSidecarIsNotValidOptimizedCache() throws Exception {
        CacheFiles files = cacheFiles();
        Files.writeString(metaFile(files.optSdz).toPath(),
                "optimizerFingerprint=Build Info:\nGCC: example\nBuildStamp: old\n");

        assertFalse(SameDiffOptimizationCache.hasValidOptimizedCache(files.onnx, files.baseSdz, false));
    }

    @Test
    void cacheFileNameIncludesResolvedWeightDataType() {
        File source = tempDir.resolve("model.onnx").toFile();

        assertEquals("model.opt.sdz",
                SameDiffOptimizationCache.getOptimizedSdzCacheFile(source).getName());

        System.setProperty("nd4j.optimizer.weightDtype", "fp32");
        assertEquals("model.nofp16.opt.sdz",
                SameDiffOptimizationCache.getOptimizedSdzCacheFile(source).getName());

        System.setProperty("nd4j.optimizer.weightDtype", "bf16");
        assertEquals("model.bf16.opt.sdz",
                SameDiffOptimizationCache.getOptimizedSdzCacheFile(source).getName());

        System.setProperty("nd4j.optimizer.weightDtype", "fp8_e5m2");
        assertEquals("model.fp8_e5m2.opt.sdz",
                SameDiffOptimizationCache.getOptimizedSdzCacheFile(source).getName());

        System.setProperty("nd4j.optimizer.weightDtype", "int4");
        assertEquals("model.int4.opt.sdz",
                SameDiffOptimizationCache.getOptimizedSdzCacheFile(source).getName());
    }

    @Test
    void optimizingReleasesTheGraphItSupersedes() {
        INDArray weights = Nd4j.createFromArray(new float[][]{{1f, -2f}, {0.5f, 3f}, {-1f, 0.25f}});
        INDArray bias = Nd4j.createFromArray(0.5f, -0.5f);
        INDArray input = Nd4j.createFromArray(new float[][]{{1f, 2f, 3f}, {-1f, 0f, 4f}});
        INDArray expected = input.mmul(weights).addRowVector(bias);

        SameDiff sd = SameDiff.create();
        SDVariable in = sd.placeHolder("in", DataType.FLOAT, -1, 3);
        SDVariable w = sd.constant("w", weights.dup());
        SDVariable b = sd.constant("b", bias.dup());
        in.mmul(w).add("out", b);
        sd.setOutputs("out");
        INDArray supersededWeights = w.getArr();

        SameDiff optimized = SameDiffOptimizationCache.optimizeWithCache(
                sd, tempDir.resolve("model.onnx").toFile(), true);

        assertNotSame(sd, optimized);
        assertTrue(isReleased(supersededWeights),
                "the graph the optimizer replaced still holds its weights");
        assertEquals(expected, optimized.output(Collections.singletonMap("in", input), "out").get("out"));
        optimized.close();
    }

    @Test
    void graphReturnedUnoptimizedKeepsItsWeights() {
        SameDiff sd = SameDiff.create();
        SDVariable in = sd.placeHolder("in", DataType.FLOAT, -1, 3);
        SDVariable w = sd.constant("w", Nd4j.createFromArray(new float[][]{{1f, -2f}, {0.5f, 3f}, {-1f, 0.25f}}));
        SDVariable predicate = sd.constant("predicate", Nd4j.scalar(true));
        // Switch/Merge frames are outside the optimizer's domain, so it hands this graph back as is.
        SDVariable[] branches = sd.switchOp(in.mmul(w), predicate);
        sd.merge("out", branches[0], branches[1]);
        sd.setOutputs("out");
        INDArray weights = w.getArr();

        SameDiff result = SameDiffOptimizationCache.optimizeWithCache(
                sd, tempDir.resolve("model.onnx").toFile(), true);

        assertSame(sd, result);
        assertFalse(isReleased(weights), "the graph handed back to the caller lost its weights");
        assertSame(weights, result.getArrForVarName("w"));
        result.close();
    }

    @Test
    void disabledCacheImportWritesNothingNextToTheModel() throws Exception {
        Onnx.ModelProto model = OnnxOpTestHelper.buildModel("Relu",
                List.of(InputSpec.graphInput("X", DataType.FLOAT, new long[]{2, 3}, null)),
                List.of(new OutputSpec("Y", DataType.FLOAT, new long[]{2, 3})),
                Collections.emptyMap());
        File onnx = OnnxOpTestHelper.saveModel(model, tempDir);
        String previousDisabled = System.getProperty(OnnxModelCache.DISABLE_CACHE_PROPERTY);
        System.setProperty(OnnxModelCache.DISABLE_CACHE_PROPERTY, "true");
        try (SameDiff sd = OnnxModelCache.importWithCache(onnx.getAbsolutePath())) {
            assertTrue(sd.hasVariable("Y"));
        } finally {
            restoreProperty(OnnxModelCache.DISABLE_CACHE_PROPERTY, previousDisabled);
        }

        try (Stream<Path> files = Files.list(tempDir)) {
            assertEquals(List.of("model.onnx"),
                    files.map(f -> f.getFileName().toString()).sorted().collect(Collectors.toList()));
        }
    }

    private CacheFiles cacheFiles() throws Exception {
        File onnx = tempDir.resolve("model.onnx").toFile();
        File baseSdz = tempDir.resolve("model.sdz").toFile();
        File optSdz = tempDir.resolve("model.opt.sdz").toFile();
        Files.writeString(onnx.toPath(), "onnx");
        Files.writeString(baseSdz.toPath(), "base");
        Files.writeString(optSdz.toPath(), "opt");

        long now = System.currentTimeMillis();
        assertTrue(onnx.setLastModified(now - 2000));
        assertTrue(baseSdz.setLastModified(now - 1000));
        assertTrue(optSdz.setLastModified(now));
        return new CacheFiles(onnx, baseSdz, optSdz);
    }

    private static void restoreProperty(String name, String previousValue) {
        if (previousValue == null) {
            System.clearProperty(name);
        } else {
            System.setProperty(name, previousValue);
        }
    }

    private static boolean isReleased(INDArray array) {
        return array.wasClosed() || array.data().wasClosed();
    }

    private static File metaFile(File cacheFile) {
        return new File(cacheFile.getParentFile(), cacheFile.getName() + ".meta");
    }

    private static class CacheFiles {
        final File onnx;
        final File baseSdz;
        final File optSdz;

        CacheFiles(File onnx, File baseSdz, File optSdz) {
            this.onnx = onnx;
            this.baseSdz = baseSdz;
            this.optSdz = optSdz;
        }
    }
}
