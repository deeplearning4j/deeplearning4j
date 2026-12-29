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
package org.eclipse.deeplearning4j.nd4j.autodiff.sdx;

import com.sun.jna.Library;
import com.sun.jna.Memory;
import com.sun.jna.Native;
import com.sun.jna.Pointer;
import com.sun.jna.StringArray;
import com.sun.jna.Structure;
import com.sun.jna.ptr.PointerByReference;
import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.Loader;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.serde.SDZSerializer;
import org.nd4j.common.tests.BaseND4JTest;
import org.nd4j.dsp.runtime.SdxWebRunner;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.io.File;
import java.io.IOException;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Real end-to-end verification of the full DSP -> WebGPU/WASM executable stack:
 *   SameDiff -> .sdz (ZIP64 + .sdnb) -> libnd4jvulkan sdxRun (Vulkan reference) ->
 *   sdxExportWebPlan (WebPlanExporter + WebGpuSpirvLowering on real KernelSpec MLIR) ->
 *   sdx-web package-sdz (Naga SPIR-V -> validated WGSL + SDZ archive) ->
 *   sdx-web run (wgpu execution on real GPU) -> float parity assertion vs Vulkan reference.
 */
@Slf4j
@Tag("vulkan")
public class WebGpuEndToEndExportTest extends BaseND4JTest {

    private static final int SDX_STATUS_OK = 0;
    private static final int SDX_BACKEND_VULKAN = 11;
    private static final int SDX_GPU_TARGET_VULKAN = 3;
    private static final int SDX_DEVICE_HOST = 0;
    private static final int SDX_DTYPE_FLOAT = 5;

    private static SdxWebCApi api;
    private static Path sdxWebBin;

    @Override
    public long getTimeoutMilliseconds() {
        return 5 * 60 * 1000L;
    }

    public interface SdxWebCApi extends Library {
        int sdxCreateRuntime(RuntimeOptions options, PointerByReference outRuntime);
        void sdxDestroyRuntime(Pointer runtime);

        int sdxLoadBundle(Pointer runtime, String bundlePath, ModelOptions options, PointerByReference outModel);
        void sdxUnloadModel(Pointer model);

        int sdxCreateContextWithOptions(Pointer model, StringArray requestedOutputs, int numRequestedOutputs,
                                        ContextOptions options, PointerByReference outContext);
        void sdxDestroyContext(Pointer context);

        int sdxRun(Pointer context, TensorView[] inputs, int numInputs,
                   TensorView[] outputs, int numOutputs, RunOptions options);
        int sdxExportWebPlan(Pointer context, String outputDir, int allowF16, int allowSubgroups);
        Pointer sdxGetLastError(Pointer runtime);
    }

    public static class RuntimeOptions extends Structure {
        public int struct_size;
        public RuntimeOptions() { struct_size = size(); }
        @Override
        protected List<String> getFieldOrder() { return Collections.singletonList("struct_size"); }
    }

    public static class ModelOptions extends Structure {
        public int struct_size;
        public int backend;
        public int strict_backend;
        public int allow_runtime_jit;
        public int gpu_target;
        public ModelOptions() { struct_size = size(); }
        @Override
        protected List<String> getFieldOrder() {
            return Arrays.asList("struct_size", "backend", "strict_backend", "allow_runtime_jit", "gpu_target");
        }
    }

    public static class ContextOptions extends Structure {
        public int struct_size;
        public int bind_model_parameters;
        public ContextOptions() { struct_size = size(); }
        @Override
        protected List<String> getFieldOrder() {
            return Arrays.asList("struct_size", "bind_model_parameters");
        }
    }

    public static class RunOptions extends Structure {
        public int struct_size;
        public int backend;
        public int strict_signature;
        public int gpu_target;
        public RunOptions() {
            struct_size = size();
            strict_signature = 1;
        }
        @Override
        protected List<String> getFieldOrder() {
            return Arrays.asList("struct_size", "backend", "strict_signature", "gpu_target");
        }
    }

    public static class TensorView extends Structure {
        public Pointer data;
        public Pointer shape;
        public int rank;
        public int dtype;
        public long bytes;
        public int device_type;
        public int device_id;
        @Override
        protected List<String> getFieldOrder() {
            return Arrays.asList("data", "shape", "rank", "dtype", "bytes", "device_type", "device_id");
        }
    }

    @BeforeAll
    static void setUpNative() {
        String backend = Nd4j.getBackend().getClass().getName().toLowerCase();
        assumeTrue(backend.contains("vulkan"), "WebGpuEndToEndExportTest requires nd4j-vulkan backend");

        String libPath = resolveVulkanLibrary();
        assertNotNull(libPath, "Could not locate libnd4jvulkan.so");
        api = Native.load(libPath, SdxWebCApi.class);

        Path candidate = Path.of("../libnd4j/include/dsp/runtime/web/target/release/sdx-web")
                .toAbsolutePath().normalize();
        assertTrue(Files.isExecutable(candidate),
                "sdx-web CLI binary missing at " + candidate);
        sdxWebBin = candidate;
    }

    private static String resolveVulkanLibrary() {
        try {
            File cacheDir = Loader.getCacheDir();
            if (cacheDir != null && cacheDir.isDirectory()) {
                try (Stream<Path> walk = Files.walk(cacheDir.toPath())) {
                    Path hit = walk.filter(p -> p.getFileName().toString().equals("libnd4jvulkan.so"))
                            .findFirst().orElse(null);
                    if (hit != null) {
                        return hit.toAbsolutePath().toString();
                    }
                }
            }
        } catch (Exception e) {
            log.warn("JavaCPP cache walk failed", e);
        }
        File fallback = new File("../libnd4j/blasbuild/vulkan/linux-x86_64/libnd4jvulkan.so").getAbsoluteFile();
        return fallback.exists() ? fallback.getAbsolutePath() : null;
    }

    @Test
    void exportAndExecuteSameDiffAffineReluOnRealWebGpu(@TempDir Path tempDir) throws Exception {
        // 1. Build a real SameDiff graph: y = relu(x * w + b)
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 8);
        INDArray wArr = Nd4j.create(new float[]{1.5f, -2.0f, 0.5f, 3.0f, -1.25f, 0.75f, 2.0f, -0.5f});
        INDArray bArr = Nd4j.create(new float[]{0.25f, 1.0f, -0.5f, -2.0f, 0.5f, -1.0f, 0.0f, 0.75f});
        SDVariable w = sd.var("w", wArr);
        SDVariable b = sd.var("b", bArr);
        SDVariable prod = x.mul("prod", w);
        SDVariable sum = prod.add("sum", b);
        SDVariable y = sd.nn.relu("y", sum, 0.0);
        assertNotNull(y);

        // Save as canonical .sdz archive
        Path sourceSdz = tempDir.resolve("affine_relu.sdz");
        SDZSerializer.save(sd, sourceSdz.toFile(), true, Collections.emptyMap());
        assertTrue(Files.isRegularFile(sourceSdz));

        // 2. Load via libnd4jvulkan SDX C ABI, run native Vulkan DSP, then call sdxExportWebPlan
        float[] inputVals = new float[]{1.0f, -0.75f, 2.0f, 0.5f, -2.0f, 3.0f, -1.0f, 0.25f};
        float[] vulkanOut = new float[inputVals.length];
        Path exportDir = tempDir.resolve("web_export");

        PointerByReference rtRef = new PointerByReference();
        assertEquals(SDX_STATUS_OK, api.sdxCreateRuntime(new RuntimeOptions(), rtRef));
        Pointer runtime = rtRef.getValue();
        Pointer model = null;
        Pointer ctx = null;
        try {
            ModelOptions mOpts = new ModelOptions();
            mOpts.backend = SDX_BACKEND_VULKAN;
            mOpts.strict_backend = 1;
            mOpts.allow_runtime_jit = 1;
            mOpts.gpu_target = SDX_GPU_TARGET_VULKAN;
            PointerByReference modelRef = new PointerByReference();
            int loadRc = api.sdxLoadBundle(runtime, sourceSdz.toString(), mOpts, modelRef);
            assertEquals(SDX_STATUS_OK, loadRc, () -> "sdxLoadBundle failed: " + lastError(runtime));
            model = modelRef.getValue();

            ContextOptions cOpts = new ContextOptions();
            cOpts.bind_model_parameters = 1;
            PointerByReference ctxRef = new PointerByReference();
            int ctxRc = api.sdxCreateContextWithOptions(
                    model, new StringArray(new String[]{"y"}), 1, cOpts, ctxRef);
            assertEquals(SDX_STATUS_OK, ctxRc, () -> "sdxCreateContextWithOptions failed: " + lastError(runtime));
            ctx = ctxRef.getValue();

            Memory inData = new Memory(inputVals.length * 4L);
            inData.write(0, inputVals, 0, inputVals.length);
            Memory inShape = new Memory(8L);
            inShape.setLong(0, inputVals.length);

            Memory outData = new Memory(vulkanOut.length * 4L);
            Memory outShape = new Memory(8L);
            outShape.setLong(0, vulkanOut.length);

            TensorView[] inputs = (TensorView[]) new TensorView().toArray(1);
            inputs[0].data = inData;
            inputs[0].shape = inShape;
            inputs[0].rank = 1;
            inputs[0].dtype = SDX_DTYPE_FLOAT;
            inputs[0].bytes = inputVals.length * 4L;
            inputs[0].device_type = SDX_DEVICE_HOST;
            inputs[0].device_id = 0;

            TensorView[] outputs = (TensorView[]) new TensorView().toArray(1);
            outputs[0].data = outData;
            outputs[0].shape = outShape;
            outputs[0].rank = 1;
            outputs[0].dtype = SDX_DTYPE_FLOAT;
            outputs[0].bytes = vulkanOut.length * 4L;
            outputs[0].device_type = SDX_DEVICE_HOST;
            outputs[0].device_id = 0;

            RunOptions rOpts = new RunOptions();
            rOpts.backend = SDX_BACKEND_VULKAN;
            rOpts.gpu_target = SDX_GPU_TARGET_VULKAN;
            int runRc = api.sdxRun(ctx, inputs, 1, outputs, 1, rOpts);
            assertEquals(SDX_STATUS_OK, runRc, () -> "sdxRun failed: " + lastError(runtime));
            outData.read(0, vulkanOut, 0, vulkanOut.length);

            // Export real KernelSpec MLIR -> WebGPU SPIR-V 1.3 + SDWP plan.bin!
            int exportRc = api.sdxExportWebPlan(ctx, exportDir.toString(), 0, 0);
            assertEquals(SDX_STATUS_OK, exportRc, () -> "sdxExportWebPlan failed: " + lastError(runtime));
        } finally {
            if (ctx != null) api.sdxDestroyContext(ctx);
            if (model != null) api.sdxUnloadModel(model);
            if (runtime != null) api.sdxDestroyRuntime(runtime);
        }

        // 3. Translate every real KernelSpec SPIR-V shader -> validated WGSL & package model-web.sdz
        Path webSdz = tempDir.resolve("affine_relu_web.sdz");
        String pkgOut = runCli(sdxWebBin.toString(), "package-sdz",
                exportDir.toString(), webSdz.toString(),
                "--source-sdz", sourceSdz.toString());
        log.info("sdx-web package-sdz: {}", pkgOut);
        assertTrue(Files.isRegularFile(webSdz));

        // 4. Execute model-web.sdz on real GPU via sdx-web (wgpu) and verify exact parity vs Vulkan DSP!
        Path inBin = tempDir.resolve("x.bin");
        Path outBin = tempDir.resolve("y.bin");
        writeFloatLe(inBin, inputVals);

        String runOut = runCli(sdxWebBin.toString(), "run", webSdz.toString(),
                "--input", "x=" + inBin,
                "--output", "y=" + outBin);
        log.info("sdx-web run: {}", runOut);

        float[] webGpuOut = readFloatLe(outBin);
        assertEquals(vulkanOut.length, webGpuOut.length);
        for (int i = 0; i < vulkanOut.length; i++) {
            float diff = Math.abs(webGpuOut[i] - vulkanOut[i]);
            assertTrue(diff < 1e-5f,
                    "Mismatch at [" + i + "]: webgpu=" + webGpuOut[i] + " vulkan=" + vulkanOut[i]);
        }
    }

    @Test
    void exportAndExecuteTwoLayerMlpWithSoftmaxAndAppendedSdzWeightsOnRealWebGpu(@TempDir Path tempDir) throws Exception {
        // 1. Build a real 2-layer MLP with softmax and >= 1 MiB weights so SDZSerializer
        //    writes appended .sdnb tensors, exercising zero-copy SDZ_ENTRY_RANGE streaming +
        //    2D matmul + broadcast biasAdd + relu + softmax reduction on real WebGPU.
        final int batch = 4;
        final int inDim = 512;
        final int hiddenDim = 512; // 512 * 512 * 4 = 1,048,576 bytes (>= 1 MiB appended in .sdnb!)
        final int outDim = 16;

        Random rng = new Random(42L);
        float[] w1Data = new float[inDim * hiddenDim];
        float[] b1Data = new float[hiddenDim];
        float[] w2Data = new float[hiddenDim * outDim];
        float[] b2Data = new float[outDim];
        for (int i = 0; i < w1Data.length; i++) w1Data[i] = (rng.nextFloat() - 0.5f) * 0.25f;
        for (int i = 0; i < b1Data.length; i++) b1Data[i] = (rng.nextFloat() - 0.5f) * 0.1f;
        for (int i = 0; i < w2Data.length; i++) w2Data[i] = (rng.nextFloat() - 0.5f) * 0.25f;
        for (int i = 0; i < b2Data.length; i++) b2Data[i] = (rng.nextFloat() - 0.5f) * 0.1f;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, inDim);
        SDVariable w1 = sd.var("w1", Nd4j.create(w1Data, new long[]{inDim, hiddenDim}));
        SDVariable b1 = sd.var("b1", Nd4j.create(b1Data, new long[]{hiddenDim}));
        SDVariable w2 = sd.var("w2", Nd4j.create(w2Data, new long[]{hiddenDim, outDim}));
        SDVariable b2 = sd.var("b2", Nd4j.create(b2Data, new long[]{outDim}));

        SDVariable h1 = sd.nn.relu("h1", sd.linalg.mmul(x, w1).add(b1), 0.0);
        SDVariable logits = sd.linalg.mmul(h1, w2).add("logits", b2);
        SDVariable probs = sd.nn.softmax("probs", logits, -1);
        assertNotNull(probs);

        File sdzFile = tempDir.resolve("mlp_softmax.sdz").toFile();
        SDZSerializer.save(sd, sdzFile, false, Collections.emptyMap());
        assertTrue(sdzFile.isFile() && sdzFile.length() > 0);

        float[] inputVals = new float[batch * inDim];
        for (int i = 0; i < inputVals.length; i++) inputVals[i] = (rng.nextFloat() - 0.5f) * 1.5f;
        float[] vulkanOut = new float[batch * outDim];
        Path exportDir = tempDir.resolve("mlp_web_export");

        PointerByReference runtimeRef = new PointerByReference();
        assertEquals(SDX_STATUS_OK, api.sdxCreateRuntime(new RuntimeOptions(), runtimeRef));
        final Pointer runtime = runtimeRef.getValue();
        Pointer model = null;
        Pointer ctx = null;
        try {
            ModelOptions mOpts = new ModelOptions();
            mOpts.backend = SDX_BACKEND_VULKAN;
            mOpts.strict_backend = 0;
            mOpts.allow_runtime_jit = 1;
            mOpts.gpu_target = SDX_GPU_TARGET_VULKAN;
            PointerByReference modelRef = new PointerByReference();
            assertEquals(SDX_STATUS_OK, api.sdxLoadBundle(runtime, sdzFile.getAbsolutePath(), mOpts, modelRef),
                    () -> "sdxLoadBundle failed: " + lastError(runtime));
            model = modelRef.getValue();

            ContextOptions cOpts = new ContextOptions();
            cOpts.bind_model_parameters = 1;
            PointerByReference ctxRef = new PointerByReference();
            StringArray reqOuts = new StringArray(new String[]{"probs"});
            assertEquals(SDX_STATUS_OK, api.sdxCreateContextWithOptions(model, reqOuts, 1, cOpts, ctxRef),
                    () -> "sdxCreateContextWithOptions failed: " + lastError(runtime));
            ctx = ctxRef.getValue();

            Memory inData = new Memory(inputVals.length * 4L);
            inData.write(0, inputVals, 0, inputVals.length);
            Memory inShape = new Memory(16L);
            inShape.setLong(0, batch);
            inShape.setLong(8, inDim);

            Memory outData = new Memory(vulkanOut.length * 4L);
            Memory outShape = new Memory(16L);
            outShape.setLong(0, batch);
            outShape.setLong(8, outDim);

            TensorView[] inputs = (TensorView[]) new TensorView().toArray(1);
            inputs[0].data = inData;
            inputs[0].shape = inShape;
            inputs[0].rank = 2;
            inputs[0].dtype = SDX_DTYPE_FLOAT;
            inputs[0].bytes = inputVals.length * 4L;
            inputs[0].device_type = SDX_DEVICE_HOST;
            inputs[0].device_id = 0;

            TensorView[] outputs = (TensorView[]) new TensorView().toArray(1);
            outputs[0].data = outData;
            outputs[0].shape = outShape;
            outputs[0].rank = 2;
            outputs[0].dtype = SDX_DTYPE_FLOAT;
            outputs[0].bytes = vulkanOut.length * 4L;
            outputs[0].device_type = SDX_DEVICE_HOST;
            outputs[0].device_id = 0;

            RunOptions rOpts = new RunOptions();
            rOpts.backend = SDX_BACKEND_VULKAN;
            rOpts.gpu_target = SDX_GPU_TARGET_VULKAN;
            assertEquals(SDX_STATUS_OK, api.sdxRun(ctx, inputs, 1, outputs, 1, rOpts),
                    () -> "sdxRun failed: " + lastError(runtime));
            outData.read(0, vulkanOut, 0, vulkanOut.length);

            assertEquals(SDX_STATUS_OK, api.sdxExportWebPlan(ctx, exportDir.toString(), 0, 0),
                    () -> "sdxExportWebPlan failed: " + lastError(runtime));
        } finally {
            if (ctx != null) api.sdxDestroyContext(ctx);
            if (model != null) api.sdxUnloadModel(model);
            if (runtime != null) api.sdxDestroyRuntime(runtime);
        }

        // Package self-contained WebGPU .sdz preserving STORED .sdnb shard + WGSL shaders
        Path webSdz = tempDir.resolve("mlp_softmax_web.sdz");
        String pkgOut = runCli(sdxWebBin.toString(), "package-sdz",
                exportDir.toString(), webSdz.toString(),
                "--source-sdz", sdzFile.getAbsolutePath());
        log.info("MLP sdx-web package-sdz: {}", pkgOut);
        assertTrue(Files.isRegularFile(webSdz));

        // Verify plan.bin is lean (did not duplicate the 1 MiB w1 inline — streamed from .sdnb via SDZ_ENTRY_RANGE!)
        long planSize = Files.size(exportDir.resolve("plan.bin"));
        long w1Bytes = w1Data.length * 4L;
        log.info("MLP exported plan.bin size = {} bytes (w1 alone is {} bytes)", planSize, w1Bytes);
        assertTrue(planSize < w1Bytes / 2,
                "Expected zero-copy SDZ_ENTRY_RANGE for 1 MiB w1, but plan.bin was " + planSize + " bytes");

        Path inBin = tempDir.resolve("mlp_x.bin");
        Path outBin = tempDir.resolve("mlp_probs.bin");
        writeFloatLe(inBin, inputVals);

        String runOut = runCli(sdxWebBin.toString(), "run", webSdz.toString(),
                "--input", "x=" + inBin,
                "--output", "probs=" + outBin);
        log.info("MLP sdx-web run: {}", runOut);

        float[] webGpuOut = readFloatLe(outBin);
        assertEquals(vulkanOut.length, webGpuOut.length);
        float maxDiff = 0.0f;
        for (int i = 0; i < vulkanOut.length; i++) {
            float diff = Math.abs(webGpuOut[i] - vulkanOut[i]);
            if (diff > maxDiff) maxDiff = diff;
            assertTrue(diff < 1e-4f,
                    "MLP mismatch at [" + i + "]: webgpu=" + webGpuOut[i] + " vulkan=" + vulkanOut[i]);
        }
        // Verify each softmax row sums to ~1.0
        for (int r = 0; r < batch; r++) {
            float rowSum = 0.0f;
            for (int c = 0; c < outDim; c++) rowSum += webGpuOut[r * outDim + c];
            assertEquals(1.0f, rowSum, 1e-4f, "Softmax row " + r + " sum mismatch");
        }
        log.info("MLP WebGPU vs Vulkan DSP parity PASS: maxDiff={}", maxDiff);
    }

    @Test
    void selfContainedJavaWebRunnerPackagesRawSpirvAndServesBundledWasm(@TempDir Path tempDir) throws Exception {
        // 1. Build & export a real SameDiff graph via sdxExportWebPlan (raw SPIR-V, NO sdx-web package-sdz!)
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 8);
        INDArray wArr = Nd4j.create(new float[]{2.0f, -1.5f, 0.5f, 1.25f, -0.75f, 3.0f, -2.0f, 0.25f});
        INDArray bArr = Nd4j.create(new float[]{0.5f, 0.25f, -1.0f, 0.75f, 1.5f, -0.5f, 2.0f, -0.25f});
        SDVariable y = sd.nn.relu("y", x.mul("prod", sd.var("w", wArr)).add("sum", sd.var("b", bArr)), 0.0);
        assertNotNull(y);

        Path sourceSdz = tempDir.resolve("self_contained.sdz");
        SDZSerializer.save(sd, sourceSdz.toFile(), true, Collections.emptyMap());

        float[] inputVals = new float[]{1.0f, -1.0f, 4.0f, 0.5f, -2.0f, 1.5f, -0.5f, 2.0f};
        float[] vulkanOut = new float[inputVals.length];
        Path exportDir = tempDir.resolve("raw_export");

        PointerByReference rtRef = new PointerByReference();
        assertEquals(SDX_STATUS_OK, api.sdxCreateRuntime(new RuntimeOptions(), rtRef));
        Pointer runtime = rtRef.getValue();
        Pointer model = null;
        Pointer ctx = null;
        try {
            ModelOptions mOpts = new ModelOptions();
            mOpts.backend = SDX_BACKEND_VULKAN;
            mOpts.strict_backend = 1;
            mOpts.allow_runtime_jit = 1;
            mOpts.gpu_target = SDX_GPU_TARGET_VULKAN;
            PointerByReference modelRef = new PointerByReference();
            assertEquals(SDX_STATUS_OK, api.sdxLoadBundle(runtime, sourceSdz.toString(), mOpts, modelRef),
                    () -> "sdxLoadBundle failed: " + lastError(runtime));
            model = modelRef.getValue();

            ContextOptions cOpts = new ContextOptions();
            cOpts.bind_model_parameters = 1;
            PointerByReference ctxRef = new PointerByReference();
            assertEquals(SDX_STATUS_OK, api.sdxCreateContextWithOptions(
                    model, new StringArray(new String[]{"y"}), 1, cOpts, ctxRef),
                    () -> "sdxCreateContextWithOptions failed: " + lastError(runtime));
            ctx = ctxRef.getValue();

            Memory inData = new Memory(inputVals.length * 4L);
            inData.write(0, inputVals, 0, inputVals.length);
            Memory inShape = new Memory(8L);
            inShape.setLong(0, inputVals.length);
            Memory outData = new Memory(vulkanOut.length * 4L);
            Memory outShape = new Memory(8L);
            outShape.setLong(0, vulkanOut.length);

            TensorView[] inputs = (TensorView[]) new TensorView().toArray(1);
            inputs[0].data = inData;
            inputs[0].shape = inShape;
            inputs[0].rank = 1;
            inputs[0].dtype = SDX_DTYPE_FLOAT;
            inputs[0].bytes = inputVals.length * 4L;
            inputs[0].device_type = SDX_DEVICE_HOST;
            inputs[0].device_id = 0;

            TensorView[] outputs = (TensorView[]) new TensorView().toArray(1);
            outputs[0].data = outData;
            outputs[0].shape = outShape;
            outputs[0].rank = 1;
            outputs[0].dtype = SDX_DTYPE_FLOAT;
            outputs[0].bytes = vulkanOut.length * 4L;
            outputs[0].device_type = SDX_DEVICE_HOST;
            outputs[0].device_id = 0;

            RunOptions rOpts = new RunOptions();
            rOpts.backend = SDX_BACKEND_VULKAN;
            rOpts.gpu_target = SDX_GPU_TARGET_VULKAN;
            assertEquals(SDX_STATUS_OK, api.sdxRun(ctx, inputs, 1, outputs, 1, rOpts),
                    () -> "sdxRun failed: " + lastError(runtime));
            outData.read(0, vulkanOut, 0, vulkanOut.length);

            assertEquals(SDX_STATUS_OK, api.sdxExportWebPlan(ctx, exportDir.toString(), 0, 0),
                    () -> "sdxExportWebPlan failed: " + lastError(runtime));
        } finally {
            if (ctx != null) api.sdxDestroyContext(ctx);
            if (model != null) api.sdxUnloadModel(model);
            if (runtime != null) api.sdxDestroyRuntime(runtime);
        }

        // 2. Verify classpath-bundled browser WASM is shipped inside nd4j-sdx (zero external installs!)
        assertTrue(SdxWebRunner.isWebBundleAvailable(null),
                "Expected bundled sdx_web_runtime_bg.wasm on nd4j-sdx classpath");

        // 3. Package raw SPIR-V export purely in Java and serve via SdxWebRunner
        try (SdxWebRunner runner = SdxWebRunner.serveExport(exportDir, sourceSdz, 0)) {
            assertTrue(runner.port() > 0);

            HttpURLConnection htmlConn = (HttpURLConnection) new URL(runner.url()).openConnection();
            assertEquals(200, htmlConn.getResponseCode());
            assertEquals("same-origin", htmlConn.getHeaderField("Cross-Origin-Opener-Policy"));
            assertEquals("require-corp", htmlConn.getHeaderField("Cross-Origin-Embedder-Policy"));
            String html = new String(htmlConn.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
            assertTrue(html.contains("sdx-web-host.js"));

            HttpURLConnection wasmConn = (HttpURLConnection) new URL(runner.url() + "pkg/sdx_web_runtime_bg.wasm").openConnection();
            assertEquals(200, wasmConn.getResponseCode());
            assertEquals("application/wasm", wasmConn.getContentType());
            byte[] wasmBytes = wasmConn.getInputStream().readAllBytes();
            assertTrue(wasmBytes.length > 100_000, "Bundled WASM too small: " + wasmBytes.length);
            assertEquals(0x00, wasmBytes[0]);
            assertEquals('a', wasmBytes[1]);
            assertEquals('s', wasmBytes[2]);
            assertEquals('m', wasmBytes[3]);

            HttpURLConnection rangeConn = (HttpURLConnection) new URL(runner.url() + "model.sdz").openConnection();
            rangeConn.setRequestProperty("Range", "bytes=0-31");
            assertEquals(206, rangeConn.getResponseCode());
            assertEquals(32, rangeConn.getInputStream().readAllBytes().length);

            // 4. Prove the pure-Java raw-.spv packaged .sdz executes directly on WebGPU (in-executor Naga SPIR-V->WGSL!)
            Path inBin = tempDir.resolve("raw_x.bin");
            Path outBin = tempDir.resolve("raw_y.bin");
            writeFloatLe(inBin, inputVals);
            String runOut = runCli(sdxWebBin.toString(), "run", runner.modelPath().toString(),
                    "--input", "x=" + inBin,
                    "--output", "y=" + outBin);
            log.info("Pure-Java raw-SPIRV .sdz WebGPU run: {}", runOut);

            float[] webGpuOut = readFloatLe(outBin);
            assertEquals(vulkanOut.length, webGpuOut.length);
            for (int i = 0; i < vulkanOut.length; i++) {
                assertEquals(vulkanOut[i], webGpuOut[i], 1e-5f, "Raw SPIR-V mismatch at [" + i + "]");
            }

            // 5. Optional: if test system property sdx.web.saveModelPath is set, persist the packaged .sdz for live browser inspection
            String savePath = System.getProperty("sdx.web.saveModelPath");
            if (savePath != null && !savePath.isEmpty()) {
                Files.copy(runner.modelPath(), Path.of(savePath), StandardCopyOption.REPLACE_EXISTING);
            }
        }
    }

    private static String lastError(Pointer runtime) {
        Pointer err = api.sdxGetLastError(runtime);
        return err == null ? "(no error)" : err.getString(0);
    }

    private static String runCli(String... command) throws IOException, InterruptedException {
        Process proc = new ProcessBuilder(command)
                .redirectErrorStream(true)
                .start();
        String output = new String(proc.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
        int rc = proc.waitFor();
        assertEquals(0, rc, "CLI failed (rc=" + rc + "): " + Arrays.toString(command) + "\n" + output);
        return output.trim();
    }

    private static void writeFloatLe(Path path, float[] values) throws IOException {
        ByteBuffer buf = ByteBuffer.allocate(values.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : values) buf.putFloat(v);
        Files.write(path, buf.array());
    }

    private static float[] readFloatLe(Path path) throws IOException {
        byte[] raw = Files.readAllBytes(path);
        ByteBuffer buf = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        float[] out = new float[raw.length / 4];
        for (int i = 0; i < out.length; i++) out[i] = buf.getFloat();
        return out;
    }
}
