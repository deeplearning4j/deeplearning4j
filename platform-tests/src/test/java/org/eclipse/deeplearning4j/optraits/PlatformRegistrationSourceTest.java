/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.optraits;

import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/** Source identities only; this is not backend execution/parity evidence. */
class PlatformRegistrationSourceTest {
    private static final List<String> BACKENDS =
            List.of("armcompute", "accelerate", "mps", "mkldnn", "mlir", "cudnn");
    private static final Pattern NAMED_HELPER = Pattern.compile(
            "(?m)^\\s*(?:DECLARE_PLATFORM|PLATFORM_IMPL|PLATFORM_CHECK)\\s*\\(\\s*([A-Za-z_][A-Za-z0-9_]*)\\s*,");
    private static final Pattern NATIVE_DECLARATION = Pattern.compile(
            // *_EMPTY_EXECUTE: the same declarations with emptyHandling() -> EMPTY_EXECUTE (op_boilerplate.h).
            "(?:DECLARE_(?:CUSTOM_OP|OP|CONFIGURABLE_OP)(?:_EMPTY_EXECUTE)?"
                    + "|DECLARE_(?:BROADCASTABLE_OP|REDUCTION_OP|SYN)|REGISTER_H)"
                    + "\\s*\\(\\s*([A-Za-z_][A-Za-z0-9_]*)");

    private static Path root() {
        Path path = Path.of("").toAbsolutePath();
        while (path != null) {
            if (Files.isDirectory(path.resolve("libnd4j/include/ops/declarable"))) return path;
            path = path.getParent();
        }
        throw new AssertionError("Run from the DL4J checkout/platform-tests");
    }

    private static String source(String relative) throws IOException {
        return Files.readString(root().resolve("libnd4j/include/ops/declarable/" + relative));
    }

    private static Set<String> names(String source, Pattern pattern) {
        Set<String> result = new HashSet<>();
        Matcher matcher = pattern.matcher(source);
        while (matcher.find()) result.add(matcher.group(1));
        return result;
    }

    private static Set<String> nativeNames() throws IOException {
        Set<String> result = new HashSet<>();
        for (String directory : List.of("headers", "generic")) {
            try (Stream<Path> paths = Files.walk(root().resolve("libnd4j/include/ops/declarable/" + directory))) {
                for (Path path : (Iterable<Path>) paths.filter(Files::isRegularFile)::iterator) {
                    if (path.toString().endsWith(".h") || path.toString().endsWith(".cpp")) {
                        result.addAll(names(Files.readString(path), NATIVE_DECLARATION));
                    }
                }
            }
        }
        return result;
    }

    private static void assertNoHelpers(List<String> phantomNames) throws IOException {
        Set<String> nativeNames = nativeNames();
        for (String name : phantomNames) assertFalse(nativeNames.contains(name), "Recheck native contract: " + name);
        for (String backend : BACKENDS) {
            Path directory = root().resolve("libnd4j/include/ops/declarable/platform/" + backend);
            try (Stream<Path> paths = Files.walk(directory)) {
                for (Path path : (Iterable<Path>) paths.filter(Files::isRegularFile)::iterator) {
                    String file = path.toString();
                    if (!(file.endsWith(".h") || file.endsWith(".cpp") || file.endsWith(".cu")
                            || file.endsWith(".mm"))) continue;
                    Set<String> helpers = names(Files.readString(path), NAMED_HELPER);
                    for (String name : phantomNames) {
                        assertFalse(helpers.contains(name), "Unreachable registration " + name + " in " + path);
                    }
                }
            }
        }
    }

    @Test
    void unreachableBlasHelpersAreNotRegistered() throws IOException {
        assertNoHelpers(List.of("scal", "ger", "swap", "rotg", "rot", "symm", "syrk", "trmm", "trsm"));
        assertTrue(nativeNames().contains("copy"));
        assertTrue(source("generic/broadcastable/assign.cpp").contains("DECLARE_SYN(copy, assign)"));
        // The exported copy alias carries assign's descriptor hash, not hash("copy").
        assertTrue(source("platform/accelerate/blas_extra.cpp").contains("PLATFORM_IMPL(assign, ENGINE_ACCELERATE)"));
        assertFalse(source("platform/accelerate/blas_extra.cpp").contains("ENGINE_CPU)"));
    }

    @Test
    void vendorHelpersRegisterOnlyRealOpsUnderTheirOwnEngine() throws IOException {
        // None of these names is a native op or alias; a helper registered under them is never reached.
        assertNoHelpers(List.of("leaky_relu", "mean", "dense", "hard_swish", "hardswish", "deconv1d", "maxpool1d",
                "avgpool1d", "scaleadd", "scale_add", "shuffle", "instance_normalization", "instance_norm",
                "quantize", "simple_rnn"));
        // gemm/linear/dequantize are aliases that carry matmul's/identity's/ggml_dequantize's hash.
        assertTrue(source("generic/blas/matmul.cpp").contains("DECLARE_SYN(gemm, matmul)"));
        assertTrue(source("generic/nn/activations/identity.cpp").contains("DECLARE_SYN(linear, identity)"));
        for (String alias : List.of("gemm", "linear", "dequantize")) {
            for (String backend : BACKENDS) {
                Path directory = root().resolve("libnd4j/include/ops/declarable/platform/" + backend);
                try (Stream<Path> paths = Files.walk(directory)) {
                    for (Path path : (Iterable<Path>) paths.filter(Files::isRegularFile)::iterator)
                        assertFalse(names(Files.readString(path), NAMED_HELPER).contains(alias), alias + " in " + path);
                }
            }
        }
    }

    @Test
    void cudnnElmanRnnHelpersRegisterRealOpsAndOrphanBodiesAreGone() throws IOException {
        // static_rnn / dynamic_rnn are real native ops; the former simple_rnn.cu bodies now back them.
        Set<String> nativeNames = nativeNames();
        assertTrue(nativeNames.contains("static_rnn"));
        assertTrue(nativeNames.contains("dynamic_rnn"));
        String rnn = source("platform/cudnn/static_dynamic_rnn.cu");
        for (String op : List.of("static_rnn", "dynamic_rnn")) {
            assertTrue(rnn.contains("PLATFORM_IMPL(" + op + ", ENGINE_CUDA)"), op);
            assertTrue(rnn.contains("PLATFORM_CHECK(" + op + ", ENGINE_CUDA)"), op);
            assertTrue(source("platform/cudnn/cudnnUtils.h").contains("DECLARE_PLATFORM(" + op + ", ENGINE_CUDA);"), op);
        }
        // CHECK admits only h0 (rank-2 input #4); maxTimeStep forms keep the native time loop.
        assertTrue(rnn.contains("width == 4 || width == 5"));
        assertTrue(rnn.contains("h0->rankOf() == 2"));
        // Both bias halves reach cuDNN at the address it reports for each linear layer (bW = b[0:nU] with
        // linLayerID 0, bR = b[nU:2nU] with linLayerID 1); no host read-back of the lengths.
        assertTrue(rnn.contains("biasesData + static_cast<LongType>(hiddenSize) * elementSize"));
        assertTrue(rnn.contains("copyRnnLinLayerV8(handle, rnnDesc, 0, weightsSize, weightsSpace, 0,"));
        assertTrue(rnn.contains("copyRnnLinLayerV8(handle, rnnDesc, 0, weightsSize, weightsSpace, 1,"));
        assertTrue(rnn.contains("copyRnnLinLayerLegacy(handle, rnnDesc, 0, xDescList.get(0), wDesc, weightsSpace, 0,"));
        assertTrue(rnn.contains("copyRnnLinLayerLegacy(handle, rnnDesc, 0, xDescList.get(0), wDesc, weightsSpace, 1,"));
        assertFalse(rnn.contains("bufferInHost"));
        assertTrue(rnn.contains("CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED"));
        Path cudnn = root().resolve("libnd4j/include/ops/declarable/platform/cudnn");
        // Orphan bodies with no reachable op: simple_rnn (renamed), global pooling (adaptive_* reduce natively;
        // pooling2d/3d and reduce_mean already have cuDNN helpers), instance norm (no native op).
        for (String removed : List.of("simple_rnn.cu", "global_pooling.cu", "instancenorm.cu"))
            assertFalse(Files.exists(cudnn.resolve(removed)), removed);
        assertFalse(source("platform/cudnn/CudnnVersionProvider.h").contains("instance_norm"));
        assertFalse(source("platform/cudnn/CudnnVersionProvider.h").contains("CUDNN_INSTANCE_NORM_VERSION"));
        // gru never reads back: every sample runs the full sequence and the host lengths are built in place.
        // Weights go to the cuDNN-reported addresses. cuDNN CUDNN_GRU is linear-before-reset only: the CHECK admits
        // linearBeforeReset (default true when no B arg) and rejects reset-before-linear, which stays native. The
        // optional recurrent cell bias bRc (input 5) is the recurrent bias of linear layer 5; layers 3/4 get zeros.
        String gru = source("platform/cudnn/gru.cu");
        assertFalse(gru.contains("bufferInHost"));
        assertTrue(gru.contains("copyRnnLinLayerV8("));
        assertTrue(gru.contains("const bool linearBeforeReset = block.numB() > 0 ? B_ARG(0) : true;"));
        assertTrue(gru.contains("req.expectTrue(makeInfoVariable(linearBeforeReset, \"LINEAR_BEFORE_RESET\")"));
        assertTrue(gru.contains("cuDNN has no reset-before-linear GRU"));
        assertFalse(gru.contains("B_ARG(0) : false"));
        assertTrue(gru.contains("g == kGruGates - 1 ? bRcData : nullptr"));
        assertTrue(gru.contains("block.width() == 5 || block.width() == 6"));
        // lstmLayer reads the caller's sequence lengths back exactly once (cudnnSetRNNDataDescriptor takes a host
        // array), only when the caller supplied them; cell clipping uses the v8 API; activations are checked by id.
        String lstm = source("platform/cudnn/lstmLayer.cu");
        assertEquals(1, lstm.split("bufferInHost", -1).length - 1);
        assertTrue(lstm.contains("const int *lengths = bufferInHost<int>(*devSeqLengths);"));
        assertTrue(lstm.contains("cudnnRNNSetClip_v8"));
        assertTrue(lstm.contains("copyRnnLinLayerV8("));
        assertTrue(lstm.contains("makeInfoVariable(0, \"tanh\")"));
    }

    @Test
    void cudnnHelpersThatCannotMatchNativeAreGoneAndNoHostSyncRemains() throws IOException {
        Path cudnn = root().resolve("libnd4j/include/ops/declarable/platform/cudnn");
        // layernorm.cu (batch statistics, never admitted), activations_extended.cu (no softplus mode, different
        // hard-sigmoid, phantom gelu/mish/hardswish names) and conv1d.cu (duplicate of the conv2d route) are deleted.
        for (String removed : List.of("layernorm.cu", "activations_extended.cu", "conv1d.cu"))
            assertFalse(Files.exists(cudnn.resolve(removed)), removed);
        // Helpers whose result differs from native (relu6/max/min and reduce_max/reduce_min NaN handling, softplus,
        // hard sigmoid) or whose body was the native algorithm (biasadd_bp, sconv2d_bp) stay unregistered, as does
        // batchnorm_bp (cuDNN differentiates through batch statistics, native through the supplied mean and variance).
        List<String> removedHelpers = List.of("relu6", "relu_bp", "relu6_bp", "softplus", "hardsigmoid", "maximum",
                "minimum", "reduce_max", "reduce_min", "biasadd_bp", "layer_norm", "layer_norm_bp", "sconv2d_bp",
                "gelu", "mish", "hardswish", "batchnorm_bp");
        String allSources = "";
        try (Stream<Path> paths = Files.walk(cudnn)) {
            for (Path path : (Iterable<Path>) paths.filter(Files::isRegularFile)::iterator) {
                String body = Files.readString(path);
                allSources += body;
                Set<String> helpers = names(body, NAMED_HELPER);
                for (String name : removedHelpers) assertFalse(helpers.contains(name), name + " in " + path);
                assertFalse(body.contains("cudaStreamSynchronize"), path.toString());
                assertFalse(body.contains("cudaDeviceSynchronize"), path.toString());
            }
        }
        assertFalse(source("platform/cudnn/CudnnVersionProvider.h").contains("LAYER_NORM"));
        // No legacy cuDNN helper: Neg/Sqrt were one memory-bound pass with native's traffic plus host
        // descriptor setup, so they could never beat the native kernel they preempted.
        assertFalse(Pattern.compile("DECLARE_PLATFORM_(?:TRANSFORM_[A-Z]+|REDUCE3)\\s*\\(|PLATFORM_(?:TRANSFORM_[A-Z]+|REDUCE3)_(?:IMPL|CHECK)\\s*\\(")
                .matcher(allSources).find());
        // Host reads left in the cuDNN helpers: the bufferInHost definition and lstmLayer's caller-supplied lengths.
        assertEquals(2, allSources.split("bufferInHost", -1).length - 1);
        // CTC uses the device-memory v8 API, never mutates its inputs and never reads lengths in the CHECK.
        String ctc = source("platform/cudnn/ctcloss.cu");
        assertTrue(ctc.contains("cudnnCTCLoss_v8("));
        assertTrue(ctc.contains("cudnnGetCTCLossWorkspaceSize_v8("));
        assertFalse(ctc.contains("permutei"));
        assertFalse(ctc.contains("bufferInHost"));
        assertFalse(ctc.contains(".e<"));
        assertTrue(source("platform/cudnn/cudnnUtils.h").contains("cudnnSetCTCLossDescriptor_v9("));
        // LRN: native normalises the last axis with alpha (not alpha / n).
        String lrn = source("platform/cudnn/lrn.cu");
        assertTrue(lrn.contains("alpha * static_cast<double>(lrnN)"));
        assertTrue(lrn.contains("input->rankOf() - 1"));
        // Softmax / log-softmax describe real strides instead of packed set4D shapes.
        for (String file : List.of("softmax.cu", "log_softmax.cu")) {
            String body = source("platform/cudnn/" + file);
            assertTrue(body.contains("setCudnnSoftmaxTensors("), file);
            assertFalse(body.contains("set4D("), file);
        }
    }

    @Test
    void lrnHelpersAdmitOnlyTheSymmetricWindow() throws IOException {
        // Native lrn takes an optional INT arg 1 (depthAfter) for an asymmetric window (an even ONNX LRN size).
        // cuDNN, oneDNN and ARM Compute only have the centred 2 * depth + 1 window, so every helper CHECK must
        // decline an asymmetric one before invocation.
        for (String file : List.of("platform/cudnn/lrn.cu", "platform/mkldnn/lrn.cpp", "platform/armcompute/lrn.cpp")) {
            String body = source(file);
            assertTrue(body.contains("helpers::lrnWindowIsSymmetric(block)"), file);
            assertTrue(body.contains("\"LRN_SYMMETRIC_WINDOW\""), file);
        }
        // cuDNN declares both a forward and a backward helper: both CHECKs carry the window requirement.
        String cudnn = source("platform/cudnn/lrn.cu");
        assertEquals(2, cudnn.split("helpers::lrnWindowIsSymmetric\\(block\\)", -1).length - 1);
        // ARM Compute CROSS_MAP normalises the channel of the data layout; native lrn normalises the last axis, so the
        // tensor must be described as NHWC (channel = last axis), not NCHW (which would normalise axis 1).
        String arm = source("platform/armcompute/lrn.cpp");
        assertTrue(arm.contains("arm_compute::DataLayout::NHWC"));
        assertFalse(arm.contains("arm_compute::DataLayout::NCHW"));
        // The window halves are read through the shared helpers, never INT_ARG(1) without a size check.
        String header = source("helpers/lrn.h");
        assertTrue(header.contains("lrnDepthBefore("));
        assertTrue(header.contains("lrnDepthAfter("));
        assertTrue(header.contains("lrnWindowIsSymmetric("));
    }

    @Test
    void armTypedTransformsAndHardSigmoidAreExact() throws IOException {
        String header = source("platform/armcompute/armcomputeUtils.h");
        Path arm = root().resolve("libnd4j/include/ops/declarable/platform/armcompute");
        // A legacy helper preempts native whenever its CHECK passes. One-pass memory-bound ACL transforms
        // (per-call configure/import, often plus a fix-up pass) and the 2-pass Expm1/Log1p/LogSigmoid
        // compositions cannot beat the one-pass native kernel, so they are gone.
        for (String removed : List.of("abs.cpp", "neg.cpp", "sqrt.cpp", "rsqrt.cpp", "floor.cpp", "round.cpp",
                "reciprocal.cpp", "expm1.cpp", "log1p.cpp", "logsigmoid.cpp"))
            assertFalse(Files.exists(arm.resolve(removed)), removed);
        Set<String> armLegacy = names(header, Pattern.compile("DECLARE_PLATFORM_TRANSFORM_([A-Z]+\\([A-Za-z0-9_]+)\\s*,"));
        assertEquals(Set.of("STRICT(Exp", "STRICT(Log", "STRICT(Swish", "STRICT(GELU"), armLegacy);
        // The compute-bound survivors (NEON vs scalar libm) still pay ACL setup and a fixupEdges pass, so
        // they are admitted only from kArmLegacyTranscendentalMinLength elements.
        assertTrue(header.contains("kArmLegacyTranscendentalMinLength = sd::LongType{1} << 17"));
        for (String file : List.of("exp.cpp", "log.cpp", "gelu.cpp", "swish.cpp"))
            assertTrue(source("platform/armcompute/" + file).contains("kArmLegacyTranscendentalMinLength"), file);
        // Native HardSigmoid is min(1, max(0, 0.2x + 0.5)); ACL HARD_SWISH ignores a/b (x * relu6(x + 3) / 6).
        String hardSigmoid = source("platform/armcompute/hardsigmoid.cpp");
        assertTrue(hardSigmoid.contains("ActivationFunction::LINEAR, 0.2f, 0.5f"));
        assertTrue(hardSigmoid.contains("ActivationFunction::LU_BOUNDED_RELU, 1.0f"));
        assertFalse(hardSigmoid.contains("ActivationFunction::HARD_SWISH"));
        // No ARM helper may register under the CPU engine.
        try (Stream<Path> paths = Files.walk(arm)) {
            for (Path path : (Iterable<Path>) paths.filter(Files::isRegularFile)::iterator)
                assertFalse(Files.readString(path).matches("(?s).*PLATFORM_(?:IMPL|CHECK)\\s*\\([A-Za-z_0-9]+\\s*,\\s*ENGINE_CPU\\s*\\).*"),
                        path.toString());
        }
    }

    @Test
    void phantomAttentionApisAreNotNativeAliases() throws IOException {
        assertNoHelpers(List.of("multi_head_attention", "multi_head_attention_bp", "self_attention", "additive_attention"));
        String nativeAttention = source("generic/nn/multi_head_dot_product_attention.cpp");
        assertTrue(nativeAttention.contains("CUSTOM_OP_IMPL(multi_head_dot_product_attention, 7, -1, false, 0, 2)"));
        assertTrue(nativeAttention.contains("auto Wo = INPUT_VARIABLE(6)"));
        assertTrue(nativeAttention.contains("int normalization = INT_ARG(0)"));
        assertTrue(nativeAttention.contains("int weights = INT_ARG(1)"));
        assertTrue(source("platform/mps/mps_attention.mm").contains("PLATFORM_IMPL(multi_head_dot_product_attention, ENGINE_MPS)"));
        // The MLIR engine has no attention lowering (its former FUSED_ATTENTION case copied Q into the
        // output), so no MLIR attention helper may preempt the generic op.
        assertFalse(Files.exists(root().resolve("libnd4j/include/ops/declarable/platform/mlir/attention/attention.cpp")));
        String mlirEngine = Files.readString(root().resolve("libnd4j/include/mlir/runtime/MLIREngine.cpp"));
        assertFalse(mlirEngine.contains("case sd::graph::TritonOpCategory::FUSED_ATTENTION"));
        assertTrue(mlirEngine.contains("for (auto ta : params.tArgs)"), "tArgs must key the MLIR kernel cache");
        // Never-admitted attention stubs stay unregistered.
        assertFalse(Files.exists(root().resolve("libnd4j/include/ops/declarable/platform/cudnn/flash_attention.cu")));
        assertFalse(source("platform/mkldnn/mkldnnUtils.h").contains("flash_attention_bp"));
        assertFalse(source("platform/mkldnn/mkldnnUtils.h").contains("dot_product_attention_v2_bp"));
        String onednnFlash = source("platform/mkldnn/flash_attention.cpp");
        assertFalse(onednnFlash.contains("PLATFORM_IMPL(flash_attention_bp"));
        // Execute-time logical tensor ids must match the build ids (value=2, scale=4, output=7).
        assertTrue(onednnFlash.contains("dg::logical_tensor(7, dt, out_shape, out_strides)"));
        assertTrue(onednnFlash.contains("block.numB() > 0 ? B_ARG(0) : true"));
    }

    @Test
    void unaryHelpersUseTypedFamilyRegistrationsAndTheLiveRawEntry() throws IOException {
        assertNoHelpers(List.of("exp", "log", "sqrt", "abs", "neg", "sin", "cos", "Exp", "Log", "Sqrt", "Abs", "Neg",
                "Exp_bp", "Log_bp", "Sqrt_bp", "Abs_bp", "square_bp"));
        String legacy = source("PlatformHelperLegacy.h");
        assertTrue(legacy.contains("enum class LegacyOpFamily"));
        assertTrue(legacy.contains("family == other.family"));
        assertFalse(legacy.contains("const char *prefix"));
        assertTrue(source("OpRegistrator.h").contains("registerHelperLegacy"));
        String registry = source("impl/OpRegistrator.cpp");
        assertTrue(registry.contains("_legacyHelpers.find({family, opNum, engine})"));
        assertTrue(registry.contains("isUsableWithVersionCheck(block)"));
        assertTrue(registry.contains("failed after invocation"));
        for (String backend : List.of("cpu", "cuda")) {
            String suffix = backend.equals("cpu") ? "cpp" : "cu";
            String raw = Files.readString(root().resolve("libnd4j/include/legacy/" + backend
                    + "/NativeOpExecutioner_transform." + suffix));
            for (String family : List.of("TRANSFORM_SAME", "TRANSFORM_FLOAT", "TRANSFORM_STRICT"))
                assertTrue(raw.contains("LegacyOpFamily::" + family), backend + "/" + family);
        }
        for (String kind : List.of("Strict", "Same", "Float"))
            assertTrue(source("impl/LegacyTransform" + kind + "Op.cpp").contains("helperPolicy(block)"));
        String floating = source("impl/LegacyTransformFloatOp.cpp");
        assertTrue(floating.contains("DataTypeUtils::pickFloatingType"));
        assertTrue(floating.contains("setSameMode(false)"));
        assertTrue(floating.contains("setAllowedOutputTypes({ALL_FLOATS})"));
        String mlir = source("platform/mlir/elementwise/unary_ops.cpp");
        for (String identity : List.of("FLOAT(Sqrt", "FLOAT(RSqrt", "SAME(Abs", "SAME(Neg", "SAME(Reciprocal",
                "STRICT(Sin", "STRICT(Cosine", "SAME(Ceiling", "SAME(Round"))
            assertTrue(mlir.contains("DECLARE_PLATFORM_TRANSFORM_" + identity), identity);
        for (String identity : List.of("STRICT(Exp", "STRICT(Log"))
            assertFalse(mlir.contains("DECLARE_PLATFORM_TRANSFORM_" + identity), identity);
        assertTrue(mlir.contains("legacyMlirUsable"));
    }

    @Test
    void reduce3DotIsATypedHostOnlyLegacyHelper() throws IOException {
        // The only declarable "dot" is DECLARE_SYN(dot, matmul): a synonym that carries matmul's
        // descriptor hash, so a platform helper registered under the name "dot" is never reached.
        // The vector dot product helper is the legacy reduce3 Dot family checked below.
        assertTrue(nativeNames().contains("dot"));
        assertTrue(source("generic/blas/matmul.cpp").contains("DECLARE_SYN(dot, matmul)"));
        for (String backend : BACKENDS) {
            Path directory = root().resolve("libnd4j/include/ops/declarable/platform/" + backend);
            try (Stream<Path> paths = Files.walk(directory)) {
                for (Path path : (Iterable<Path>) paths.filter(Files::isRegularFile)::iterator)
                    assertFalse(names(Files.readString(path), NAMED_HELPER).contains("dot"), "dot in " + path);
            }
        }
        String legacy = source("PlatformHelperLegacy.h");
        assertTrue(legacy.contains("TRANSFORM_STRICT, REDUCE3 }"));
        // Every family has a dispatch hook; the hookless SCALAR family is gone.
        assertFalse(Pattern.compile("LegacyOpFamily\\s*\\{[^}]*\\bSCALAR\\b").matcher(legacy).find());
        assertTrue(legacy.contains("opNum == sd::reduce3::Ops::Dot"));
        String boilerplate = Files.readString(root().resolve("libnd4j/include/system/platform_boilerplate.h"));
        assertTrue(boilerplate.contains("DECLARE_PLATFORM_LEGACY_F(REDUCE3, sd::reduce3::Ops::OP_ENUM_ENTRY"));
        assertFalse(boilerplate.contains("PLATFORM_SCALAR_OP"));
        String registry = source("impl/OpRegistrator.cpp");
        assertTrue(registry.contains("bool OpRegistrator::tryInvokeHelperLegacyReduce3("));
        assertTrue(registry.contains("family == platforms::LegacyOpFamily::REDUCE3 || extraParams != nullptr"));
        String cpuReduce = Files.readString(root().resolve("libnd4j/include/legacy/cpu/NativeOpExecutioner_reduce.cpp"));
        assertTrue(cpuReduce.contains("tryInvokeHelperLegacyReduce3("));
        String cudaReduce = Files.readString(root().resolve("libnd4j/include/legacy/cuda/NativeOpExecutioner_reduce.cu"));
        assertFalse(cudaReduce.contains("tryInvokeHelperLegacyReduce3"), "no CUDA reduce3 helper exists");
        assertTrue(source("impl/LegacyReduce3Op.cpp").contains("helperPolicy(block)"));
        String dot = source("platform/accelerate/dot.cpp");
        assertTrue(dot.contains("PLATFORM_REDUCE3_IMPL(Dot, ENGINE_ACCELERATE)"));
        assertTrue(dot.contains("PLATFORM_REDUCE3_CHECK(Dot, ENGINE_ACCELERATE)"));
        assertTrue(dot.contains("cblas_sdot(") && dot.contains("cblas_ddot("));
        // Same chunking and in-order merge as native Reduce3::execScalar.
        assertTrue(dot.contains("sd::math::sd_min<int>(64, sd::env_maxThreads())"));
        assertTrue(dot.contains("samediff::Threads::parallel_for(func, 0, length, 1, maxThreads)"));
        // Admitted only where each native chunk is long enough for cblas to repay its dispatch.
        assertTrue(dot.contains("kAccelerateDotMinElementsPerThread"));
        assertTrue(source("platform/accelerate/accelerateUtils.h")
                .contains("DECLARE_PLATFORM_REDUCE3(Dot, ENGINE_ACCELERATE);"));
    }

    @Test
    void accelerateLegacyTransformsUseTypedFamilyRegistrations() throws IOException {
        assertNoHelpers(List.of("truncate", "log10"));
        List<String> legacyNames = List.of("tan", "asin", "acos", "atan", "sinh", "cosh", "atanh", "asinh", "acosh",
                "sign", "ceil", "floor", "round", "reciprocal", "rsqrt", "log1p", "expm1");
        Set<String> nativeNames = nativeNames();
        for (String name : legacyNames)
            if (!name.equals("floor") && !name.equals("log1p")) assertFalse(nativeNames.contains(name), name);
        // floor/log1p are DECLARE_SYN aliases that carry Floor's/Log1p's descriptor hash.
        assertTrue(source("generic/transforms/floor.cpp").contains("DECLARE_SYN(floor, Floor)"));
        assertTrue(source("generic/linalg/log1p.cpp").contains("DECLARE_SYN(log1p, Log1p)"));
        Path accelerate = root().resolve("libnd4j/include/ops/declarable/platform/accelerate");
        try (Stream<Path> paths = Files.walk(accelerate)) {
            for (Path path : (Iterable<Path>) paths.filter(Files::isRegularFile)::iterator) {
                Set<String> helpers = names(Files.readString(path), NAMED_HELPER);
                for (String name : legacyNames)
                    assertFalse(helpers.contains(name), "Unreachable registration " + name + " in " + path);
            }
        }
        String header = source("platform/accelerate/accelerateUtils.h");
        for (String identity : List.of("STRICT(Tan", "STRICT(ASin", "STRICT(ACos", "STRICT(ATan", "STRICT(Sinh",
                "STRICT(Cosh", "STRICT(ATanh", "STRICT(ASinh", "STRICT(ACosh", "STRICT(Sin", "STRICT(Cosine",
                "STRICT(Exp", "STRICT(Log"))
            assertTrue(header.contains("DECLARE_PLATFORM_TRANSFORM_" + identity + ", ENGINE_ACCELERATE)"), identity);
        // Memory-bound one-pass ops (single-threaded vForce/vDSP vs multithreaded native) and the scalar-loop
        // Sign have no legacy helper: each would preempt a faster native kernel.
        for (String identity : List.of("FLOAT(Sqrt", "SAME(Abs", "SAME(Neg", "SAME(Ceiling", "SAME(Floor", "SAME(Sign"))
            assertFalse(header.contains("DECLARE_PLATFORM_TRANSFORM_" + identity + ", ENGINE_ACCELERATE)"), identity);
        // vForce runs block by block on native's thread count with the edge fix-up fused (no extra pass),
        // and each CHECK admits only enough elements per native thread to repay the vendor call.
        for (String file : List.of("trigonometric.cpp", "transcendental.cpp"))
            assertTrue(source("platform/accelerate/" + file).contains("legacyedges::fusedUnary<"), file);
        assertTrue(source("platform/accelerate/trigonometric.cpp").contains("kAccelerateTrigMinElementsPerThread"));
        assertTrue(source("platform/accelerate/transcendental.cpp").contains("kAccelerateExpLogMinElementsPerThread"));
        // vvasinh is only equivalent because native ASinh evaluates libm asinh, not log(x + sqrt(x^2 + 1)).
        String math = Files.readString(root().resolve("libnd4j/include/math/templatemath.h"));
        assertTrue(math.contains("asinhf(static_cast<float>(val))"));
        assertFalse(math.contains("sd_log<Z, Z>(sd_sqrt<Z, Z>(sd_pow<T, T, Z>(val, (T)2) + (Z)1.f) + (Z)val)"));
    }

    @Test
    void retainedCopyAndMpsContractsHaveRealSourceAndDeviceRoutes() throws IOException {
        for (String copy : List.of("armcompute/copy.cpp", "accelerate/blas_extra.cpp"))
            assertTrue(source("platform/" + copy).contains("INPUT_VARIABLE(1)"), copy);
        String attention = source("platform/mps/mps_attention.mm");
        assertTrue(attention.contains("project(q, 0, 3)"));
        assertTrue(attention.contains("project(k, 1, 4)"));
        assertTrue(attention.contains("project(v, 2, 5)"));
        assertTrue(attention.contains("axis:rank - 2"));
        assertTrue(attention.contains("runWithMTLCommandQueue"));
        assertFalse(attention.contains("numHeads = INT_ARG(0)"));
        assertFalse(attention.contains("std::vector<float>"));
        // MPS keeps only compute-bound helpers; the host-loop / per-call-copy elementwise, math and
        // activation helpers (and the never-registered legacyUnaryMPS bridge) are gone.
        Path mps = root().resolve("libnd4j/include/ops/declarable/platform/mps");
        for (String gone : List.of("mps_elementwise.mm", "mps_math.mm", "mps_activations.mm",
                "mps_activations_ext.mm", "mps_normalization.mm"))
            assertFalse(Files.exists(mps.resolve(gone)), gone);
        String mpsHeader = source("platform/mps/mpsUtils.h");
        assertFalse(mpsHeader.contains("legacyUnaryMPS"));
        Set<String> mpsHelpers = new HashSet<>();
        Matcher declared = Pattern.compile("DECLARE_PLATFORM\\((\\w+), ENGINE_MPS\\)").matcher(mpsHeader);
        while (declared.find()) mpsHelpers.add(declared.group(1));
        assertEquals(Set.of("matmul", "batched_gemm", "conv2d", "dot_product_attention",
                "multi_head_dot_product_attention"), mpsHelpers);
        String conv = source("platform/mps/mps_conv.mm");
        assertTrue(conv.contains("convolution2DWithSourceTensor"));
        assertTrue(conv.contains("output->assign(&dense)"), "conv2d output carries permuted strides");
        // The CHECK stays O(1): non-finite operands are detected by a device reduction in the
        // same graph run and answered with native's result, never by a host scan.
        assertFalse(conv.contains("std::isfinite"), "no per-call host scan in the MPS conv2d path");
        assertTrue(conv.contains("isFiniteWithTensor"));
        assertTrue(conv.contains("targetTensors:@[result, inputFinite, weightsFinite]"));
        assertTrue(conv.contains("ConvolutionUtils::conv2d(block, input, weights, bias, output"));
    }

    @Test
    void everyDeclaredMiopenHelperHasAnImplAndACheck() throws IOException {
        Pattern declared = Pattern.compile("(?m)^\\s*DECLARE_PLATFORM\\s*\\(\\s*(\\w+)\\s*,\\s*ENGINE_ZLUDA_AMD\\s*\\)");
        Pattern implemented = Pattern.compile("(?m)^\\s*PLATFORM_IMPL\\s*\\(\\s*(\\w+)\\s*,\\s*ENGINE_ZLUDA_AMD\\s*\\)");
        Pattern checked = Pattern.compile("(?m)^\\s*PLATFORM_CHECK\\s*\\(\\s*(\\w+)\\s*,\\s*ENGINE_ZLUDA_AMD\\s*\\)");
        Set<String> declarations = names(source("platform/miopen/miopenUtils.h"), declared);
        Set<String> impls = new HashSet<>();
        Set<String> checks = new HashSet<>();
        Path miopen = root().resolve("libnd4j/include/ops/declarable/platform/miopen");
        try (Stream<Path> paths = Files.walk(miopen)) {
            for (Path path : (Iterable<Path>) paths.filter(p -> p.toString().endsWith(".cpp"))::iterator) {
                String body = Files.readString(path);
                impls.addAll(names(body, implemented));
                checks.addAll(names(body, checked));
            }
        }
        // The pooling, conv3d and depthwise helpers were declared without bodies; they are now ported.
        assertTrue(declarations.containsAll(List.of("conv2d", "conv2d_bp", "conv3dnew", "conv3dnew_bp",
                "depthwise_conv2d", "depthwise_conv2d_bp", "avgpool2d", "avgpool2d_bp", "avgpool3dnew",
                "avgpool3dnew_bp", "maxpool2d", "maxpool2d_bp", "maxpool3dnew", "maxpool3dnew_bp")), declarations.toString());
        Set<String> nativeNames = nativeNames();
        for (String name : declarations) {
            assertTrue(impls.contains(name), "DECLARE_PLATFORM(" + name + ", ENGINE_ZLUDA_AMD) has no PLATFORM_IMPL");
            assertTrue(checks.contains(name), "DECLARE_PLATFORM(" + name + ", ENGINE_ZLUDA_AMD) has no PLATFORM_CHECK");
            assertTrue(nativeNames.contains(name), "MIOpen helper for a name that is not a native op: " + name);
        }
        // and nothing is implemented or checked without a declaration
        assertEquals(declarations, impls);
        assertEquals(declarations, checks);
    }

    @Test
    void mlirDoesNotReintroducePhantomScatterVariants() throws IOException {
        Set<String> nativeNames = nativeNames();
        assertTrue(nativeNames.contains("scatter_upd"));
        assertTrue(nativeNames.contains("scatter_nd"));
        Path mlir = root().resolve("libnd4j/include/ops/declarable/platform/mlir");
        try (Stream<Path> paths = Files.walk(mlir)) {
            for (Path path : (Iterable<Path>) paths.filter(p -> p.toString().endsWith(".cpp"))::iterator) {
                for (String name : names(Files.readString(path), NAMED_HELPER)) {
                    if (name.startsWith("scatter")) {
                        assertTrue(nativeNames.contains(name), "Phantom MLIR scatter helper " + name + " in " + path);
                    }
                }
            }
        }
    }

    @Test
    void noPlatformHelperTakesTheNativeCpuEngineAndVlmOpsAreNativeOnly() throws IOException {
        // A helper under ENGINE_CPU is indistinguishable from native in dispatch and in every engine
        // toggle; every platform/ directory wraps an external library and must use its own engine.
        Pattern cpuEngineRegistration = Pattern.compile(
                "(?:DECLARE_PLATFORM|PLATFORM_IMPL|PLATFORM_CHECK)[A-Z0-9_]*\\s*\\([^()]*\\bENGINE_CPU\\b");
        Path platform = root().resolve("libnd4j/include/ops/declarable/platform");
        try (Stream<Path> paths = Files.walk(platform)) {
            for (Path path : (Iterable<Path>) paths.filter(Files::isRegularFile)::iterator) {
                String file = path.toString();
                if (!(file.endsWith(".h") || file.endsWith(".cpp") || file.endsWith(".cu") || file.endsWith(".mm")))
                    continue;
                assertFalse(cpuEngineRegistration.matcher(Files.readString(path)).find(),
                        "Platform helper registered under ENGINE_CPU in " + path);
            }
        }
        // The GGML-backed vlm helpers diverged from every native vlm_* contract (args, layouts,
        // dtypes, numHeads, causal masking) and paid a 64-256 MB context plus copy-in/out per call;
        // they were removed with their GGML support code and build wiring.
        assertFalse(Files.exists(platform.resolve("vlm")), "platform/vlm must not return");
        Set<String> nativeNames = nativeNames();
        for (String op : List.of("vlm_vision_encode", "vlm_image_embed", "vlm_patch_embed", "vlm_cross_attention",
                "vlm_multimodal_fusion", "vlm_vision_projection", "vlm_image_preprocess", "vlm_2d_position_encode")) {
            assertTrue(nativeNames.contains(op), "native " + op);
        }
        String options = Files.readString(root().resolve("libnd4j/cmake/Options.cmake"));
        assertFalse(options.contains("option(HELPERS_vlm"), "HELPERS_vlm option must not return");
        assertTrue(options.contains("if(HELPERS_vlm)") && options.contains("FATAL_ERROR"),
                "a vlm helper request must fail closed");
        for (String cmake : List.of("libnd4j/cmake/HelperConfiguration.cmake", "libnd4j/cmake/MainBuildFlow.cmake")) {
            String text = Files.readString(root().resolve(cmake));
            assertFalse(text.contains("platform/vlm") || text.contains("setup_vlm") || text.contains("HAVE_VLM"), cmake);
        }
    }
}
