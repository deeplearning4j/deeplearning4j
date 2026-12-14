/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.optraits;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/** Source identities only; this is not backend execution/parity evidence. */
@Tag(TagNames.BACKEND_FREE)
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
        // assign's same-shape, same-dtype case is now the accelerate.cast CAST/1 identity row
        // (AccelerateCastPrimitive, accelerateOps.cpp's addCastRows); its hand PLATFORM_IMPL/
        // PLATFORM_CHECK pair is deleted from blas_extra.cpp, which now has none left.
        assertFalse(source("platform/accelerate/blas_extra.cpp").contains("PLATFORM_IMPL(assign, ENGINE_ACCELERATE)"));
        assertFalse(source("platform/accelerate/blas_extra.cpp").contains("PLATFORM_CHECK(assign, ENGINE_ACCELERATE)"));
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
        // static_rnn / dynamic_rnn are real native ops, served by the derived DENSE_RECURRENCE/1 ELMAN_RNN rows
        // (cudnnOps.cu) and their vendor primitive; the hand PLATFORM_IMPL/CHECK pair and its DECLAREs are gone.
        Set<String> nativeNames = nativeNames();
        assertTrue(nativeNames.contains("static_rnn"));
        assertTrue(nativeNames.contains("dynamic_rnn"));
        String rnn = source("platform/cudnn/static_dynamic_rnn.cu");
        Set<String> rnnHelpers = names(rnn, NAMED_HELPER);
        Set<String> declaredHelpers = names(source("platform/cudnn/cudnnUtils.h"), NAMED_HELPER);
        for (String op : List.of("static_rnn", "dynamic_rnn")) {
            assertFalse(rnnHelpers.contains(op), op);
            assertFalse(declaredHelpers.contains(op), op);
        }
        assertTrue(rnn.contains("class CudnnElmanRnnPrimitive final : public CudnnStatefulVendorPrimitive"));
        assertTrue(source("platform/cudnn/cudnnOps.cu").contains("DenseRecurrenceOpKind::ELMAN_RNN"));
        // The operand roles, the tanh cell, the split bias and the layout come from the central region decode; the
        // maxTimeStep lengths only through the shared value-baked reader (no local width/rank decode).
        assertTrue(rnn.contains("kernelspec::decodeDenseRecurrenceRegion(call)"));
        assertTrue(rnn.contains("region.splitBias"));
        assertTrue(rnn.contains("cudnnRnnHostSeqLengths(call, region.seqLenInput"));
        assertFalse(Pattern.compile("\\b(?:INT_ARG|B_ARG|T_ARG)\\s*\\(").matcher(rnn.replaceAll("//[^\\n]*", "")).find());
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
        // linearBeforeReset and the operand roles are the central region decode, never a local B_ARG / width read.
        assertTrue(gru.contains("if (!region.linearBeforeReset) return \"cuDNN has no reset-before-linear GRU\";"));
        assertFalse(Pattern.compile("\\bB_ARG\\s*\\(").matcher(gru.replaceAll("//[^\\n]*", "")).find());
        assertFalse(gru.contains("B_ARG(0) : false"));
        assertTrue(gru.contains("biasData + (kGruGates + s) * nOut * dataTypeSize"));
        assertTrue(gru.contains("region.bRcInput"));
        // lstmLayer never reads the caller's sequence lengths back: cudnnSetRNNDataDescriptor's host array is admitted
        // only through the central value-baked gates (host copy already current; device-produced or unstable
        // captured lengths decline). Cell clipping uses the v8 API; activations are checked against the shared ids.
        String lstm = source("platform/cudnn/lstmLayer.cu");
        assertEquals(0, lstm.split("bufferInHost", -1).length - 1);
        assertTrue(lstm.contains("kernelspec::isValueBakedInput(call, seqLenInput)"));
        assertTrue(lstm.contains("kernelspec::hostCurrentValues(seqLen)"));
        assertTrue(lstm.contains("cudnnRNNSetClip_v8"));
        assertTrue(lstm.contains("copyRnnLinLayerV8("));
        assertTrue(lstm.contains("kernelspec::recurrentActivationId(kernelspec::RecurrentActivationId::TANH)"));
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
        // No host read-back is left in the cuDNN helpers: caller-supplied lengths (lstmLayer seqLen, Elman maxTimeStep)
        // are read only through the central value-baked gates, which never sync (a stale host copy declines).
        assertEquals(0, allSources.split("bufferInHost", -1).length - 1);
        assertTrue(source("platform/cudnn/lstmLayer.cu").contains("kernelspec::hostCurrentValues("));
        // No cuDNN CTC row (ADR-0184): cudnnCTCLoss_v8 applies a softmax that native's ctc_loss does not, and the road
        // back to native's result was a native kernel editing the vendor's loss and gradient after the call. The row,
        // its label-packing kernel, the CTC descriptor wrapper and the shared completion helper are gone.
        for (String gone : List.of("ctcloss.cu", "cudnnCtcPrimitives.h"))
            assertFalse(Files.exists(cudnn.resolve(gone)), gone);
        for (String gone : List.of("helpers/ctcSoftmaxCompletion.h", "helpers/cuda/ctcSoftmaxCompletion.cu"))
            assertFalse(Files.exists(root().resolve("libnd4j/include/ops/declarable/" + gone)), gone);
        for (String call : List.of("cudnnCTCLoss_v8(", "cudnnGetCTCLossWorkspaceSize_v8(", "cudnnSetCTCLossDescriptor",
                "CTCLossDesc", "cudnnCtcRows", "ctcSoftmaxCompletion", "cudnn.ctc", "CUDNN_CTC_DEVICE_API_VERSION"))
            assertFalse(allSources.contains(call), "cuDNN registers no CTC op: " + call);
        assertFalse(source("platform/cudnn/cudnnUtils.h").contains("CTC_LOSS"));
        // LRN: native normalises the last axis with alpha (not alpha / n). The region carries alpha * n once,
        // centrally (NormRegion.cpp); every vendor reads lrn_alpha_times_window.
        String lrn = source("platform/cudnn/lrn.cu");
        assertTrue(lrn.contains("region.lrnAlphaTimesWindow"));
        assertTrue(lrn.contains("input->rankOf() - 1"));
        assertTrue(Files.readString(root().resolve("libnd4j/include/graph/kernelspec/impl/NormRegion.cpp"))
                .contains("contract.args.lrnAlpha * static_cast<double>(window)"));
        // Softmax / softmax_bp describe real strides instead of packed set4D shapes. The hand-written
        // softmax.cu / log_softmax.cu pairs are gone; the cuDNN NORM/1 rows run in cudnnPrimitives.cu.
        Path cudnnDir = root().resolve("libnd4j/include/ops/declarable/platform/cudnn");
        for (String file : List.of("softmax.cu", "log_softmax.cu"))
            assertFalse(Files.exists(cudnnDir.resolve(file)), file);
        String cudnnNorm = source("platform/cudnn/cudnnPrimitives.cu");
        assertTrue(cudnnNorm.contains("setCudnnSoftmaxTensors("));
        assertFalse(cudnnNorm.contains("set4D("));
    }

    @Test
    void lrnHelpersAdmitOnlyTheSymmetricWindow() throws IOException {
        // Native lrn takes an optional INT arg 1 (depthAfter) for an asymmetric window (an even ONNX LRN size).
        // cuDNN, MIOpen, oneDNN and ARM Compute only have the centred 2 * depth + 1 window, so every vendor LRN
        // primitive (NORM/1 LOCAL_RESPONSE, and cuDNN's LOCAL_RESPONSE_BP) must decline an asymmetric one before
        // invocation. The window comes from the central NormRegion decode, never a helper's own iArg/tArg read.
        String symmetricCheck = "region.lrnDepthBefore != region.lrnDepthAfter";
        for (String file : List.of("platform/cudnn/lrn.cu", "platform/cudnn/cudnnPrimitives.cu",
                "platform/mkldnn/onednnPrimitives.cpp", "platform/armcompute/aclPrimitives.cpp",
                "platform/miopen/miopenPrimitives.cpp")) {
            String body = source(file);
            // cuDNN / MIOpen / oneDNN decode the call directly; the ACL row decodes it through the shared
            // single-tensor-stream wrapper's lambda (kernelspec::decodeNormRegion(c)). Every file reads the
            // window from the one central NormRegion decode.
            assertTrue(body.contains("kernelspec::decodeNormRegion("), file);
            assertTrue(body.contains(symmetricCheck), file);
        }
        // cuDNN lrn_bp is the derived LOCAL_RESPONSE_BP row: no hand helper and no op-argument reads.
        String cudnnBp = source("platform/cudnn/lrn.cu");
        assertFalse(cudnnBp.contains("PLATFORM_IMPL(") || cudnnBp.contains("PLATFORM_CHECK("));
        assertFalse(Pattern.compile("\\b(INT_ARG|T_ARG)\\(").matcher(cudnnBp).find());
        assertFalse(cudnnBp.contains("getIArguments()") || cudnnBp.contains("getTArguments()"));
        // ARM Compute CROSS_MAP normalises the channel of the data layout; native lrn normalises the last axis, so the
        // LRN artifact must describe its tensors as NHWC (channel = last axis), not NCHW (which would normalise axis 1).
        String arm = source("platform/armcompute/aclPrimitives.cpp");
        int lrnArtifact = arm.indexOf("void runArmLrn(");
        assertTrue(lrnArtifact >= 0);
        String armLrn = arm.substring(lrnArtifact, arm.indexOf("NormalizationLayerInfo", lrnArtifact));
        assertTrue(armLrn.contains("arm_compute::DataLayout::NHWC"));
        assertFalse(armLrn.contains("arm_compute::DataLayout::NCHW"));
        // Native reads the window halves through the shared helpers, never INT_ARG(1) without a size check; the
        // vendor-only symmetric-window predicate lives on the central NormArguments, not in the native header.
        String header = source("helpers/lrn.h");
        assertTrue(header.contains("lrnDepthBefore("));
        assertTrue(header.contains("lrnDepthAfter("));
        assertFalse(header.contains("lrnWindowIsSymmetric("));
        assertTrue(Files.readString(root().resolve("libnd4j/include/graph/kernelspec/NormContract.h"))
                .contains("bool lrnSymmetric() const"));
    }

    @Test
    void armTypedTransformsAndHardSigmoidAreExact() throws IOException {
        String header = source("platform/armcompute/armcomputeUtils.h");
        Path arm = root().resolve("libnd4j/include/ops/declarable/platform/armcompute");
        // A legacy helper preempts native whenever its CHECK passes. One-pass memory-bound ACL transforms
        // (per-call configure/import, often plus a domain scan) and the 2-pass Expm1/Log1p/LogSigmoid
        // compositions cannot beat the one-pass native kernel, so they are gone. The compute-bound survivors
        // (Exp, Log, GELU, Swish and the hardsigmoid hand file) are gone as hand files too: each is an acl.*
        // VendorPrimitive row (aclOps.cpp / aclPrimitives.cpp) the central dispatch admits one-op-to-one-vendor-op.
        for (String removed : List.of("abs.cpp", "neg.cpp", "sqrt.cpp", "rsqrt.cpp", "floor.cpp", "round.cpp",
                "reciprocal.cpp", "expm1.cpp", "log1p.cpp", "logsigmoid.cpp", "exp.cpp", "log.cpp", "gelu.cpp",
                "swish.cpp", "hardsigmoid.cpp"))
            assertFalse(Files.exists(arm.resolve(removed)), removed);
        Set<String> armLegacy = names(header, Pattern.compile("DECLARE_PLATFORM_TRANSFORM_([A-Z]+\\([A-Za-z0-9_]+)\\s*,"));
        assertEquals(Set.of(), armLegacy);
        // acl_log routes through vendorfixup::fixupEdgesAliasSafe so edge domains (zero/negative/subnormal/non-finite)
        // stay native while trusted interior values run NELogLayer.
        String primitives = source("platform/armcompute/aclPrimitives.cpp");
        assertTrue(primitives.contains("if (call.entry == \"acl_log\") {"));
        assertTrue(primitives.contains("aclLogArgumentTrusted<float>(v)"));
        // Native HardSigmoid is min(1, max(0, 0.2x + 0.5)); ACL HARD_SWISH ignores a/b (x * relu6(x + 3) / 6) and has
        // no single HARD_SIGMOID enumerator, so the op would be two chained NEActivationLayer calls -- a composition
        // of vendor operations, never one vendor operation: the vendor op list has no row for it, so it stays native.
        String ops = source("platform/armcompute/aclOps.cpp");
        assertTrue(ops.contains("// hardsigmoid has no row: ACL has no HARD_SIGMOID ActivationFunction enumerator (pinned v25.04),"));
        assertFalse(ops.contains("acl_activation_hardsigmoid"));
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
        // MPS lists no attention operation (ADR-0184): its former mps_attention.mm helper composed the
        // projection matmuls, QK^T, softmax and value matmul as several MPSGraph nodes for one op.
        assertFalse(Files.exists(root().resolve("libnd4j/include/ops/declarable/platform/mps/mps_attention.mm")));
        // The MLIR engine has no attention lowering (its former FUSED_ATTENTION case copied Q into the
        // output), so no MLIR attention helper may preempt the generic op.
        assertFalse(Files.exists(root().resolve("libnd4j/include/ops/declarable/platform/mlir/attention/attention.cpp")));
        String mlirEngine = Files.readString(root().resolve("libnd4j/include/mlir/runtime/MLIREngine.cpp"));
        assertFalse(Pattern.compile("case\\s+(?:[\\w:]*::)?KernelCategory::FUSED_ATTENTION").matcher(mlirEngine).find());
        assertFalse(mlirEngine.contains("createModuleForOp"), "MLIR engine must not contain a second op table");
        String eagerBridge = source("platform/mlir/mlirUtils.cpp");
        assertTrue(eagerBridge.contains("slot.args.numTArgs"), "exact tArgs must key the shared-lane eager cache");
        assertTrue(eagerBridge.contains("CpuIRBuilder::analyzeSegment"));
        assertTrue(eagerBridge.contains("MlirCpuGraphBackend::getInstance().compileSegment"));
        // Never-admitted attention stubs stay unregistered.
        assertFalse(Files.exists(root().resolve("libnd4j/include/ops/declarable/platform/cudnn/flash_attention.cu")));
        assertFalse(source("platform/mkldnn/mkldnnUtils.h").contains("flash_attention_bp"));
        assertFalse(source("platform/mkldnn/mkldnnUtils.h").contains("dot_product_attention_v2_bp"));
        // oneDNN has no attention operation (ADR-0184): flash_attention has no oneDNN helper and no
        // ATTENTION/1 row -- the library's scaled-dot-product-attention exists only as a Graph-API fusion
        // pattern, which the oneDNN Graph lane recognizes as a lowering rule over consecutive listed ops.
        String onednnFlash = source("platform/mkldnn/flash_attention.cpp");
        assertFalse(onednnFlash.contains("PLATFORM_IMPL("));
        assertFalse(onednnFlash.contains("PLATFORM_CHECK("));
        assertFalse(onednnFlash.contains("dg::logical_tensor("));
        assertFalse(Files.exists(root().resolve(
                "libnd4j/include/ops/declarable/platform/mkldnn/onednnAttentionPrimitives.cpp")));
        assertFalse(Files.exists(root().resolve(
                "libnd4j/include/ops/declarable/platform/mkldnn/onednnAttentionPrimitives.h")));
        String onednnOps = source("platform/mkldnn/onednnOps.cpp");
        assertFalse(onednnOps.contains("oneDnnSdpaPrimitive"));
        assertFalse(onednnOps.contains("onednn.attention"));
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
        // CPU-MLIR eager helpers have no backend-owned op list: one deferred provider derives the
        // registered (named and legacy-family) helpers from the central KernelSpec rows the CPU-MLIR
        // lane admits, and each call is admitted again by that lane.
        Path mlirDirectory = root().resolve("libnd4j/include/ops/declarable/platform/mlir");
        try (Stream<Path> paths = Files.walk(mlirDirectory)) {
            for (Path path : (Iterable<Path>) paths.filter(Files::isRegularFile)::iterator) {
                String text = Files.readString(path);
                assertFalse(text.contains("SD_MLIR_HELPER("), "hand-listed MLIR helper in " + path);
                assertFalse(text.contains("SD_MLIR_LEGACY_HELPER("), "hand-listed MLIR legacy helper in " + path);
                assertFalse(Pattern.compile("PLATFORM_(?:IMPL|CHECK)\\s*\\(").matcher(text).find(),
                        "hand-registered MLIR helper in " + path);
            }
        }
        String mlirBridge = source("platform/mlir/mlirUtils.cpp");
        assertTrue(mlirBridge.contains("registerDeferredHelperProvider("));
        assertTrue(mlirBridge.contains("eagerRowsAdmittedOnLane(kernelspec::kEngineCpuMlir"));
        assertTrue(mlirBridge.contains("registerHelperLegacy(new MlirEagerLegacyHelper("));
        assertTrue(mlirBridge.contains("kernelspec::EagerInvocation call(identity, block, outputs, graph::SOURCE_PLACEHOLDER"));
        assertFalse(mlirBridge.contains("getOrCompile"));
        String eagerDispatch = Files.readString(root().resolve("libnd4j/include/graph/dispatch/impl/EagerDispatch.cpp"));
        assertTrue(eagerDispatch.contains("describeRowSample(row, type, device)"));
        assertTrue(eagerDispatch.contains("nativeCoverageLegacyKeyIndex()"));
        for (String lookup : List.of("OpRegistrator::findPlatformHelper", "OpRegistrator::hasAnyHelper",
                "OpRegistrator::getPlatformHelperLegacy", "OpRegistrator::collectLegacyHelpers")) {
            int start = registry.indexOf(lookup + "(");
            assertTrue(start >= 0, lookup);
            int body = registry.indexOf('{', start);
            assertTrue(registry.substring(body, Math.min(registry.length(), body + 400))
                    .contains("runDeferredHelperProviders()"), lookup + " must run deferred helper providers");
        }
    }

    @Test
    void reduce3LegacyHookIsGenericAndAccelerateHasNoDotHelper() throws IOException {
        // The only declarable "dot" is DECLARE_SYN(dot, matmul): a synonym that carries matmul's
        // descriptor hash, so a platform helper registered under the name "dot" is never reached.
        // The vector dot product is the legacy reduce3 Dot family, whose dispatch hook is checked below.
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
        assertTrue(registry.contains("extraParams != nullptr && !platforms::legacyReduce3IgnoresExtraParams(opNum)"));
        String cpuReduce = Files.readString(root().resolve("libnd4j/include/legacy/cpu/NativeOpExecutioner_reduce.cpp"));
        assertTrue(cpuReduce.contains("tryInvokeHelperLegacyReduce3("));
        String cudaReduce = Files.readString(root().resolve("libnd4j/include/legacy/cuda/NativeOpExecutioner_reduce.cu"));
        assertFalse(cudaReduce.contains("tryInvokeHelperLegacyReduce3"), "no CUDA reduce3 helper exists");
        assertTrue(source("impl/LegacyReduce3Op.cpp").contains("helperPolicy(block)"));
        // The one reduce3 helper that existed, Accelerate's Dot (dot.cpp), is deleted (ADR-0184): it reused native's
        // thread partition, called cblas_sdot / cblas_ddot once per native chunk and merged the chunk partials
        // natively, so its result was assembled by native code from several vendor results and matched native only
        // up to the in-chunk summation order. reduce3 Dot runs the native op; no Accelerate source keeps a reduce3
        // registration, a per-chunk dot, or the per-native-thread admission thresholds only the legacy helpers read.
        Path accelerateDir = root().resolve("libnd4j/include/ops/declarable/platform/accelerate");
        assertFalse(Files.exists(accelerateDir.resolve("dot.cpp")), "dot.cpp");
        try (Stream<Path> paths = Files.walk(accelerateDir)) {
            for (Path path : (Iterable<Path>) paths.filter(Files::isRegularFile)::iterator) {
                String body = Files.readString(path).replaceAll("(?s)/\\*.*?\\*/|//[^\\n]*", "");
                for (String gone : List.of("DECLARE_PLATFORM_REDUCE3(", "PLATFORM_REDUCE3_IMPL(",
                        "PLATFORM_REDUCE3_CHECK(", "cblas_sdot(", "cblas_ddot(", "kAccelerateDotMinElementsPerThread",
                        "kAccelerateTrigMinElementsPerThread", "kAccelerateExpLogMinElementsPerThread",
                        "accelerateElementsPerNativeThread"))
                    assertFalse(body.contains(gone), gone + " in " + path);
            }
        }
    }

    @Test
    void accelerateLegacyTransformsUseTypedFamilyRegistrations() throws IOException {
        assertNoHelpers(List.of("truncate"));
        List<String> legacyNames = List.of("tan", "asin", "acos", "atan", "sinh", "cosh", "atanh", "asinh", "acosh",
                "sign", "ceil", "floor", "round", "reciprocal", "rsqrt", "log1p", "log10", "expm1");
        Set<String> nativeNames = nativeNames();
        for (String name : legacyNames)
            if (!name.equals("floor") && !name.equals("log1p") && !name.equals("log10"))
                assertFalse(nativeNames.contains(name), name);
        // floor/log1p/log10 are DECLARE_SYN aliases that carry Floor's/Log1p's/Log10's descriptor hash.
        assertTrue(source("generic/transforms/floor.cpp").contains("DECLARE_SYN(floor, Floor)"));
        assertTrue(source("generic/linalg/log1p.cpp").contains("DECLARE_SYN(log1p, Log1p)"));
        assertTrue(source("generic/transforms/log10.cpp").contains("DECLARE_SYN(log10, Log10)"));
        Path accelerate = root().resolve("libnd4j/include/ops/declarable/platform/accelerate");
        try (Stream<Path> paths = Files.walk(accelerate)) {
            for (Path path : (Iterable<Path>) paths.filter(Files::isRegularFile)::iterator) {
                Set<String> helpers = names(Files.readString(path), NAMED_HELPER);
                for (String name : legacyNames)
                    assertFalse(helpers.contains(name), "Unreachable registration " + name + " in " + path);
            }
        }
        // The central ELEMENTWISE/1 UNARY_MATH rows serve these through DerivedDelegationLegacyHelper; the orphan
        // legacy DECLARE_PLATFORM_TRANSFORM_STRICT declarations (no IMPL/CHECK) are gone from the header.
        String header = source("platform/accelerate/accelerateUtils.h");
        for (String identity : List.of("STRICT(Tan", "STRICT(ASin", "STRICT(ACos", "STRICT(ATan", "STRICT(Sinh",
                "STRICT(Cosh", "STRICT(ATanh", "STRICT(ASinh", "STRICT(ACosh", "STRICT(Sin", "STRICT(Cosine",
                "STRICT(Exp", "STRICT(Log"))
            assertFalse(header.contains("DECLARE_PLATFORM_TRANSFORM_" + identity + ", ENGINE_ACCELERATE)"), identity);
        // Memory-bound one-pass ops (single-threaded vForce/vDSP vs multithreaded native) and the scalar-loop
        // Sign have no legacy helper: each would preempt a faster native kernel.
        for (String identity : List.of("FLOAT(Sqrt", "SAME(Abs", "SAME(Neg", "SAME(Ceiling", "SAME(Floor", "SAME(Sign"))
            assertFalse(header.contains("DECLARE_PLATFORM_TRANSFORM_" + identity + ", ENGINE_ACCELERATE)"), identity);
        // ADR-0159: trigonometric.cpp/transcendental.cpp's hand-written
        // PLATFORM_TRANSFORM_STRICT_IMPL/CHECK pairs registered on the SAME
        // (LegacyOpFamily::TRANSFORM_STRICT, transform::StrictOps::<Op>, ENGINE_ACCELERATE) slot the
        // central ELEMENTWISE/1 UNARY_MATH rows (accelerateOps.cpp's addUnaryMathRows) reach through
        // DerivedDelegationLegacyHelper (DerivedDelegationHelper.cpp's kDerivedLegacyFamilies bridge,
        // ADR-0155 Section 9) -- so the hand files only ever shadowed those rows (recorded
        // HAND_WRITTEN in the derived-delegation census, never DERIVED, never actually running).
        // Both files are deleted so the rows run; confirm neither file nor its vForce-specific
        // constants returns.
        Path accelerateDir = root().resolve("libnd4j/include/ops/declarable/platform/accelerate");
        for (String file : List.of("trigonometric.cpp", "transcendental.cpp"))
            assertFalse(Files.exists(accelerateDir.resolve(file)), file);
        // The per-native-thread admission thresholds (kAccelerateTrigMinElementsPerThread and its siblings) went with
        // the last hand-written legacy helper; reduce3LegacyHookIsGenericAndAccelerateHasNoDotHelper asserts them gone.
        // vvasinh is only equivalent because native ASinh evaluates libm asinh, not log(x + sqrt(x^2 + 1)).
        String math = Files.readString(root().resolve("libnd4j/include/math/templatemath.h"));
        assertTrue(math.contains("asinhf(static_cast<float>(val))"));
        assertFalse(math.contains("sd_log<Z, Z>(sd_sqrt<Z, Z>(sd_pow<T, T, Z>(val, (T)2) + (Z)1.f) + (Z)val)"));
    }

    @Test
    void retainedCopyAndMpsContractsHaveRealSourceAndDeviceRoutes() throws IOException {
        assertTrue(source("platform/armcompute/aclOps.cpp").contains("\"acl_cast_identity\""),
                "ACL copy/assign routes through the derived acl_cast_identity row");
        assertTrue(source("platform/accelerate/accelerateOps.cpp").contains("\"accelerate_identity_copy\""),
                "Accelerate copy/assign routes through the derived accelerate_identity_copy row");
        // MPS keeps only single-MPS-call rows (ADR-0184): the host-loop / per-call-copy elementwise, math and
        // activation helpers (and the never-registered legacyUnaryMPS bridge) are gone, and so is the attention
        // helper -- MPSGraph attention would be the projection matmuls, the QK^T matmul, the softmax and the
        // value matmul as several MPSGraph nodes composed for one op, which no MPS lane lists.
        Path mps = root().resolve("libnd4j/include/ops/declarable/platform/mps");
        for (String gone : List.of("mps_elementwise.mm", "mps_math.mm", "mps_activations.mm",
                "mps_activations_ext.mm", "mps_normalization.mm", "mps_attention.mm"))
            assertFalse(Files.exists(mps.resolve(gone)), gone);
        String mpsHeader = source("platform/mps/mpsUtils.h");
        assertFalse(mpsHeader.contains("legacyUnaryMPS"));
        Set<String> mpsHelpers = new HashSet<>();
        Matcher declared = Pattern.compile("DECLARE_PLATFORM\\((\\w+), ENGINE_MPS\\)").matcher(mpsHeader);
        while (declared.find()) mpsHelpers.add(declared.group(1));
        // matmul and batched_gemm are derived mps.matmul rows (CONTRACT/1, CONTRACT_LIST/1); conv2d is a derived
        // mps.conv CONVOLUTION/1 row (mps_conv.mm's mpsConvolutionRows) -- none of the three has a hand helper.
        // Attention has neither a hand helper nor a row (it would be several MPSGraph nodes for one op), so MPS
        // declares no helper at all and dot_product_attention / multi_head_dot_product_attention run natively.
        assertTrue(mpsHelpers.isEmpty(), "MPS declares no hand helper: " + mpsHelpers);
        String blas = source("platform/mps/mps_blas.mm");
        assertFalse(Pattern.compile("(?m)^\\s*PLATFORM_(?:IMPL|CHECK)\\s*\\(").matcher(blas).find(),
                "mps_blas.mm must hold no hand helper");
        assertTrue(blas.contains("contractListMapping(\"mps.matmul\""), "MPS batched_gemm CONTRACT_LIST/1 row");
        assertTrue(blas.contains("rows.push_back(row)") && blas.contains("mpsBatchedGemmRows()"),
                "mpsBlasOps registers the batched_gemm rows");
        assertTrue(blas.contains("mpsConvolutionRows()"), "mpsBlasOps registers the mps.conv rows");
        String conv = source("platform/mps/mps_conv.mm");
        assertFalse(Pattern.compile("(?m)^\\s*PLATFORM_(?:IMPL|CHECK)\\s*\\(\\s*conv2d\\s*,").matcher(conv).find(),
                "mps_conv.mm must hold no hand conv2d helper");
        assertTrue(conv.contains("class MpsConvolutionPrimitive final : public kernelspec::StatefulVendorPrimitive"));
        assertTrue(conv.contains("windowRegionMapping(\"mps.conv\""));
        assertTrue(conv.contains("convolution2DWithSourceTensor"));
        assertTrue(conv.contains("output->assign(&dense)"), "conv2d output carries permuted strides");
        // Operand admission goes through the shared MPS domain helper (mpsOperandRejection ->
        // kernelspec::vendorOperandRejection) -- never a host std::isfinite scan loop.
        assertFalse(conv.contains("std::isfinite"), "no per-call host scan loop in the MPS conv2d path");
        assertTrue(conv.contains("mpsUtils::mpsOperandRejection(convOperands)"));
        String mpsUtils = source("platform/mps/mpsUtils.mm");
        assertTrue(mpsUtils.contains("kernelspec::vendorOperandRejection("));
    }

    /**
     * ADR-0159: MIOpen has no hand helpers left. Every op it serves is a derived VendorPrimitive row
     * in miopenOps.cpp, so no DECLARE_PLATFORM/PLATFORM_IMPL/PLATFORM_CHECK(..., ENGINE_ZLUDA_AMD)
     * may reappear anywhere under platform/miopen, and each formerly hand-served family keeps its
     * row-builder in the one provider list.
     */
    @Test
    void miopenHasNoHandHelpersOnlyDerivedRows() throws IOException {
        Pattern handHelper = Pattern.compile(
                "(?m)^\\s*(?:DECLARE_PLATFORM|PLATFORM_IMPL|PLATFORM_CHECK)\\s*\\(\\s*(\\w+)\\s*,\\s*ENGINE_ZLUDA_AMD\\s*\\)");
        Path miopen = root().resolve("libnd4j/include/ops/declarable/platform/miopen");
        try (Stream<Path> paths = Files.walk(miopen)) {
            for (Path path : (Iterable<Path>) paths.filter(Files::isRegularFile)::iterator) {
                Set<String> helpers = names(Files.readString(path), handHelper);
                assertTrue(helpers.isEmpty(), path.getFileName() + " still declares hand MIOpen helpers " + helpers);
            }
        }
        String ops = source("platform/miopen/miopenOps.cpp");
        int listStart = ops.indexOf("std::vector<kernelspec::DelegatedOp> miopenDelegationOps()");
        assertTrue(listStart >= 0, "miopenOps.cpp lost its provider list");
        String providerList = ops.substring(listStart, ops.indexOf("return rows;", listStart));
        assertTrue(providerList.contains("miopenElementwiseRows()"), "provider list lost miopenElementwiseRows");
        for (String rows : List.of("&miopenNormRows", "&miopenLrnRows", "&miopenPoolRows", "&miopenConvolutionRows",
                "&miopenDepthwiseConvolutionRows", "&miopenDeconvolutionRows", "&miopenDenseRecurrenceRows"))
            assertTrue(providerList.contains(rows), "provider list lost " + rows);
        assertTrue(ops.contains("samediff::Engine::ENGINE_ZLUDA_AMD"), "MIOpen rows register under ENGINE_ZLUDA_AMD");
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

    @Test
    void graphLanesTakeCategoriesFromTheOpTable() throws IOException {
        // ADR-0141 M0: the KernelSpec op table is the only category authority. Every lane reads a
        // slot's category by op identity (MetaOpTable.h); the name-keyed tables must not return.
        Path include = root().resolve("libnd4j/include");
        assertFalse(Files.exists(include.resolve("graph/gpu/OpCategoryTable.h")), "OpCategoryTable.h must not return");
        Pattern nameKeyedCategory = Pattern.compile(
                "\\b(?:TritonOpCategory|OpCategoryTable|getOpCategoryFromName|getOpCategoryTable"
                        + "|categoryInputCount|jitOpCategory|tritonOpAliasTable)\\b");
        try (Stream<Path> paths = Files.walk(include)) {
            for (Path path : (Iterable<Path>) paths.filter(Files::isRegularFile)::iterator) {
                String file = path.toString();
                if (!(file.endsWith(".h") || file.endsWith(".cpp") || file.endsWith(".cu") || file.endsWith(".mm")))
                    continue;
                Matcher match = nameKeyedCategory.matcher(Files.readString(path));
                assertFalse(match.find(), () -> "Name-keyed category lookup " + match.group() + " in " + path);
            }
        }
    }

    // Accelerate conv1d/depthwise_conv2d are KernelSpec-derived rows (accelerateOps.cpp's addConvolutionRows
    // -> AccelerateConvolutionPrimitive in acceleratePrimitives.{h,cpp}), not hand PLATFORM_IMPL/PLATFORM_CHECK
    // pairs. batchnorm/layer_norm/layer_norm_bp/reduce_norm_max have neither a hand pair nor a row (ADR-0184):
    // Accelerate has no single vendor function that computes their outputs (the former norm region ran
    // vDSP statistics, a vForce sqrt and vDSP scale/shift as separate vendor calls feeding one output, and
    // cblas_i?amax returns an index, not the max-magnitude value), so the native ops run them. The census marks
    // an op HAND_WRITTEN exactly when NAMED_HELPER (DECLARE_PLATFORM/PLATFORM_IMPL/PLATFORM_CHECK)
    // matches its name anywhere under platform/accelerate; this test asserts that match is absent for
    // all six, and that the removed ops have no row either.
    @Test
    void accelerateNormConvolutionAndReduceNormMaxAreDerivedNotHandWritten() throws IOException {
        Path accelerateDir = root().resolve("libnd4j/include/ops/declarable/platform/accelerate");
        List<String> derivedNow = List.of("batchnorm", "layer_norm", "layer_norm_bp", "conv1d",
                "depthwise_conv2d", "reduce_norm_max");
        try (Stream<Path> paths = Files.walk(accelerateDir)) {
            for (Path path : (Iterable<Path>) paths.filter(Files::isRegularFile)::iterator) {
                String file = path.toString();
                if (!(file.endsWith(".h") || file.endsWith(".cpp"))) continue;
                Set<String> helpers = names(Files.readString(path), NAMED_HELPER);
                for (String name : derivedNow)
                    assertFalse(helpers.contains(name), "HAND_WRITTEN " + name + " remains in " + path);
            }
        }
        // layer_norm.cpp / batchnorm.cpp / conv1d.cpp carried every PLATFORM_IMPL/PLATFORM_CHECK pair
        // for these six ops; with them gone, no other accelerate source can have reintroduced one.
        for (String deletedFile : List.of("layer_norm.cpp", "batchnorm.cpp", "conv1d.cpp"))
            assertFalse(Files.exists(accelerateDir.resolve(deletedFile)), deletedFile);

        String ops = source("platform/accelerate/accelerateOps.cpp");
        assertTrue(ops.contains("Expansion::DEPTHWISE_IM2COL_GEMM, \"DepthwiseConv2D\""));
        assertTrue(ops.contains("Tuple{Expansion::CONV_IM2COL_GEMM, \"Conv1D\""));
        // No norm row builder, no norm region kind and no max-magnitude reduce row remain in the provider list.
        assertFalse(ops.contains("addNormLayerRows"));
        assertFalse(ops.contains("NormRegionKind::"));
        assertFalse(ops.contains("ReduceMonoid::MAX, ReducePreMap::ABS, ReduceFinalizeShape::IDENTITY"));

        String primitivesHeader = source("platform/accelerate/acceleratePrimitives.h");
        String primitivesImpl = source("platform/accelerate/acceleratePrimitives.cpp");
        // The multi-call primitives are gone: a norm, a softmax, a prefix scan and an activation gradient each
        // assembled one output from several vendor calls (or edited it with native code afterwards).
        for (String composed : List.of("AccelerateNormPrimitive", "AccelerateSoftmaxPrimitive",
                "AcceleratePrefixScanPrimitive", "AccelerateActivationGradientPrimitive")) {
            assertFalse(primitivesHeader.contains("class " + composed), composed + " declaration");
            assertFalse(primitivesImpl.contains(composed + "::"), composed + " definition");
        }
        // AccelerateConvolutionPrimitive reads the row's own expansion instead of assuming
        // CONV_IM2COL_GEMM, which is what lets the same primitive serve DEPTHWISE_IM2COL_GEMM.
        assertTrue(primitivesImpl.contains("windowRegionToConvolutionContract(region, region.expansion)"));

        // clipbyvalue is the ELEMENTWISE/1 ACTIVATION CLAMP row (one vDSP_vclip call over the operand bounds):
        // its hand pair is gone from comparison.cpp, and so is reduce_norm_max's.
        String comparison = source("platform/accelerate/comparison.cpp");
        assertFalse(names(comparison, NAMED_HELPER).contains("clipbyvalue"));
        assertFalse(names(comparison, NAMED_HELPER).contains("reduce_norm_max"));
        assertTrue(names(comparison, NAMED_HELPER).isEmpty(), "comparison.cpp must hold no hand helper");

        // assign's same-shape case is the accelerate.cast CAST/1 identity row (see
        // unreachableBlasHelpersAreNotRegistered above); blas_extra.cpp carries no hand pair.
        assertFalse(names(source("platform/accelerate/blas_extra.cpp"), NAMED_HELPER).contains("assign"));
    }

    // conv2d_bp is now the accelerate.conv CONV_IM2COL_GEMM_BP windowRegionMapping row
    // (accelerateOps.cpp's addConvolutionRows, AccelerateConvolutionPrimitive shared with conv2d's
    // own forward row), calling the new accelerateUtils::bnnsConvolutionBackward/Rejection
    // (BNNSFilterApplyBackwardBatch on the SAME BNNSFilter layout the forward
    // bnnsConvolutionForward call builds). conv2d.cpp's hand PLATFORM_IMPL/PLATFORM_CHECK pair
    // (which always declined -- a dead CHECK, never a real row) is deleted, and accelerateUtils.h's
    // matching DECLARE_PLATFORM(conv2d_bp, ENGINE_ACCELERATE) is removed with it.
    @Test
    void accelerateConv2dBpIsDerivedNotHandWritten() throws IOException {
        Path accelerateDir = root().resolve("libnd4j/include/ops/declarable/platform/accelerate");
        try (Stream<Path> paths = Files.walk(accelerateDir)) {
            for (Path path : (Iterable<Path>) paths.filter(Files::isRegularFile)::iterator) {
                String file = path.toString();
                if (!(file.endsWith(".h") || file.endsWith(".cpp"))) continue;
                assertFalse(names(Files.readString(path), NAMED_HELPER).contains("conv2d_bp"),
                        "HAND_WRITTEN conv2d_bp remains in " + path);
            }
        }
        String conv2d = source("platform/accelerate/conv2d.cpp");
        assertFalse(conv2d.contains("PLATFORM_IMPL(conv2d_bp"));
        assertFalse(conv2d.contains("PLATFORM_CHECK(conv2d_bp"));
        assertFalse(source("platform/accelerate/accelerateUtils.h").contains("DECLARE_PLATFORM(conv2d_bp"));

        String ops = source("platform/accelerate/accelerateOps.cpp");
        assertTrue(ops.contains("Expansion::CONV_IM2COL_GEMM_BP, \"Conv2DBp\""));
        assertTrue(ops.contains("Expansion::CONV_IM2COL_GEMM_BP, \"Conv2DBiasBp\""));

        String utilsHeader = source("platform/accelerate/accelerateUtils.h");
        assertTrue(utilsHeader.contains("bnnsConvolutionBackwardRejection("));
        assertTrue(utilsHeader.contains("void bnnsConvolutionBackward("));
        String utilsImpl = source("platform/accelerate/accelerateUtils.cpp");
        assertTrue(utilsImpl.contains("BNNSFilterApplyBackwardBatch("));
        // The backward weight-gradient unpack shares the exact forward repack permutation (no
        // second, independently-maintained axis derivation).
        assertTrue(utilsImpl.contains("weightFormat1Axes("));
        assertTrue(utilsImpl.contains("inverseAxes("));

        String primitivesImpl = source("platform/accelerate/acceleratePrimitives.cpp");
        assertTrue(primitivesImpl.contains("bnnsConvolutionBackwardRejection"));
        assertTrue(primitivesImpl.contains("accelerateUtils::bnnsConvolutionBackward("));
    }

    // ADR-0184 decision 1 for Accelerate: one row = one vendor operation. The activation list is RELU (vDSP_vthr),
    // CLAMP (vDSP_vclip) and TANH (vvtanh) and nothing else, AccelerateActivationPrimitive has an arm for exactly
    // those, and the shared registry (VendorActivationMap.h) marks no other activation as covered by Accelerate: its
    // HARD_SIGMOID and SOFTSIGN cells once recorded the deleted three-call vDSP chains as EXACT vendor coverage.
    // The helpers only the deleted chained ops used are gone, and the CLAMP row clips to the bounds the call names
    // (relu6 with a threshold, a tArg-bound clipbyvalue, runtime bound operands), never to constants of the row.
    @Test
    void accelerateActivationRowsAreOneVendorFunctionEachAndTheRegistryAgrees() throws IOException {
        Set<String> oneFunctionActivations = Set.of("RELU", "CLAMP", "TANH");
        String ops = source("platform/accelerate/accelerateOps.cpp");
        int listStart = ops.indexOf("void addActivationRows(");
        assertTrue(listStart >= 0, "accelerateOps.cpp must define addActivationRows");
        int listEnd = ops.indexOf("\n}\n", listStart);
        assertTrue(listEnd > listStart, "addActivationRows must end at a top-level closing brace");
        Set<String> listed = names(ops.substring(listStart, listEnd),
                Pattern.compile("\\{EpilogueActivation::([A-Z_0-9]+),"));
        assertEquals(oneFunctionActivations, listed, "the Accelerate activation list is one vendor function per row");

        String primitives = source("platform/accelerate/acceleratePrimitives.cpp");
        assertEquals(oneFunctionActivations, names(primitives, Pattern.compile("case EpilogueActivation::([A-Z_0-9]+):")),
                "AccelerateActivationPrimitive has an arm for exactly the listed activations");
        assertFalse(primitives.contains("six = 6"), "the CLAMP row clips to the bounds the call names, never to [0, 6]");
        assertTrue(primitives.contains("kernelspec::resolveValueBakedClamp("),
                "a runtime-bound CLAMP resolves its bound pair before the vendor runs");

        // The registry's Accelerate column: columns are oneDnn, cuDnn, miOpen, acl, accelerate.
        String registry = Files.readString(root().resolve("libnd4j/include/graph/kernelspec/VendorActivationMap.h"));
        Matcher row = Pattern.compile(
                "\\{EpilogueActivation::([A-Z_0-9]+)((?:,\\s*VendorActivationExactness::[A-Z]+){5})\\s*\\}")
                .matcher(registry);
        Map<String, String> accelerateColumn = new HashMap<>();
        while (row.find()) {
            Matcher cells = Pattern.compile("VendorActivationExactness::([A-Z]+)").matcher(row.group(2));
            List<String> exactness = new ArrayList<>();
            while (cells.find()) exactness.add(cells.group(1));
            assertEquals(5, exactness.size(), "coverage row " + row.group(1));
            accelerateColumn.put(row.group(1), exactness.get(4));
        }
        assertFalse(accelerateColumn.isEmpty(), "VendorActivationMap.h coverage table not found");
        for (Map.Entry<String, String> cell : accelerateColumn.entrySet()) {
            if (cell.getValue().equals("UNSUPPORTED")) continue;
            assertTrue(listed.contains(cell.getKey()), "the registry records " + cell.getKey()
                    + " as covered by Accelerate (" + cell.getValue() + "), but addActivationRows lists no such row");
        }
        for (String chained : List.of("HARD_SIGMOID", "SOFTSIGN"))
            assertTrue(!accelerateColumn.containsKey(chained) || accelerateColumn.get(chained).equals("UNSUPPORTED"),
                    chained + " is a chain of vendor calls on Accelerate, so the registry may not record it as covered");
        // addActivationRows reads RELU's and CLAMP's exactness from the registry and refuses an UNSUPPORTED cell.
        for (String registered : List.of("RELU", "CLAMP"))
            assertTrue(accelerateColumn.containsKey(registered) && !accelerateColumn.get(registered).equals("UNSUPPORTED"),
                    registered + " needs a covered Accelerate cell in VendorActivationMap.h");

        Path accelerateDir = root().resolve("libnd4j/include/ops/declarable/platform/accelerate");
        try (Stream<Path> paths = Files.walk(accelerateDir)) {
            for (Path path : (Iterable<Path>) paths.filter(Files::isRegularFile)::iterator) {
                String file = path.toString();
                if (!(file.endsWith(".h") || file.endsWith(".cpp"))) continue;
                String text = Files.readString(path);
                for (String dead : List.of("isAccelerateFriendly", "checkAccelerateRequirements",
                        "canUseAccelerateBlas"))
                    assertFalse(text.contains(dead), "the " + dead + " helper served only the deleted chained ops, yet "
                            + "remains in " + path);
            }
        }
    }
}
