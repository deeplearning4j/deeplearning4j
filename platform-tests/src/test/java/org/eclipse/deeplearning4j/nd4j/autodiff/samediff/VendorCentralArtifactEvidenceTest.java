/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarAdd;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarMultiplication;
import org.nd4j.linalg.factory.Nd4j;

import java.util.HashSet;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** Successful vendor artifacts, not typed admission or native supply, attest execution. */
class VendorCentralArtifactEvidenceTest {
    @ParameterizedTest(name = "{0}: exact artifact phases and native identity")
    @ValueSource(strings = {"OpenVINO", "OneDNN Graph"})
    void successfulProductionArtifactsRetainExactSignaturesAcrossReplay(String backend) {
        boolean openVino = "OpenVINO".equals(backend);
        String feature = openVino ? "HAVE_OPENVINO" : "HAVE_ONEDNN";
        String lane = openVino ? "openvino" : "onednn_graph";
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "vendor CPU artifact required");
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), feature), feature);
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Set<String> before = artifactIds(lane);
        try (DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(DspDiagnostics.COMPILE | DspDiagnostics.JIT);
             INDArray x = Nd4j.arange(95).castTo(DataType.FLOAT).reshape(19, 5).subi(48).divi(8);
             INDArray y = Nd4j.arange(35).castTo(DataType.FLOAT).reshape(5, 7).subi(17);
             SameDiff reference = graph(); SameDiff sd = graph()) {
            Nd4j.getEnvironment().allowHelpers(false);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
            DspDiagnostics.clear();
            InferenceSession.setDynamicShapePlanEnabled(false);
            try (INDArray expected = reference.output(Map.of("x", x, "y", y), "out").get("out").dup()) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.setGraphExecutionMode(openVino ? GraphExecutionMode.AUTO : GraphExecutionMode.ONEDNN);
                sd.output(Map.of("x", x, "y", y), "out");
                DspHandle handle = sd.dsp();
                assertTrue(handle.isCompiled(), "production plan must compile");
                assertTrue(handle.availableBackends().contains(backend), handle.availableBackends().toString());
                handle.setBackendPriority(backend);
                for (int s = 0; s < handle.numSegments(); s++) {
                    BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, backend);
                    handle.invalidateSegmentCache(s);
                }
                for (int replay = 0; replay < 4; replay++) {
                    INDArray actual = sd.output(Map.of("x", x, "y", y), "out").get("out");
                    assertEquals(DataType.FLOAT, actual.dataType());
                    assertArrayEquals(new long[]{19, 7}, actual.shape());
                    assertArrayEquals(expected.data().asFloat(), actual.data().asFloat(),
                            "exact small-integer contraction, replay=" + replay);
                }
                for (int s = 0; s < handle.numSegments(); s++) {
                    assertEquals(backend, handle.segmentCompiledBackend(s));
                    JsonObject audit = new JsonParser().parse(handle.segmentCompilationAudit(s)).getAsJsonObject();
                    assertTrue(audit.has("operations"), audit.toString());
                    for (JsonElement value : audit.getAsJsonArray("operations")) {
                        JsonObject op = value.getAsJsonObject();
                        assertTrue(op.get("wasCompiled").getAsBoolean(), op.toString());
                        assertFalse(op.get("isNativeHandled").getAsBoolean(), op.toString());
                    }
                }
                String report = Nd4j.getNativeOps().kernelSpecObservedCoverageReport();
                Set<String> actualArtifacts = assertSuccessfulMatmulEvidence(report, lane);
                actualArtifacts.removeAll(before);
                assertFalse(actualArtifacts.isEmpty(),
                        "this production invocation must publish a new exact artifact, not reuse unrelated evidence\n" + report);
                if (openVino) assertCompilerPatchNamespace(actualArtifacts, DspDiagnostics.getJsonReport());
                for (String line : observations(lane)) {
                    String[] fields = line.split(" ");
                    if (fields.length != 13 || !actualArtifacts.contains(fields[12])) continue;
                    assertEquals("F32", fields[3], "an artifact cannot attest another storage cell: " + line);
                    assertEquals("F32,F32", fields[9], line);
                    assertEquals("F32", fields[10], line);
                }
                Set<String> observedArtifacts = artifactIds(lane);
                sd.output(Map.of("x", x, "y", y), "out");
                assertTrue(artifactIds(lane).containsAll(observedArtifacts),
                        "replay and normal lifecycle compilation must retain previous artifact evidence");
            }
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void assertCompilerPatchNamespace(Set<String> artifacts, String diagnostics) {
        Matcher compiler = Pattern.compile("OPENVINO_MODEL_CACHE compiler_patch=([0-9a-f]{64}) loaded_from_cache=([01])")
                .matcher(diagnostics);
        Set<String> patches = new HashSet<>();
        boolean imported = false;
        while (compiler.find()) {
            patches.add(compiler.group(1));
            imported |= "1".equals(compiler.group(2));
        }
        assertFalse(patches.isEmpty(), "the actual SDK compiler patch receipt must be observable\n" + diagnostics);
        for (String artifact : artifacts)
            assertTrue(patches.contains(artifact.split("/")[1]), "artifact/compiler namespace mismatch: " + artifact);
        if (Boolean.getBoolean("nd4j.openvino.cache.requireImport"))
            assertTrue(imported, "fresh-JVM warm qualification must import the unchanged compiler's cached model\n" + diagnostics);
    }

    /**
     * INC-1a6d27d3ef25: OpenVINO's {@code ov::NoContraction}/{@code ov::FpRoundingBoundary} zero-payload
     * markers (patch_openvino.cmake's {@code no_contraction.hpp}; attached to every real MUL/ADD/SUB node
     * by {@code emitOpenVinoNodePolicy}, OpenVinoKernelExprLane.cpp) must survive a genuine compiled-model
     * disk-cache round trip: serialized by the first compile, deserialized by a second, independent
     * compile of the identical topology. If either marker's {@code visit_attributes} ever stopped
     * returning {@code true} for its empty payload, the reloaded model could silently lose its
     * no-FMA-contraction policy and the CPU plugin could legally fuse a MUL feeding an ADD into one FMA,
     * changing the rounded result relative to the original (pre-reload) compile.
     *
     * <p>The two compiles below run in disjoint try-with-resources scopes so the first plan (and the
     * {@code OvArtifact} shared_ptr its segment holds) is fully closed before the second, identical
     * topology is built — the in-process topology cache ({@code modelCache_}, a {@code weak_ptr} map in
     * OpenVinoGraphBackend.cpp) can then no longer serve the second compile from memory, so
     * {@code core_.compile_model()} runs again for an unchanged compiler patch and model: exactly
     * OpenVINO's own {@code cache_dir} serialize/deserialize round trip.
     */
    @Test
    @DisplayName("OpenVINO: NoContraction/FpRoundingBoundary markers survive a model-cache compile/reload "
            + "round trip with identical results (INC-1a6d27d3ef25)")
    void openVinoModelCacheMarkerRoundTripPreservesExactResults() {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "vendor CPU artifact required");
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_OPENVINO"), "HAVE_OPENVINO");
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        // Fractional, non-power-of-two values: a*b's product is not exactly representable, so a fused
        // FMA(a, b, a) and a separately-rounded (a*b)+a disagree in their low mantissa bits for most
        // elements here -- the two compiles below would diverge if (and only if) one of them silently
        // adopted a different FMA-contraction policy than the other after the disk-cache round trip.
        float[] aVals = {0.1f, 0.2f, 0.3f, 1.1f, 2.7f, -1.3f, 0.001f, 123.456f};
        float[] bVals = {0.9f, 1.7f, -0.5f, 3.3f, -2.1f, 0.77f, 99.9f, 0.0001f};
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getEnvironment().allowHelpers(false);
            float[] cold = compileFmaSensitiveGraphWithOpenVino(aVals, bVals);
            // sd/handle from the cold compile above are closed; the second compile below is independent.
            String warmDiagnosticsHolder;
            float[] warm;
            try (DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.COMPILE)) {
                DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
                DspDiagnostics.clear();
                warm = compileFmaSensitiveGraphWithOpenVinoBody(aVals, bVals);
                warmDiagnosticsHolder = DspDiagnostics.getJsonReport();
            }
            for (int i = 0; i < cold.length; i++) {
                assertEquals(Float.floatToRawIntBits(cold[i]), Float.floatToRawIntBits(warm[i]),
                        "element " + i + ": a disk-cache-reloaded OpenVINO compile must match the original "
                                + "cold compile bit-for-bit (NoContraction/FpRoundingBoundary must have "
                                + "round-tripped through model-cache serialization) -- cold=" + cold[i]
                                + " warm=" + warm[i]);
            }
            Matcher cacheEvidence = Pattern.compile(
                    "OPENVINO_MODEL_CACHE compiler_patch=([0-9a-f]{64}) loaded_from_cache=([01])")
                    .matcher(warmDiagnosticsHolder);
            boolean sawCacheLine = false;
            while (cacheEvidence.find()) sawCacheLine = true;
            assertTrue(sawCacheLine, "the reload compile must itself report OPENVINO_MODEL_CACHE evidence "
                    + "(compile_model must have actually run a second time)\n" + warmDiagnosticsHolder);
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** Runs {@link #compileFmaSensitiveGraphWithOpenVinoBody} inside its own fresh diagnostics scope. */
    private static float[] compileFmaSensitiveGraphWithOpenVino(float[] aVals, float[] bVals) {
        try (DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.COMPILE)) {
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
            DspDiagnostics.clear();
            return compileFmaSensitiveGraphWithOpenVinoBody(aVals, bVals);
        }
    }

    /** out = (a*b)+a, forced through the OpenVINO lane, backend-overridden and cache-invalidated so
     * this call always reaches {@code core_.compile_model()} rather than an unrelated prior plan. */
    private static float[] compileFmaSensitiveGraphWithOpenVinoBody(float[] aVals, float[] bVals) {
        try (INDArray a = Nd4j.createFromArray(aVals);
             INDArray b = Nd4j.createFromArray(bVals);
             SameDiff sd = SameDiff.create()) {
            SDVariable aVar = sd.placeHolder("a", DataType.FLOAT, aVals.length);
            SDVariable bVar = sd.placeHolder("b", DataType.FLOAT, bVals.length);
            aVar.mul(bVar).add(aVar).rename("out");
            sd.setOutputs("out");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.output(Map.of("a", a, "b", b), "out");
            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled(), "plan must compile");
            assertTrue(handle.availableBackends().contains("OpenVINO"), handle.availableBackends().toString());
            handle.setBackendPriority("OpenVINO");
            for (int s = 0; s < handle.numSegments(); s++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, "OpenVINO");
                handle.invalidateSegmentCache(s);
            }
            INDArray out = sd.output(Map.of("a", a, "b", b), "out").get("out");
            for (int s = 0; s < handle.numSegments(); s++)
                assertEquals("OpenVINO", handle.segmentCompiledBackend(s));
            return out.dup().data().asFloat();
        }
    }

    static Stream<Arguments> matmulPresentations() {
        List<Arguments> cases = new ArrayList<>();
        for (String backend : new String[]{"OpenVINO", "OneDNN Graph"})
            for (boolean transposeA : new boolean[]{false, true})
                for (boolean transposeB : new boolean[]{false, true})
                    for (boolean view : new boolean[]{false, true})
                        cases.add(Arguments.of(backend, transposeA, transposeB, view));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}: central presentation A={1}, B={2}, view={3}")
    @MethodSource("matmulPresentations")
    void contractionPresentationRetainsExactShapeStorageAndCentralOwnership(
            String backend, boolean transposeA, boolean transposeB, boolean view) {
        boolean openVino = "OpenVINO".equals(backend);
        String lane = openVino ? "openvino" : "onednn_graph";
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "vendor CPU artifact required");
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(),
                openVino ? "HAVE_OPENVINO" : "HAVE_ONEDNN"));
        int m = 7, k = 5, n = 11;
        long[] leftShape = transposeA ? new long[]{k, m} : new long[]{m, k};
        long[] rightShape = transposeB ? new long[]{n, k} : new long[]{k, n};
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Set<String> before = artifactIds(lane);
        try (INDArray leftBacking = Nd4j.arange(m * k).castTo(DataType.FLOAT).subi(17)
                    .reshape(view ? new long[]{leftShape[1], leftShape[0]} : leftShape);
             INDArray rightBacking = Nd4j.arange(k * n).castTo(DataType.FLOAT).subi(27)
                    .reshape(view ? new long[]{rightShape[1], rightShape[0]} : rightShape);
             INDArray left = view ? leftBacking.transpose() : leftBacking.dup();
             INDArray right = view ? rightBacking.transpose() : rightBacking.dup();
             SameDiff sd = SameDiff.create()) {
            SDVariable a = sd.placeHolder("a", DataType.FLOAT, leftShape);
            SDVariable b = sd.placeHolder("b", DataType.FLOAT, rightShape);
            new Mmul(sd, a, b, 1.0, 0.0, transposeA, transposeB).outputVariable().rename("out");
            sd.setOutputs("out");
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getEnvironment().allowHelpers(false);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            if (!openVino) sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            sd.output(Map.of("a", left, "b", right), "out");
            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled());
            assertTrue(handle.availableBackends().contains(backend));
            handle.setBackendPriority(backend);
            for (int s = 0; s < handle.numSegments(); s++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, backend);
                handle.invalidateSegmentCache(s);
            }
            for (int replay = 0; replay < 3; replay++) {
                INDArray actual = sd.output(Map.of("a", left, "b", right), "out").get("out");
                assertEquals(DataType.FLOAT, actual.dataType());
                assertArrayEquals(new long[]{m, n}, actual.shape());
                for (int row = 0; row < m; row++)
                    for (int col = 0; col < n; col++) {
                        float expected = 0;
                        for (int inner = 0; inner < k; inner++)
                            expected += (transposeA ? left.getFloat(inner, row) : left.getFloat(row, inner)) *
                                    (transposeB ? right.getFloat(col, inner) : right.getFloat(inner, col));
                        assertEquals(Float.floatToRawIntBits(expected), Float.floatToRawIntBits(actual.getFloat(row, col)),
                                "independent contraction presentation oracle, replay=" + replay);
                    }
            }
            for (int s = 0; s < handle.numSegments(); s++) {
                assertEquals(backend, handle.segmentCompiledBackend(s));
                JsonObject audit = new JsonParser().parse(handle.segmentCompilationAudit(s)).getAsJsonObject();
                for (JsonElement value : audit.getAsJsonArray("operations")) {
                    JsonObject op = value.getAsJsonObject();
                    assertTrue(op.get("wasCompiled").getAsBoolean(), op.toString());
                    assertFalse(op.get("isNativeHandled").getAsBoolean(), op.toString());
                }
            }
            Set<String> artifacts = assertSuccessfulMatmulEvidence(Nd4j.getNativeOps().kernelSpecObservedCoverageReport(), lane);
            artifacts.removeAll(before);
            assertFalse(artifacts.isEmpty(), "this exact input presentation must produce its own successful artifact");
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @ParameterizedTest(name = "{0}: central window program on non-contiguous input")
    @ValueSource(strings = {"OpenVINO", "OneDNN Graph"})
    void windowContractionRequiresCentralEmittedArtifactNotPrivateRecipe(String backend) {
        boolean openVino = "OpenVINO".equals(backend);
        String lane = openVino ? "openvino" : "onednn_graph";
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "vendor CPU artifact required");
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(),
                openVino ? "HAVE_OPENVINO" : "HAVE_ONEDNN"));
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Set<String> before = artifactIds(lane);
        try (INDArray backing = Nd4j.arange(30).castTo(DataType.FLOAT).subi(15).reshape(1, 1, 6, 5);
             INDArray input = backing.permute(0, 1, 3, 2);
             INDArray weights = Nd4j.arange(12).castTo(DataType.FLOAT).subi(6).reshape(2, 3, 1, 2);
             SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 1, 5, 6);
            SDVariable w = sd.placeHolder("w", DataType.FLOAT, 2, 3, 1, 2);
            Conv2DConfig config = Conv2DConfig.builder().kH(2).kW(3).sH(1).sW(1)
                    .pH(0).pW(0).dH(1).dW(1).paddingMode(PaddingMode.VALID)
                    .dataFormat(Conv2DConfig.NCHW).weightsFormat(WeightsFormat.YXIO).build();
            sd.cnn.conv2d("out", x, w, config);
            sd.setOutputs("out");
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getEnvironment().allowHelpers(false);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            if (!openVino) sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            sd.output(Map.of("x", input, "w", weights), "out");
            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled());
            assertTrue(handle.availableBackends().contains(backend));
            handle.setBackendPriority(backend);
            for (int s = 0; s < handle.numSegments(); s++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, backend);
                handle.invalidateSegmentCache(s);
            }
            for (int replay = 0; replay < 3; replay++) {
                INDArray actual = sd.output(Map.of("x", input, "w", weights), "out").get("out");
                assertEquals(DataType.FLOAT, actual.dataType());
                assertArrayEquals(new long[]{1, 2, 4, 4}, actual.shape());
                for (int channel = 0; channel < 2; channel++)
                    for (int h = 0; h < 4; h++)
                        for (int width = 0; width < 4; width++) {
                            float expected = 0;
                            for (int kh = 0; kh < 2; kh++)
                                for (int kw = 0; kw < 3; kw++)
                                    expected += input.getFloat(0, 0, h + kh, width + kw) *
                                            weights.getFloat(kh, kw, 0, channel);
                            assertEquals(Float.floatToRawIntBits(expected),
                                    Float.floatToRawIntBits(actual.getFloat(0, channel, h, width)),
                                    "independent non-contiguous window oracle, replay=" + replay);
                        }
            }
            for (int s = 0; s < handle.numSegments(); s++) {
                assertEquals(backend, handle.segmentCompiledBackend(s));
                JsonObject audit = new JsonParser().parse(handle.segmentCompilationAudit(s)).getAsJsonObject();
                for (JsonElement value : audit.getAsJsonArray("operations")) {
                    JsonObject op = value.getAsJsonObject();
                    assertTrue(op.get("wasCompiled").getAsBoolean(), op.toString());
                    assertFalse(op.get("isNativeHandled").getAsBoolean(), op.toString());
                }
            }
            Set<String> emitted = new HashSet<>();
            for (String line : observations(lane)) {
                String[] fields = line.split(" ");
                if (fields.length != 13 || !"declarable/conv2d".equals(fields[2]) ||
                        !"1".equals(fields[7]) || before.contains(fields[12])) continue;
                assertEquals("F32,F32", fields[9], line);
                assertEquals("F32", fields[10], line);
                assertEquals("F32", fields[11], line);
                assertTrue("1".equals(fields[6]) || "1".equals(fields[8]), line);
                emitted.add(fields[12]);
            }
            assertFalse(emitted.isEmpty(), "private vendor window recipe/admission/native SUPPLY is not central emission\n" +
                    Nd4j.getNativeOps().kernelSpecObservedCoverageReport());
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @ParameterizedTest(name = "{0}: legacy identities cannot inherit another topology's artifact")
    @ValueSource(strings = {"OpenVINO", "OneDNN Graph"})
    void sameShapesAndScalarArgumentsKeepDistinctLegacyPrograms(String backend) {
        boolean openVino = "OpenVINO".equals(backend);
        String lane = openVino ? "openvino" : "onednn_graph";
        String feature = openVino ? "HAVE_OPENVINO" : "HAVE_ONEDNN";
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "vendor CPU artifact required");
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), feature), feature);
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        // All four graphs remain alive while the weak topology cache is used.
        // Only legacy opcode differs; scalar args, shape, order and wiring match.
        try (INDArray input = Nd4j.arange(23).castTo(DataType.FLOAT).subi(11);
             SameDiff add = scalarGraph(false); SameDiff multiply = scalarGraph(true);
             SameDiff addTwin = scalarGraph(false); SameDiff multiplyTwin = scalarGraph(true)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getEnvironment().allowHelpers(false);
            Set<String> beforeAdd = artifactIds(lane);
            Set<String> addArtifacts = runScalarAndArtifacts(add, input, backend, lane, false);
            addArtifacts.removeAll(beforeAdd);
            assertFalse(addArtifacts.isEmpty(), "this invocation must attest the exact legacy add program");
            Set<String> beforeMultiply = artifactIds(lane);
            Set<String> multiplyArtifacts = runScalarAndArtifacts(multiply, input, backend, lane, true);
            multiplyArtifacts.removeAll(beforeMultiply);
            assertFalse(multiplyArtifacts.isEmpty(), "this invocation must attest the exact legacy multiply program");
            Set<String> overlap = new HashSet<>(addArtifacts);
            overlap.retainAll(multiplyArtifacts);
            assertTrue(overlap.isEmpty(), "one artifact cannot attest two different legacy scalar programs");
            runScalarAndArtifacts(addTwin, input, backend, lane, false);
            runScalarAndArtifacts(multiplyTwin, input, backend, lane, true);
            Map<String, Set<String>> owners = new HashMap<>();
            Set<String> reused = new HashSet<>();
            for (String line : observations(lane)) {
                String[] fields = line.split(" ");
                if (fields.length != 13 || !"1".equals(fields[7])) continue;
                if (addArtifacts.contains(fields[12]) || multiplyArtifacts.contains(fields[12])) {
                    owners.computeIfAbsent(fields[12], id -> new HashSet<>()).add(fields[2]);
                    if ("1".equals(fields[8])) reused.add(fields[12]);
                }
            }
            for (Set<String> identities : owners.values())
                assertEquals(1, identities.size(), "cached descriptors must not fabricate another native identity");
            if (openVino) {
                Set<String> reusedAdd = new HashSet<>(reused);
                reusedAdd.retainAll(addArtifacts);
                Set<String> reusedMultiply = new HashSet<>(reused);
                reusedMultiply.retainAll(multiplyArtifacts);
                assertFalse(reusedAdd.isEmpty(), "live exact twin add must preserve warm topology reuse");
                assertFalse(reusedMultiply.isEmpty(), "live exact twin multiply must preserve warm topology reuse");
            }
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static SameDiff scalarGraph(boolean multiply) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 23);
        SDVariable out = multiply ? new ScalarMultiplication(sd, x, 3.0).outputVariable() :
                new ScalarAdd(sd, x, 3.0).outputVariable();
        out.rename("out");
        sd.setOutputs("out");
        return sd;
    }

    private static Set<String> runScalarAndArtifacts(SameDiff sd, INDArray input, String backend,
                                                    String lane, boolean multiply) {
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        if ("OneDNN Graph".equals(backend)) sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
        sd.output(Map.of("x", input), "out");
        DspHandle handle = sd.dsp();
        assertTrue(handle.isCompiled());
        assertTrue(handle.availableBackends().contains(backend));
        handle.setBackendPriority(backend);
        for (int s = 0; s < handle.numSegments(); s++) {
            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, backend);
            handle.invalidateSegmentCache(s);
        }
        for (int replay = 0; replay < 3; replay++) {
            INDArray actual = sd.output(Map.of("x", input), "out").get("out");
            assertArrayEquals(input.shape(), actual.shape());
            assertEquals(DataType.FLOAT, actual.dataType());
            for (int i = 0; i < 23; i++) {
                float value = i - 11;
                float expected = multiply ? value * 3.0f : value + 3.0f;
                assertEquals(Float.floatToRawIntBits(expected), Float.floatToRawIntBits(actual.getFloat(i)),
                        backend + " exact independent scalar oracle, replay=" + replay + ", element=" + i);
            }
        }
        for (int s = 0; s < handle.numSegments(); s++) {
            assertEquals(backend, handle.segmentCompiledBackend(s));
            JsonObject audit = new JsonParser().parse(handle.segmentCompilationAudit(s)).getAsJsonObject();
            for (JsonElement value : audit.getAsJsonArray("operations")) {
                JsonObject op = value.getAsJsonObject();
                assertTrue(op.get("wasCompiled").getAsBoolean(), op.toString());
                assertFalse(op.get("isNativeHandled").getAsBoolean(), op.toString());
            }
        }
        Set<String> artifacts = new HashSet<>();
        String suffix = multiply ? "/2" : "/0";
        for (String line : observations(lane)) {
            String[] fields = line.split(" ");
            if (fields.length != 13 || !fields[2].startsWith("legacy/SCALAR/") || !fields[2].endsWith(suffix) ||
                    !"1".equals(fields[7]) || !"F32".equals(fields[3])) continue;
            assertEquals("F32", fields[9], line);
            assertEquals("F32", fields[10], line);
            assertEquals("F32", fields[11], line);
            assertFalse(fields[12].isEmpty(), line);
            artifacts.add(fields[12]);
        }
        assertFalse(artifacts.isEmpty(), "exact executed legacy scalar identity missing\n" + observations(lane));
        return artifacts;
    }

    private static SameDiff graph() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 19, 5);
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, 5, 7);
        x.mmul(y).rename("out");
        sd.setOutputs("out");
        return sd;
    }

    private static Set<String> observations(String lane) {
        Set<String> records = new HashSet<>();
        for (String line : Nd4j.getNativeOps().kernelSpecObservedCoverageReport().split("\n"))
            if (line.startsWith("COVERAGE_OBSERVED " + lane + " ")) records.add(line);
        return records;
    }

    private static Set<String> artifactIds(String lane) {
        Set<String> artifacts = new HashSet<>();
        for (String line : observations(lane)) {
            String[] fields = line.split(" ");
            if (fields.length == 13) artifacts.add(fields[12]);
        }
        return artifacts;
    }

    private static Set<String> assertSuccessfulMatmulEvidence(String report, String lane) {
        Set<String> artifacts = new HashSet<>();
        for (String line : report.split("\n")) {
            if (!line.startsWith("COVERAGE_OBSERVED " + lane + " declarable/matmul F32 ")) continue;
            String[] fields = line.split(" ");
            assertEquals(13, fields.length, line);
            if (!"1".equals(fields[7])) continue;
            assertTrue("1".equals(fields[6]) || "1".equals(fields[8]),
                    "execution must belong to a compiled or imported artifact: " + line);
            assertEquals("F32,F32", fields[9], "actual input storage tuple: " + line);
            assertEquals("F32", fields[10], "actual output storage tuple: " + line);
            assertEquals("F32", fields[11], "actual accumulator: " + line);
            assertTrue(fields[12].startsWith("openvino/") || fields[12].startsWith("onednn.graph/"), line);
            assertFalse(fields[4].isEmpty(), "central row identity: " + line);
            artifacts.add(fields[12]);
        }
        assertFalse(artifacts.isEmpty(), "no successful exact matmul artifact observation\n" + report);
        return artifacts;
    }
}
