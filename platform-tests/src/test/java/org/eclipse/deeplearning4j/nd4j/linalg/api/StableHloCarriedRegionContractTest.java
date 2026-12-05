/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.linalg.api;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.LaneUnderTest;
import org.eclipse.deeplearning4j.nd4j.backends.RegisteredBackends;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Execution;
import org.junit.jupiter.api.parallel.ExecutionMode;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.SRU;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.SRUWeights;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** Validates the exact StableHLO source accepted by PJRT against an isolated CPU-native SRU receipt. */
@Execution(ExecutionMode.SAME_THREAD)
public class StableHloCarriedRegionContractTest {
    private static final int BATCH = 2;
    private static final int FEATURES = 3;
    private static final int TIME = 4;
    private static final String REFERENCE_PROPERTY = "nd4j.test.sru.nativeReference";
    private static final String CPU_BACKEND = "org.nd4j.linalg.cpu.nativecpu.backend.CpuBackend";
    private static final int REFERENCE_MAGIC = 0x53525552;
    private static final int REFERENCE_VERSION = 1;
    private static final int MAX_REFERENCE_BYTES = 16 * 1024 * 1024;
    // The catalog rows an SRU run reaches: its recurrence and the two gate nonlinearities. The central declaration
    // supplies whatever bound they carry on the StableHLO engine; a row with none is compared bit for bit.
    private static final List<String> SRU_ROWS = Arrays.asList("sru", "sigmoid", "tanh");

    @Test
    void writeCpuNativeReference() throws Exception {
        assumeTrue(CPU_BACKEND.equals(Nd4j.getBackend().getClass().getName()),
                "The CPU reference producer is run only with -Dbackend.artifactId=nd4j-native");
        Nd4jBackend cpuBackend = RegisteredBackends.require(CPU_BACKEND,
                "Run this producer with -Dbackend.artifactId=nd4j-native");
        assertEquals(CPU_BACKEND, cpuBackend.getClass().getName(), "The registered receipt producer must be CPU");
        assertEquals(CPU_BACKEND, Nd4j.getBackend().getClass().getName(), "The active backend must be CPU");
        assertEquals(OpExecutioner.ExecutionerType.NATIVE_CPU, Nd4j.getExecutioner().type(),
                "The native SRU receipt must be produced by the CPU executioner");

        ByteArrayOutputStream payloadBytes = new ByteArrayOutputStream();
        try (DataOutputStream payload = new DataOutputStream(payloadBytes)) {
            payload.writeUTF("cpu-native-sru-reference-v1");
            payload.writeUTF(cpuBackend.getClass().getName());
            payload.writeUTF(Nd4j.getBackend().getClass().getName());
            payload.writeUTF(Nd4j.getExecutioner().getClass().getName());
            payload.writeUTF(Nd4j.getExecutioner().type().name());
            payload.writeInt(2);
            for (boolean masked : new boolean[]{false, true}) {
                INDArray x = patternedArray(BATCH * FEATURES * TIME, 0.03125f, 1, BATCH, FEATURES, TIME);
                INDArray w = patternedArray(3 * FEATURES * FEATURES, 0.015625f, 3, 3 * FEATURES, FEATURES);
                INDArray b = patternedArray(2 * FEATURES, 0.0078125f, 2, 2 * FEATURES);
                INDArray c0 = patternedArray(BATCH * FEATURES, 0.0625f, 4, BATCH, FEATURES);
                INDArray mask = masked ? maskArray(BATCH * FEATURES, BATCH, FEATURES) : null;
                INDArray[] expected = null;
                try {
                    expected = nativeSru(x, w, b, c0, mask);
                    writeReferenceCase(payload, masked, x, w, b, c0, mask, expected[0], expected[1]);
                } finally {
                    if (expected != null) closeArrays(expected);
                    x.close();
                    w.close();
                    b.close();
                    c0.close();
                    if (mask != null) mask.close();
                }
            }
        }

        byte[] payload = payloadBytes.toByteArray();
        ByteArrayOutputStream receiptBytes = new ByteArrayOutputStream();
        try (DataOutputStream receipt = new DataOutputStream(receiptBytes)) {
            receipt.writeInt(REFERENCE_MAGIC);
            receipt.writeInt(REFERENCE_VERSION);
            receipt.writeInt(payload.length);
            receipt.writeUTF(sha256(payload));
            receipt.write(payload);
        }
        Path receiptPath = referencePath();
        Path parent = receiptPath.getParent();
        if (parent != null) Files.createDirectories(parent);
        Files.write(receiptPath, receiptBytes.toByteArray());
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    @Tag(TagNames.TPU)
    void pjrtAcceptedModuleHasFunctionalTypedCarriedStateAndOutputs(boolean masked) throws Exception {
        Nd4jBackend backend = RegisteredBackends.require("org.nd4j.linalg.jtpu.JTpuBackend",
                "Run with the nd4j-tpu artifact and the test-tpu profile");
        assumeTrue(backend.canRun(), "No addressable TPU PJRT device is available");
        assertEquals("org.nd4j.linalg.jtpu.JTpuBackend", backend.getClass().getName());
        assertEquals(backend.getClass().getName(), Nd4j.getBackend().getClass().getName(),
                "The active backend must be TPU; a receipt consumer may not switch the global backend");
        assertEquals(OpExecutioner.ExecutionerType.TPU, Nd4j.getExecutioner().type());
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        INDArray initialState = null;

        try (NativeReference reference = readNativeReference(masked);
             SameDiff graph = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(DspDiagnostics.COMPILE)) {
            initialState = reference.c0.dup();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
            DspDiagnostics.clear();
            InferenceSession.setDynamicShapePlanEnabled(true);

            SDVariable x = graph.placeHolder("x", DataType.FLOAT, BATCH, FEATURES, TIME);
            SDVariable w = graph.placeHolder("w", DataType.FLOAT, 3 * FEATURES, FEATURES);
            SDVariable b = graph.placeHolder("b", DataType.FLOAT, 2 * FEATURES);
            SDVariable c0 = graph.placeHolder("c0", DataType.FLOAT, BATCH, FEATURES);
            SDVariable mask = masked ? graph.placeHolder("mask", DataType.FLOAT, BATCH, FEATURES) : null;
            SRUWeights weights = SRUWeights.builder().weights(w).bias(b).build();
            SRU op = new SRU(graph, x, c0, mask, weights);
            SDVariable[] outputs = op.outputVariables();
            graph.setGraphExecutionMode(GraphExecutionMode.TPU);
            graph.setDspAutoCompileEnabled(true);
            graph.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> inputs = new HashMap<>();
            inputs.put("x", reference.x);
            inputs.put("w", reference.w);
            inputs.put("b", reference.b);
            inputs.put("c0", reference.c0);
            if (masked) inputs.put("mask", reference.mask);
            for (int replay = 0; replay < 3; replay++) {
                Map<String, INDArray> actual = graph.output(inputs, outputs[0].name(), outputs[1].name());
                try {
                    assertMatchesNative(reference.h, actual.get(outputs[0].name()),
                            "CPU-native SRU h output replay=" + replay);
                    assertMatchesNative(reference.cSequence, actual.get(outputs[1].name()),
                            "CPU-native SRU c output replay=" + replay);
                } finally {
                    closeArrays(actual.values().toArray(new INDArray[0]));
                }
            }

            DspPlanAssertions.assertOpLoweredOn(graph, "sru", "TPU StableHLO");
            JsonObject segment = findSruSegment(graph);
            DspPlanAssertions.assertSegmentReplayCountAtLeast(graph, segment.get("index").getAsInt(), 2,
                    "PJRT must compile then replay the generated StableHLO module");
            JsonObject artifact = findArtifact(segment, DspDiagnostics.getJsonReport());
            String module = artifact.get("payload").getAsString();
            byte[] bytes = module.getBytes(StandardCharsets.UTF_8);
            assertEquals(artifact.get("byteCount").getAsLong(), bytes.length,
                    "Artifact byte count must describe the complete UTF-8 compiler input");
            assertEquals(sha256(bytes), artifact.get("digestSha256").getAsString(),
                    "Artifact digest must match the complete compiler input");
            assertNotEquals("", artifact.get("planSegmentIdentity").getAsString());
            assertNotEquals("", artifact.get("invocationId").getAsString());
            assertEquals("mlir", artifact.get("format").getAsString());

            // graph.output above is the actual PJRT_Client_Compile path. These
            // assertions inspect that accepted module, not a regenerated oracle.
            assertTrue(module.contains("\"stablehlo.while\""), module);
            assertTrue(module.contains("stablehlo.iota dim = 0 : tensor<2x3xi64>"), module);
            assertTrue(module.contains("stablehlo.iota dim = 1 : tensor<2x3xi64>"), module);
            assertTrue(count(module, "\"stablehlo.gather\"") >= 1, module);
            assertTrue(count(module, "\"stablehlo.scatter\"") >= 2,
                    "Both sequence outputs must be updated functionally in the loop body\n" + module);
            assertTrue(module.contains("unique_indices = true"), module);
            assertTrue(Pattern.compile("\"stablehlo\\.gather\"\\(%v[0-9]+, %v[0-9]+\\).*? : "
                    + "\\(tensor<24xf32>, tensor<6xi64>\\) -> tensor<6xf32>", Pattern.DOTALL)
                    .matcher(module).find(), "Gathers must consume runtime INT64 index tensors\n" + module);
            assertTrue(Pattern.compile("\"stablehlo\\.scatter\".*? : "
                    + "\\(tensor<24xf32>, tensor<6x1xi64>, tensor<6xf32>\\) -> tensor<24xf32>", Pattern.DOTALL)
                    .matcher(module).find(), "Scatters must consume INT64 indices and preserve output storage type\n" + module);
            assertTrue(Pattern.compile("(?s)%v[0-9]+:4 = \\\"stablehlo\\.while\\\"\\(.*?\\) : "
                    + "\\(tensor<i64>, tensor<2x3xf32>, tensor<2x3x4xf32>, tensor<2x3x4xf32>\\) -> "
                    + "\\(tensor<i64>, tensor<2x3xf32>, tensor<2x3x4xf32>, tensor<2x3x4xf32>\\)")
                    .matcher(module).find(), "while must carry the INT64 induction value, recurrent state, and both outputs\n" + module);
            assertArrayEquals(new long[]{BATCH, FEATURES}, reference.c0.shape(), "SRU must not overwrite its initial state");
            KernelCatalogComparison.assertBitExact("SRU must leave initial state values unchanged", initialState,
                    reference.c0);
            assertEquals("", artifact.get("omittedReason").getAsString());
            assertEquals(new JsonParser().parse(DspDiagnostics.getJsonReport()).getAsJsonObject()
                            .getAsJsonObject("structuredArtifacts").get("diagnosticEpoch").getAsLong(),
                    artifact.get("diagnosticEpoch").getAsLong(),
                    "Artifact must belong to the diagnostics epoch of this compilation report");
            assertEquals(bytes.length,
                    new JsonParser().parse(DspDiagnostics.getJsonReport()).getAsJsonObject()
                            .getAsJsonObject("structuredArtifacts").get("payloadBytes").getAsLong());
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            if (initialState != null) initialState.close();
        }
    }

    private static Path referencePath() {
        String path = System.getProperty(REFERENCE_PROPERTY);
        assertTrue(path != null && !path.trim().isEmpty(),
                "Set -D" + REFERENCE_PROPERTY + " to the CPU-native reference receipt path");
        return Paths.get(path);
    }

    private static void writeReferenceCase(DataOutputStream output, boolean masked,
                                           INDArray x, INDArray w, INDArray b, INDArray c0,
                                           INDArray mask, INDArray h, INDArray cSequence) throws IOException {
        output.writeBoolean(masked);
        writeReferenceArray(output, "x", x);
        writeReferenceArray(output, "w", w);
        writeReferenceArray(output, "b", b);
        writeReferenceArray(output, "c0", c0);
        output.writeBoolean(mask != null);
        if (mask != null) writeReferenceArray(output, "mask", mask);
        writeReferenceArray(output, "h", h);
        writeReferenceArray(output, "cSequence", cSequence);
    }

    private static void writeReferenceArray(DataOutputStream output, String name, INDArray array)
            throws IOException {
        output.writeUTF(name);
        output.writeUTF(array.dataType().name());
        long[] shape = array.shape();
        output.writeInt(shape.length);
        for (long dimension : shape) output.writeLong(dimension);
        Nd4j.write(array, output);
    }

    private static NativeReference readNativeReference(boolean masked) throws Exception {
        Path path = referencePath();
        assertTrue(Files.isRegularFile(path),
                "CPU-native SRU receipt is required; run writeCpuNativeReference first: " + path);
        long fileSize = Files.size(path);
        assertTrue(fileSize > 0 && fileSize <= MAX_REFERENCE_BYTES,
                "CPU-native SRU receipt has invalid size " + fileSize + " at " + path);
        byte[] receiptBytes = Files.readAllBytes(path);
        byte[] payload;
        try (DataInputStream receipt = new DataInputStream(new ByteArrayInputStream(receiptBytes))) {
            assertEquals(REFERENCE_MAGIC, receipt.readInt(), "Invalid SRU reference receipt magic");
            assertEquals(REFERENCE_VERSION, receipt.readInt(), "Unsupported SRU reference receipt version");
            int payloadLength = receipt.readInt();
            assertTrue(payloadLength > 0 && payloadLength <= MAX_REFERENCE_BYTES,
                    "Invalid SRU reference payload length: " + payloadLength);
            String expectedDigest = receipt.readUTF();
            payload = new byte[payloadLength];
            receipt.readFully(payload);
            assertEquals(0, receipt.available(), "Trailing bytes after SRU reference receipt payload");
            assertEquals(expectedDigest, sha256(payload), "SRU reference receipt digest mismatch");
        }

        NativeReference[] cases = new NativeReference[2];
        try (DataInputStream input = new DataInputStream(new ByteArrayInputStream(payload))) {
            assertEquals("cpu-native-sru-reference-v1", input.readUTF(), "Unexpected SRU reference producer");
            assertEquals(CPU_BACKEND, input.readUTF(), "Receipt producer backend is not native CPU");
            assertEquals(CPU_BACKEND, input.readUTF(), "Receipt active backend is not native CPU");
            assertTrue(input.readUTF().startsWith("org.nd4j.linalg.cpu.nativecpu."),
                    "Receipt executioner class is not CPU native");
            assertEquals(OpExecutioner.ExecutionerType.NATIVE_CPU.name(), input.readUTF(),
                    "Receipt executioner is not NATIVE_CPU");
            assertEquals(2, input.readInt(), "Receipt must contain masked and unmasked cases");
            for (int i = 0; i < cases.length; i++) {
                boolean caseMasked = input.readBoolean();
                assertEquals(i == 1, caseMasked, "Unexpected CPU-reference case ordering");
                cases[i] = readReferenceCase(input, caseMasked);
            }
            assertEquals(0, input.available(), "Unexpected trailing data in SRU reference payload");

            int selected = masked ? 1 : 0;
            NativeReference result = cases[selected];
            cases[selected] = null;
            return result;
        } finally {
            for (NativeReference reference : cases) if (reference != null) reference.close();
        }
    }

    private static NativeReference readReferenceCase(DataInputStream input, boolean masked) throws IOException {
        INDArray[] arrays = new INDArray[7];
        try {
            arrays[0] = readReferenceArray(input, "x", BATCH, FEATURES, TIME);
            arrays[1] = readReferenceArray(input, "w", 3 * FEATURES, FEATURES);
            arrays[2] = readReferenceArray(input, "b", 2 * FEATURES);
            arrays[3] = readReferenceArray(input, "c0", BATCH, FEATURES);
            boolean hasMask = input.readBoolean();
            assertEquals(masked, hasMask, "Mask metadata does not match the case");
            if (hasMask) arrays[4] = readReferenceArray(input, "mask", BATCH, FEATURES);
            arrays[5] = readReferenceArray(input, "h", BATCH, FEATURES, TIME);
            arrays[6] = readReferenceArray(input, "cSequence", BATCH, FEATURES, TIME);
            return new NativeReference(arrays[0], arrays[1], arrays[2], arrays[3],
                    arrays[4], arrays[5], arrays[6]);
        } catch (IOException | RuntimeException | Error e) {
            closeArrays(arrays);
            throw e;
        }
    }

    private static INDArray readReferenceArray(DataInputStream input, String expectedName,
                                               long... expectedShape) throws IOException {
        assertEquals(expectedName, input.readUTF(), "Unexpected array in CPU-native reference receipt");
        assertEquals(DataType.FLOAT.name(), input.readUTF(), "CPU-native reference dtype mismatch for " + expectedName);
        int rank = input.readInt();
        assertEquals(expectedShape.length, rank, "CPU-native reference rank mismatch for " + expectedName);
        long[] shape = new long[rank];
        for (int i = 0; i < rank; i++) shape[i] = input.readLong();
        assertArrayEquals(expectedShape, shape, "CPU-native reference shape mismatch for " + expectedName);
        INDArray array = Nd4j.read(input);
        assertEquals(DataType.FLOAT, array.dataType(), "Serialized CPU-native reference dtype mismatch for " + expectedName);
        assertArrayEquals(expectedShape, array.shape(), "Serialized CPU-native reference shape mismatch for " + expectedName);
        return array;
    }

    private static INDArray patternedArray(int length, float step, int offset, long... shape) {
        float[] values = new float[length];
        for (int i = 0; i < values.length; i++) values[i] = (i % 19 - 9 + offset) * step;
        return Nd4j.create(values, shape, DataType.FLOAT);
    }

    private static INDArray maskArray(int length, long... shape) {
        float[] values = new float[length];
        for (int i = 0; i < values.length; i++) values[i] = (i % 3 == 0) ? 0.0f : 1.0f;
        return Nd4j.create(values, shape, DataType.FLOAT);
    }

    private static void closeArrays(INDArray[] arrays) {
        for (INDArray array : arrays) if (array != null) array.close();
    }

    private static final class NativeReference implements AutoCloseable {
        private final INDArray x;
        private final INDArray w;
        private final INDArray b;
        private final INDArray c0;
        private final INDArray mask;
        private final INDArray h;
        private final INDArray cSequence;

        private NativeReference(INDArray x, INDArray w, INDArray b, INDArray c0,
                                INDArray mask, INDArray h, INDArray cSequence) {
            this.x = x;
            this.w = w;
            this.b = b;
            this.c0 = c0;
            this.mask = mask;
            this.h = h;
            this.cSequence = cSequence;
        }

        @Override
        public void close() {
            closeArrays(new INDArray[]{x, w, b, c0, mask, h, cSequence});
        }
    }

    private static JsonObject findSruSegment(SameDiff graph) {
        String segmentsJson = Nd4j.getNativeOps().getPlanSegmentsSummaryJson(
                DspPlanAssertions.getPlanHandleForQuery(graph));
        JsonArray segments = new JsonParser().parse(segmentsJson).getAsJsonArray();
        for (JsonElement element : segments) {
            JsonObject segment = element.getAsJsonObject();
            JsonObject ops = segment.getAsJsonObject("ops");
            if (ops != null && ops.has("sru") && ops.get("sru").getAsInt() > 0)
                return segment;
        }
        throw new AssertionError("No PJRT-compiled SRU segment in " + segmentsJson);
    }

    private static JsonObject findArtifact(JsonObject segment, String reportText) {
        JsonObject report = new JsonParser().parse(reportText).getAsJsonObject();
        JsonObject container = report.getAsJsonObject("structuredArtifacts");
        assertEquals(0, container.get("recordOverflowCount").getAsInt(), reportText);
        JsonArray artifacts = container.getAsJsonArray("records");
        JsonObject matched = null;
        int matchingArtifacts = 0;
        for (JsonElement element : artifacts) {
            JsonObject artifact = element.getAsJsonObject();
            if (artifact.get("startSlot").getAsInt() == segment.get("startSlot").getAsInt()
                    && artifact.get("endSlot").getAsInt() == segment.get("endSlot").getAsInt()
                    && artifact.get("shapeKey").getAsLong() == segment.get("shapeKey").getAsLong()
                    && artifact.get("planSegmentIdentity").getAsString()
                            .equals(segment.get("planSegmentIdentity").getAsString())) {
                matched = artifact;
                matchingArtifacts++;
            }
        }
        assertEquals(1, matchingArtifacts,
                "The report must identify exactly one captured compiler input for this plan segment: " + reportText);
        assertEquals("captured", matched.get("status").getAsString(), matched.toString());
        assertTrue(matched.get("digestSha256").getAsString().matches("[0-9a-f]{64}"), matched.toString());
        return matched;
    }

    private static INDArray[] nativeSru(INDArray x, INDArray w, INDArray b, INDArray c0, INDArray mask) {
        INDArray h = Nd4j.create(x.dataType(), x.size(0), x.size(1), x.size(2));
        INDArray c = Nd4j.create(x.dataType(), x.size(0), x.size(1), x.size(2));
        SRUWeights weights = SRUWeights.builder().iWeights(w).iBias(b).build();
        SRU op = mask == null ? new SRU(x, c0, weights) : new SRU(x, c0, mask, weights);
        try (OpContext context = Nd4j.getExecutioner().buildContext()) {
            context.allowHelpers(false);
            context.setInputArrays(op.inputArguments());
            context.setOutputArrays(h, c);
            Nd4j.exec(op, context);
        } catch (Exception | Error e) {
            h.close();
            c.close();
            throw new RuntimeException("Native CPU SRU reference execution failed", e);
        }
        return new INDArray[]{h, c};
    }

    /**
     * The TPU lane's output against the native CPU receipt (ADR-0184 decision 5): native's bits, or the bound the
     * central catalog declares for {@link #SRU_ROWS} on the StableHLO engine.
     */
    private static void assertMatchesNative(INDArray expected, INDArray actual, String context) {
        KernelCatalogComparison.assertLaneMatchesNative(LaneUnderTest.TPU, SRU_ROWS, context, expected, actual);
    }

    private static String sha256(byte[] bytes) throws Exception {
        byte[] digest = MessageDigest.getInstance("SHA-256").digest(bytes);
        StringBuilder hex = new StringBuilder(digest.length * 2);
        for (byte value : digest) hex.append(String.format("%02x", value & 0xff));
        return hex.toString();
    }

    private static int count(String value, String fragment) {
        int count = 0;
        int offset = 0;
        while ((offset = value.indexOf(fragment, offset)) >= 0) {
            count++;
            offset += fragment.length();
        }
        return count;
    }

}
