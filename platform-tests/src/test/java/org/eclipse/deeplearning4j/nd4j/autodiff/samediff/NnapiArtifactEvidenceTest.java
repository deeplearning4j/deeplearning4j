/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.security.MessageDigest;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.ggml.format.GGMLDataType;
import org.nd4j.ggml.quantization.QuantizerFactory;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Device qualification only. Missing Android/NNAPI is a failure, never positive desktop proof. */
@Tag("android-nnapi")
class NnapiArtifactEvidenceTest {
    private static final String BACKEND = "Android NNAPI";
    private static final int K = 256;
    private static final int N = 8;

    private static void requireEnabledArtifact() {
        assertTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_NNAPI"),
                "Run on the approved NNAPI-enabled Android artifact, not a desktop #if-off build");
    }

    @Test
    void contractionMatchesNativeOracleAndAttestsItsExactCompiledStorageCell() {
        requireEnabledArtifact();
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Set<String> before = artifactIds();
        try (INDArray x = Nd4j.arange(30).castTo(DataType.FLOAT).reshape(5, 6).subi(15);
             INDArray y = Nd4j.arange(24).castTo(DataType.FLOAT).reshape(6, 4).subi(12);
             SameDiff reference = contraction(); SameDiff compiled = contraction()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            try (INDArray expected = reference.output(Map.of("x", x, "y", y), "out").get("out").dup()) {
                enableStrictNnapi(compiled);
                for (int replay = 0; replay < 4; replay++) {
                    INDArray actual = compiled.output(Map.of("x", x, "y", y), "out").get("out");
                    assertArrayEquals(expected.shape(), actual.shape());
                    assertEquals(expected.dataType(), actual.dataType());
                    assertArrayEquals(expected.data().asFloat(), actual.data().asFloat(),
                            "exact small-integer native contraction, replay=" + replay);
                }
                requirePlacement(compiled.dsp());
                Set<String> artifacts = requireEvidence("declarable/matmul", "F32,F32", "F32");
                artifacts.removeAll(before);
                assertFalse(artifacts.isEmpty(), "this invocation must produce its own successfully executed artifact");
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    static Stream<Arguments> calibratedCases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (DataType storage : new DataType[]{DataType.BYTE, DataType.UBYTE})
            for (boolean rankThree : new boolean[]{false, true})
                for (DataType output : new DataType[]{DataType.FLOAT, DataType.HALF})
                    cases.add(Arguments.of(storage, rankThree, output));
        return cases.build();
    }

    @ParameterizedTest(name = "packed={0}, rank3={1}, output={2}")
    @MethodSource("calibratedCases")
    void calibratedQ4ProjectionPreservesPackedProvenancePresentationAndRangeFailure(
            DataType storage, boolean rankThree, DataType output) throws Exception {
        requireEnabledArtifact();
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Set<String> before = artifactIds();
        float[] weights = new float[N * K];
        for (int i = 0; i < weights.length; i++) weights[i] = ((i * 7) % 29 - 14) / 16.0f;
        byte[] bytes = QuantizerFactory.getQuantizer(GGMLDataType.GGML_TYPE_Q4_K).quantize(weights);
        assertEquals(GgmlQMatMul.expectedPackedBytes(GgmlQMatMul.GGML_QUANT_Q4_K, N, K), bytes.length);
        long[] shape = rankThree ? new long[]{1, 2, K} : new long[]{2, K};
        try (INDArray packed = packedArray(bytes, storage);
             SameDiff oracle = projection(packed, shape, output, null)) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            MessageDigest dataset = MessageDigest.getInstance("SHA-256");
            float activationMaximum = 0.0f;
            float outputMaximum = 0.0f;
            // Finalize against thirty-two actual native-oracle observations,
            // not the first warmup activation or an invented calibration digest.
            for (int sample = 0; sample < 32; sample++) {
                float[] values = sample(sample);
                ByteBuffer serialization = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
                for (float value : values) {
                    activationMaximum = Math.max(activationMaximum, Math.abs(value));
                    serialization.putFloat(value);
                }
                dataset.update(serialization.array());
                try (INDArray activation = Nd4j.createFromArray(values).reshape(shape)) {
                    INDArray observed = oracle.output(Map.of("x", activation), "out").get("out");
                    for (float value : observed.data().asFloat()) outputMaximum = Math.max(outputMaximum, Math.abs(value));
                }
            }
            String[] metadata = {"sdx.nnapi.q4.calibration.v1", "32", hex(dataset.digest()),
                    Float.toString(Math.max(activationMaximum * 2.0f, 0.01f) / 127.0f),
                    Float.toString(Math.max(outputMaximum * 2.0f, 0.01f) / 126.0f)};
            float outputScale = Float.parseFloat(metadata[4]);
            try (SameDiff compiled = projection(packed, shape, output, metadata);
                 INDArray activation = Nd4j.createFromArray(sample(9)).reshape(shape)) {
                try (INDArray expected = oracle.output(Map.of("x", activation), "out").get("out").dup()) {
                    enableStrictNnapi(compiled);
                    for (int replay = 0; replay < 4; replay++) {
                        INDArray actual = compiled.output(Map.of("x", activation), "out").get("out");
                        assertEquals(output, actual.dataType());
                        assertArrayEquals(rankThree ? new long[]{1, 2, N} : new long[]{2, N}, actual.shape());
                        assertArrayEquals(expected.data().asFloat(), actual.data().asFloat(),
                                Math.max(0.15f, 4.0f * outputScale), "calibrated Q4 projection differs from native");
                    }
                }
                requirePlacement(compiled.dsp());
                Set<String> artifacts = requireEvidence("declarable/ggml_qmatmul",
                        "F32," + (storage == DataType.BYTE ? "I8" : "U8"), output == DataType.FLOAT ? "F32" : "F16",
                        output == DataType.FLOAT ? "F32" : "F16");
                artifacts.removeAll(before);
                assertFalse(artifacts.isEmpty(), "a plain BATCH_MATMUL admission is not calibrated Q4 emission");
                // The evidence row's lowering ABI must be the calibrated one
                // (the kTensorG3Q4LoweringAbi digest the emitter stamps), so a
                // plain BATCH_MATMUL artifact can never satisfy this check.
                for (String id : artifacts)
                    assertTrue(id.startsWith("android.nnapi/"), id);
                assertArrayEquals(bytes, packedBytes(packed), "borrowed packed source bytes changed");
                assertArrayEquals(bytes, packedBytes(compiled.getArrForVarName("packed")),
                        "the compiled graph's immutable INT8/UINT8 source bytes changed during conversion");
                // Only after successful compiled placement and oracle parity:
                // changing the live activation beyond its frozen envelope must
                // fail before publication, not clip or execute another backend.
                try (INDArray outside = activation.mul(10000.0)) {
                    assertThrows(RuntimeException.class, () -> compiled.output(Map.of("x", outside), "out"));
                }
                String[] tooFew = metadata.clone();
                tooFew[1] = "31";
                requireRejectedCalibration(packed, shape, output, tooFew, activation);
                String[] malformedDigest = metadata.clone();
                malformedDigest[2] = metadata[2].toUpperCase();
                requireRejectedCalibration(packed, shape, output, malformedDigest, activation);
                String[] invalidScale = metadata.clone();
                invalidScale[3] = "0";
                requireRejectedCalibration(packed, shape, output, invalidScale, activation);
                String[] overflowingOutput = metadata.clone();
                overflowingOutput[4] = Float.toString(outputScale / 10000.0f);
                requireRejectedCalibration(packed, shape, output, overflowingOutput, activation);
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void requireRejectedCalibration(INDArray packed, long[] shape, DataType output,
            String[] metadata, INDArray activation) {
        try (SameDiff invalid = projection(packed, shape, output, metadata)) {
            enableStrictNnapi(invalid);
            assertThrows(RuntimeException.class, () -> invalid.output(Map.of("x", activation), "out"),
                    "invalid/failing calibrated deployment must not clip, downgrade or execute native");
        }
    }

    private static float[] sample(int sample) {
        float[] values = new float[2 * K];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 11 + sample * 5) % 31 - 15) / 32.0f;
        return values;
    }

    private static INDArray packedArray(byte[] bytes, DataType storage) {
        if (storage == DataType.BYTE) return Nd4j.createFromArray(bytes);
        int[] unsigned = new int[bytes.length];
        for (int i = 0; i < bytes.length; i++) unsigned[i] = Byte.toUnsignedInt(bytes[i]);
        try (INDArray values = Nd4j.createFromArray(unsigned)) {
            return values.castTo(DataType.UBYTE);
        }
    }

    private static byte[] packedBytes(INDArray packed) {
        int[] values = packed.data().asInt();
        byte[] result = new byte[values.length];
        for (int i = 0; i < values.length; i++) result[i] = (byte) values[i];
        return result;
    }

    private static String hex(byte[] values) {
        StringBuilder result = new StringBuilder();
        for (byte value : values) result.append(String.format("%02x", Byte.toUnsignedInt(value)));
        return result.toString();
    }

    private static SameDiff contraction() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 5, 6);
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, 6, 4);
        sd.mmul("out", x, y);
        return sd;
    }

    private static SameDiff projection(INDArray packed, long[] shape, DataType output, String[] metadata) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, shape);
        // SameDiff owns/closes constants. Each oracle/candidate owns its own
        // byte-identical allocation; closing a negative case cannot free the
        // live candidate's immutable resource.
        SDVariable weight = sd.constant("packed", packed.dup('c'));
        GgmlQMatMul op = new GgmlQMatMul(sd, x, weight, GgmlQMatMul.GGML_QUANT_Q4_K,
                N, K, output == DataType.FLOAT ? GgmlQMatMul.OUTPUT_FLOAT32 : GgmlQMatMul.OUTPUT_FLOAT16);
        if (metadata != null) op.addSArgument(metadata);
        op.outputVariable().rename("out");
        return sd;
    }

    private static void enableStrictNnapi(SameDiff sd) {
        InferenceSession.setDynamicShapePlanEnabled(true);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        // This is the tested deployment policy, not a production mode override
        // to avoid replay: NNAPI mode requires complete compiler placement.
        sd.setGraphExecutionMode(GraphExecutionMode.NNAPI);
    }

    private static void requirePlacement(DspHandle handle) {
        assertTrue(handle.isCompiled());
        assertTrue(handle.availableBackends().contains(BACKEND), handle.availableBackends().toString());
        assertTrue(handle.numSegments() > 0);
        for (int segment = 0; segment < handle.numSegments(); segment++) {
            assertEquals(BACKEND, handle.segmentCompiledBackend(segment));
            JsonObject audit = new JsonParser().parse(handle.segmentCompilationAudit(segment)).getAsJsonObject();
            assertTrue(audit.has("operations"), audit.toString());
            assertTrue(audit.getAsJsonArray("operations").size() > 0, audit.toString());
            for (JsonElement item : audit.getAsJsonArray("operations")) {
                JsonObject operation = item.getAsJsonObject();
                assertTrue(operation.get("wasCompiled").getAsBoolean(), operation.toString());
                assertFalse(operation.get("isNativeHandled").getAsBoolean(), operation.toString());
            }
        }
    }

    private static Set<String> artifactIds() {
        Set<String> ids = new HashSet<>();
        for (String line : Nd4j.getNativeOps().kernelSpecObservedCoverageReport().split("\n")) {
            if (!line.startsWith("COVERAGE_OBSERVED nnapi ")) continue;
            String[] fields = line.split(" ");
            if (fields.length == 13) ids.add(fields[12]);
        }
        return ids;
    }

    private static Set<String> requireEvidence(String identity, String inputs, String outputs) {
        return requireEvidence(identity, inputs, outputs, "F32");
    }

    // `computeColumn` is the catalog's observed compute/storage column: the
    // calibrated Q4K CONV_2D presents the row's own f32/f16 boundary (the INT8
    // boundary storages are the projected quantized tuple's own fields), so a
    // HALF-result case observes F16 there while its contract stays INT8 x INT8
    // -> INT32 accumulator.
    private static Set<String> requireEvidence(String identity, String inputs, String outputs,
            String computeColumn) {
        Set<String> ids = new HashSet<>();
        String report = Nd4j.getNativeOps().kernelSpecObservedCoverageReport();
        for (String line : report.split("\n")) {
            if (!line.startsWith("COVERAGE_OBSERVED nnapi " + identity + " F32 ")) continue;
            String[] fields = line.split(" ");
            assertEquals(13, fields.length, line);
            if (!"1".equals(fields[7])) continue;
            assertEquals("1", fields[5], "real finished model evidence: " + line);
            assertEquals("1", fields[6], "successful compiler evidence: " + line);
            assertEquals(inputs, fields[9], "actual packed/storage tuple: " + line);
            assertEquals(outputs, fields[10], line);
            assertEquals(computeColumn, fields[11], line);
            assertFalse(fields[4].isEmpty(), line);
            assertTrue(fields[12].matches("android\\.nnapi/[0-9a-f]{64}/[1-9][0-9]*"), line);
            if ("1".equals(fields[8])) ids.add(fields[12]);
        }
        assertFalse(ids.isEmpty(), "no exact successfully reused NNAPI artifact; admission/SUPPLY is insufficient\n" + report);
        return ids;
    }
}
