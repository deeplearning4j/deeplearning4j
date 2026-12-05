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
package org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx;

import onnx.Onnx;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.onnxruntime.runner.OnnxRuntimeRunner;
import org.nd4j.samediff.frameworkimport.onnx.importer.OnnxFrameworkImporter;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;

import static org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.intAttr;
import static org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.makeValueInfo;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * ONNX Reshape's allowzero (opset 14). With allowzero=0 a 0 in the target shape copies the input's extent at that
 * position; with allowzero=1 it is a literal zero extent, and a target holding both a 0 and a -1 is invalid. The
 * import passes the attribute to reshape_no_copy as its bArg 0. Data and shape are graph inputs, so the import cannot
 * fold the shape: the native shape function resolves it at runtime.
 *
 * Every expected shape and value is hand-computed from the ONNX operator spec; ONNX Runtime runs the same model as an
 * independent check of each valid case. The refused cases are invalid ONNX and must fail in the native shape
 * function with its stated reason, never produce an output.
 */
@Tag(TagNames.ONNX)
public class OnnxReshapeAllowZeroImportTest {

    /** allowzero first appears in Reshape-14. */
    private static final int ALLOWZERO_OPSET = 14;

    private static final String ZERO_EXTENT_REFUSAL = "a zero extent holds no element";
    private static final String ZERO_BESIDE_INFERRED_REFUSAL = "cannot also hold a -1";

    @TempDir
    Path tempDir;

    // ------------------------------------------------------------ valid cases

    /** allowzero=1: empty [2, 0] to [0, 0, 3] keeps both zeros literal, so [0, 0, 3] (allowzero=0 gives [2, 0, 3]). */
    @Test
    public void testAllowZeroKeepsLiteralZeroExtents() throws Exception {
        assertImport(reshapeModel(1, new long[]{2, 0}, 3), Nd4j.create(DataType.FLOAT, 2, 0),
                Nd4j.createFromArray(0L, 0L, 3L), Nd4j.create(DataType.FLOAT, 0, 0, 3));
    }

    /** allowzero=0, the same data and shape: each 0 copies the input's extent there, so [2, 0, 3]. */
    @Test
    public void testWithoutAllowZeroEmptyInputCopiesInputExtents() throws Exception {
        assertImport(reshapeModel(0, new long[]{2, 0}, 3), Nd4j.create(DataType.FLOAT, 2, 0),
                Nd4j.createFromArray(0L, 0L, 3L), Nd4j.create(DataType.FLOAT, 2, 0, 3));
    }

    /** allowzero=0: [2, 3, 4] to [0, 12] copies the 2, so [2, 12] over the same 24 elements. */
    @Test
    public void testWithoutAllowZeroCopiesInputExtent() throws Exception {
        assertImport(reshapeModel(0, new long[]{2, 3, 4}, 2), iota(2, 3, 4),
                Nd4j.createFromArray(0L, 12L), iota(2, 12));
    }

    /** allowzero=1 with no 0 in the target: [2, 3, 4] to [4, -1] infers the 6, so [4, 6]. */
    @Test
    public void testAllowZeroWithoutZerosInfersExtent() throws Exception {
        assertImport(reshapeModel(1, new long[]{2, 3, 4}, 2), iota(2, 3, 4),
                Nd4j.createFromArray(4L, -1L), iota(4, 6));
    }

    // ---------------------------------------------------------- refused cases

    /** allowzero=1: [2, 3] to [6, 0] would drop all 6 elements. */
    @Test
    public void testAllowZeroRefusesZeroExtentOfNonEmptyInput() throws Exception {
        assertImportRefuses(reshapeModel(1, new long[]{2, 3}, 2), iota(2, 3),
                Nd4j.createFromArray(6L, 0L), ZERO_EXTENT_REFUSAL);
    }

    /** allowzero=1: a target holding both a 0 and a -1 is invalid (the -1 would be unresolvable). */
    @Test
    public void testAllowZeroRefusesZeroBesideInferredExtent() throws Exception {
        assertImportRefuses(reshapeModel(1, new long[]{2, 0}, 2), Nd4j.create(DataType.FLOAT, 2, 0),
                Nd4j.createFromArray(0L, -1L), ZERO_BESIDE_INFERRED_REFUSAL);
    }

    /** allowzero=0: the 0 in [6, 0] lies beyond rank-1 [6], so there is no extent to copy; it would drop 6 elements. */
    @Test
    public void testWithoutAllowZeroRefusesZeroBeyondInputRank() throws Exception {
        assertImportRefuses(reshapeModel(0, new long[]{6}, 2), iota(6),
                Nd4j.createFromArray(6L, 0L), ZERO_EXTENT_REFUSAL);
    }

    // ---------------------------------------------------------------- models

    private static Onnx.ModelProto reshapeModel(long allowZero, long[] dataShape, long shapeLength) {
        Onnx.NodeProto reshape = Onnx.NodeProto.newBuilder()
                .setOpType("Reshape").setName("reshape")
                .addInput("data").addInput("shape").addOutput("output")
                .addAttribute(intAttr("allowzero", allowZero))
                .build();
        Onnx.GraphProto graph = Onnx.GraphProto.newBuilder()
                .setName("reshape_allowzero")
                .addNode(reshape)
                .addInput(makeValueInfo("data", DataType.FLOAT, dataShape))
                .addInput(makeValueInfo("shape", DataType.INT64, new long[]{shapeLength}))
                .addOutput(makeValueInfo("output", DataType.FLOAT, null))
                .build();
        return Onnx.ModelProto.newBuilder()
                .setIrVersion(7)
                .setGraph(graph)
                .addOpsetImport(Onnx.OperatorSetIdProto.newBuilder().setDomain("").setVersion(ALLOWZERO_OPSET))
                .build();
    }

    /** Float tensor of the given shape holding 0, 1, 2, ... in row-major order. */
    private static INDArray iota(long... shape) {
        long length = 1;
        for (long dim : shape) {
            length *= dim;
        }
        float[] values = new float[(int) length];
        for (int i = 0; i < values.length; i++) {
            values[i] = i;
        }
        return Nd4j.createFromArray(values).reshape(shape);
    }

    private File writeModel(Onnx.ModelProto model) throws Exception {
        File modelFile = Files.createTempFile(tempDir, "reshape", ".onnx").toFile();
        Files.write(modelFile.toPath(), model.toByteArray());
        return modelFile;
    }

    private static INDArray importAndRun(File modelFile, Map<String, INDArray> inputs) {
        SameDiff sd = new OnnxFrameworkImporter().runImport(modelFile.getAbsolutePath(), inputs, false, false);
        return sd.output(inputs, "output").get("output");
    }

    /** Shape, emptiness and (for an output with elements) values equal {@code expected}. */
    private static void assertMatches(INDArray expected, INDArray actual, String side) {
        assertArrayEquals(expected.shape(), actual.shape(), side + " output shape");
        assertEquals(expected.isEmpty(), actual.isEmpty(), side + " output emptiness");
        if (!expected.isEmpty()) {
            assertEquals(expected, actual.castTo(expected.dataType()), side + " output values");
        }
    }

    /**
     * Imports the model, runs it on (data, shape) and asserts the SameDiff output equals the hand-computed
     * {@code expected}; then asserts ONNX Runtime agrees with that expectation.
     */
    private void assertImport(Onnx.ModelProto model, INDArray data, INDArray shape, INDArray expected)
            throws Exception {
        Map<String, INDArray> inputs = Map.of("data", data, "shape", shape);
        File modelFile = writeModel(model);
        Nd4j.getExecutioner().commit();

        assertMatches(expected, importAndRun(modelFile, inputs), "imported");

        INDArray reference;
        try (OnnxRuntimeRunner runner = OnnxRuntimeRunner.builder()
                .modelUri(modelFile.getAbsolutePath())
                .build()) {
            reference = runner.exec(inputs).get("output");
        }
        assertMatches(expected, reference, "ONNX Runtime");
    }

    /** Imports and runs the model, asserting it fails with the native shape function's {@code reason}. */
    private void assertImportRefuses(Onnx.ModelProto model, INDArray data, INDArray shape, String reason)
            throws Exception {
        Map<String, INDArray> inputs = Map.of("data", data, "shape", shape);
        File modelFile = writeModel(model);
        Nd4j.getExecutioner().commit();

        Exception thrown = assertThrows(Exception.class, () -> importAndRun(modelFile, inputs));
        StringBuilder messages = new StringBuilder();
        for (Throwable t = thrown; t != null; t = t.getCause()) {
            messages.append(t.getClass().getSimpleName()).append(": ").append(t.getMessage()).append('\n');
        }
        assertTrue(messages.toString().contains(reason),
                "expected the native refusal \"" + reason + "\", got:\n" + messages);
    }
}
