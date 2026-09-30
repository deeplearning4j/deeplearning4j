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
import org.nd4j.samediff.frameworkimport.onnx.ir.OnnxIRTensor;
import org.nd4j.shade.protobuf.ByteString;

import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;

import static org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.*;
import static org.junit.jupiter.api.Assertions.*;

/**
 * 0-d ONNX tensors stored as raw_data, which is how PyTorch exports every scalar constant,
 * must import as rank 0. They used to import as [1], so a Gather on a scalar index kept the
 * gathered axis, and ReduceSum hid the extra axis by reducing integer inputs over all axes.
 * Idefics3 (SmolDocling) counts image patches with exactly that Gather + ReduceSum chain.
 */
@Tag(TagNames.ONNX)
public class OnnxRawScalarConstantImportTest {

    @TempDir
    Path tempDir;

    @Test
    public void testRawDataScalarImportsAsRank0() {
        INDArray int64 = new OnnxIRTensor(rawInt64("i", new long[0], 7L)).toNd4jNDArray();
        assertEquals(0, int64.rank());
        assertEquals(DataType.INT64, int64.dataType());
        assertEquals(7L, int64.getLong(0));

        INDArray fp32 = new OnnxIRTensor(rawFloat("f", new long[0], 2.5f)).toNd4jNDArray();
        assertEquals(0, fp32.rank());
        assertEquals(2.5f, fp32.getFloat(0), 0f);

        INDArray vector = new OnnxIRTensor(rawInt64("v", new long[]{1}, 7L)).toNd4jNDArray();
        assertArrayEquals(new long[]{1}, vector.shape());
    }

    @Test
    public void testGatherOnScalarConstantIndexDropsAxis() throws Exception {
        INDArray out = assertMatchesOrt(gatherOnConstantIndex(new long[0]), gatherData(), "output");
        assertArrayEquals(new long[]{2, 3}, out.shape());
    }

    @Test
    public void testGatherOnSingleElementConstantIndexKeepsAxis() throws Exception {
        INDArray out = assertMatchesOrt(gatherOnConstantIndex(new long[]{1}), gatherData(), "output");
        assertArrayEquals(new long[]{2, 3, 1}, out.shape());
    }

    @Test
    public void testInt64ReduceSumKeepsUnreducedAxes() throws Exception {
        Onnx.NodeProto reduce = Onnx.NodeProto.newBuilder()
                .setOpType("ReduceSum").setName("reduce")
                .addInput("data").addInput("axes").addOutput("output")
                .addAttribute(intAttr("keepdims", 0))
                .build();
        Onnx.GraphProto graph = Onnx.GraphProto.newBuilder()
                .setName("reduce_sum_int64")
                .addNode(reduce)
                .addInitializer(rawInt64("axes", new long[]{1}, 1L))
                .addInput(makeValueInfo("data", DataType.INT64, new long[]{3, 4}))
                .addOutput(makeValueInfo("output", DataType.INT64, null))
                .build();
        INDArray data = Nd4j.createFromArray(0L, 1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L, 9L, 10L, 11L).reshape(3, 4);

        INDArray out = assertMatchesOrt(model(graph), Map.of("data", data), "output");
        assertEquals(Nd4j.createFromArray(6L, 22L, 38L), out);
    }

    /** SameDiff stores reduce-all as null dimensions; the import shape-infers it eagerly. */
    @Test
    public void testReduceSumWithoutAxesReducesAll() throws Exception {
        Map<String, INDArray> inputs = Map.of("data",
                Nd4j.createFromArray(0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f, 10f, 11f).reshape(3, 4));

        INDArray scalar = assertMatchesOrt(reduceSumWithoutAxes(0), inputs, "output");
        assertEquals(0, scalar.rank());
        assertEquals(66f, scalar.getFloat(0), 0f);

        INDArray kept = assertMatchesOrt(reduceSumWithoutAxes(1), inputs, "output");
        assertArrayEquals(new long[]{1, 1}, kept.shape());
    }

    /** ReduceSum with no axes input, so it reduces every axis (noop_with_empty_axes defaults to 0). */
    private static Onnx.ModelProto reduceSumWithoutAxes(int keepdims) {
        Onnx.NodeProto reduce = Onnx.NodeProto.newBuilder()
                .setOpType("ReduceSum").setName("reduce")
                .addInput("data").addOutput("output")
                .addAttribute(intAttr("keepdims", keepdims))
                .build();
        Onnx.GraphProto graph = Onnx.GraphProto.newBuilder()
                .setName("reduce_sum_all")
                .addNode(reduce)
                .addInput(makeValueInfo("data", DataType.FLOAT, new long[]{3, 4}))
                .addOutput(makeValueInfo("output", DataType.FLOAT, null))
                .build();
        return model(graph);
    }

    /** Gather along axis 2 of a [2,3,4] input, with the index produced by a Constant node. */
    private static Onnx.ModelProto gatherOnConstantIndex(long[] indexShape) {
        Onnx.NodeProto constant = Onnx.NodeProto.newBuilder()
                .setOpType("Constant").setName("index_constant").addOutput("index")
                .addAttribute(Onnx.AttributeProto.newBuilder()
                        .setName("value")
                        .setType(Onnx.AttributeProto.AttributeType.TENSOR)
                        .setT(rawInt64("index_value", indexShape, 1L)))
                .build();
        Onnx.NodeProto gather = Onnx.NodeProto.newBuilder()
                .setOpType("Gather").setName("gather")
                .addInput("data").addInput("index").addOutput("output")
                .addAttribute(intAttr("axis", 2))
                .build();
        Onnx.GraphProto graph = Onnx.GraphProto.newBuilder()
                .setName("gather_constant_index")
                .addNode(constant)
                .addNode(gather)
                .addInput(makeValueInfo("data", DataType.FLOAT, new long[]{2, 3, 4}))
                .addOutput(makeValueInfo("output", DataType.FLOAT, null))
                .build();
        return model(graph);
    }

    private static Map<String, INDArray> gatherData() {
        float[] values = new float[24];
        for (int i = 0; i < values.length; i++) {
            values[i] = i;
        }
        return Map.of("data", Nd4j.createFromArray(values).reshape(2, 3, 4));
    }

    private static Onnx.ModelProto model(Onnx.GraphProto graph) {
        return Onnx.ModelProto.newBuilder()
                .setIrVersion(7)
                .setGraph(graph)
                .addOpsetImport(Onnx.OperatorSetIdProto.newBuilder().setDomain("").setVersion(DEFAULT_OPSET))
                .build();
    }

    /** Runs the model through ONNX Runtime and the SameDiff import; returns the SameDiff output. */
    private INDArray assertMatchesOrt(Onnx.ModelProto model, Map<String, INDArray> inputs, String output)
            throws Exception {
        File modelFile = Files.createTempFile(tempDir, "model", ".onnx").toFile();
        Files.write(modelFile.toPath(), model.toByteArray());
        Nd4j.getExecutioner().commit();

        INDArray expected;
        try (OnnxRuntimeRunner runner = OnnxRuntimeRunner.builder()
                .modelUri(modelFile.getAbsolutePath())
                .build()) {
            expected = runner.exec(inputs).get(output);
        }
        SameDiff sd = new OnnxFrameworkImporter().runImport(modelFile.getAbsolutePath(), inputs, false, false);
        INDArray actual = sd.output(inputs, output).get(output);

        assertArrayEquals(expected.shape(), actual.shape(), "shape of " + output);
        assertEquals(expected, actual.castTo(expected.dataType()), "values of " + output);
        return actual;
    }

    private static Onnx.TensorProto rawInt64(String name, long[] dims, long... values) {
        ByteBuffer bytes = ByteBuffer.allocate(values.length * Long.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (long value : values) {
            bytes.putLong(value);
        }
        return rawTensor(name, dims, Onnx.TensorProto.DataType.INT64, bytes.array());
    }

    private static Onnx.TensorProto rawFloat(String name, long[] dims, float... values) {
        ByteBuffer bytes = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (float value : values) {
            bytes.putFloat(value);
        }
        return rawTensor(name, dims, Onnx.TensorProto.DataType.FLOAT, bytes.array());
    }

    private static Onnx.TensorProto rawTensor(String name, long[] dims, Onnx.TensorProto.DataType type,
                                              byte[] bytes) {
        Onnx.TensorProto.Builder tensor = Onnx.TensorProto.newBuilder()
                .setName(name)
                .setDataType(type.getNumber())
                .setRawData(ByteString.copyFrom(bytes));
        for (long dim : dims) {
            tensor.addDims(dim);
        }
        return tensor.build();
    }
}
