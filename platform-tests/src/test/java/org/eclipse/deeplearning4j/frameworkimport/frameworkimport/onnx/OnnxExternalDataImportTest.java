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
import org.nd4j.samediff.frameworkimport.onnx.importer.OnnxFrameworkImporter;
import org.nd4j.samediff.frameworkimport.onnx.ir.OnnxIRTensor;

import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import static org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.*;
import static org.junit.jupiter.api.Assertions.*;

/**
 * Weights stored outside the model file (data_location EXTERNAL), which is how large ONNX
 * exports ship. The importer maps the data file instead of copying it onto the Java heap:
 * SmolVLM-Instruct's 6.4 GB decoder data ran an 8 GB heap out of memory while every tensor
 * was held as a heap copy until the import finished.
 */
@Tag(TagNames.ONNX)
public class OnnxExternalDataImportTest {

    private static final String DATA_FILE = "model.onnx_data";
    private static final float[] W1 = {1f, 2f, 3f, 4f, 5f, 6f};
    private static final float[] W2 = {10f, 20f, 30f, 40f, 50f, 60f};
    /** Bytes before w1, so neither tensor starts at offset 0 or on a word boundary. */
    private static final int PADDING = 3;

    @TempDir
    Path tempDir;

    @Test
    public void testExternalTensorsAreMappedNotCopied() throws Exception {
        File model = writeModel(null);

        List<Onnx.TensorProto> weights = new OnnxFrameworkImporter()
                .loadGraph(model.getAbsolutePath()).graphDef().getInitializerList();

        assertEquals(2, weights.size());
        for (Onnx.TensorProto weight : weights) {
            assertEquals(Onnx.TensorProto.DataLocation.DEFAULT, weight.getDataLocation(), weight.getName());
            assertEquals(0, weight.getExternalDataCount(), weight.getName());
            assertTrue(weight.getRawData().asReadOnlyByteBuffer().isDirect(),
                    weight.getName() + " raw_data must map the data file, not copy it onto the heap");
        }
        // w1 has an explicit length; w2 has none, so it runs to the end of the file.
        assertEquals(Nd4j.createFromArray(W1).reshape(2, 3), new OnnxIRTensor(weights.get(0)).toNd4jNDArray());
        assertEquals(Nd4j.createFromArray(W2).reshape(2, 3), new OnnxIRTensor(weights.get(1)).toNd4jNDArray());
    }

    @Test
    public void testImportedGraphComputesWithExternalWeights() throws Exception {
        File model = writeModel(null);
        INDArray x = Nd4j.createFromArray(0f, 1f, 2f, 3f, 4f, 5f).reshape(2, 3);

        SameDiff sd = new OnnxFrameworkImporter().runImport(model.getAbsolutePath(), Map.of(), false, false);
        INDArray out = sd.output(Map.of("x", x), "output").get("output");

        assertEquals(Nd4j.createFromArray(11f, 23f, 35f, 47f, 59f, 71f).reshape(2, 3), out);
    }

    @Test
    public void testExternalDataPastEndOfFileFails() throws Exception {
        File model = writeModel((long) W2.length * Float.BYTES + 1);

        IllegalStateException e = assertThrows(IllegalStateException.class,
                () -> new OnnxFrameworkImporter().loadGraph(model.getAbsolutePath()));
        assertTrue(e.getMessage().contains("'w2'"), e.getMessage());
    }

    /**
     * Writes output = (x + w1) + w2, with both weights in one sibling data file: w1 at
     * {@link #PADDING} with an explicit length, w2 right after it with {@code w2Length}
     * (none when null).
     */
    private File writeModel(Long w2Length) throws Exception {
        ByteBuffer data = ByteBuffer.allocate(PADDING + (W1.length + W2.length) * Float.BYTES)
                .order(ByteOrder.LITTLE_ENDIAN);
        data.position(PADDING);
        for (float v : W1) {
            data.putFloat(v);
        }
        for (float v : W2) {
            data.putFloat(v);
        }
        Files.write(tempDir.resolve(DATA_FILE), data.array());

        long w1Length = (long) W1.length * Float.BYTES;
        Onnx.GraphProto graph = Onnx.GraphProto.newBuilder()
                .setName("external_data_add")
                .addNode(add("add_w1", "x", "w1", "sum"))
                .addNode(add("add_w2", "sum", "w2", "output"))
                .addInitializer(externalFloat("w1", PADDING, w1Length))
                .addInitializer(externalFloat("w2", PADDING + w1Length, w2Length))
                .addInput(makeValueInfo("x", DataType.FLOAT, new long[]{2, 3}))
                .addOutput(makeValueInfo("output", DataType.FLOAT, null))
                .build();
        Onnx.ModelProto model = Onnx.ModelProto.newBuilder()
                .setIrVersion(7)
                .setGraph(graph)
                .addOpsetImport(Onnx.OperatorSetIdProto.newBuilder().setDomain("").setVersion(DEFAULT_OPSET))
                .build();
        File modelFile = tempDir.resolve("model.onnx").toFile();
        Files.write(modelFile.toPath(), model.toByteArray());
        return modelFile;
    }

    private static Onnx.NodeProto add(String name, String a, String b, String output) {
        return Onnx.NodeProto.newBuilder()
                .setOpType("Add").setName(name)
                .addInput(a).addInput(b).addOutput(output)
                .build();
    }

    private static Onnx.TensorProto externalFloat(String name, long offset, Long length) {
        Onnx.TensorProto.Builder tensor = Onnx.TensorProto.newBuilder()
                .setName(name)
                .setDataType(Onnx.TensorProto.DataType.FLOAT.getNumber())
                .addDims(2).addDims(3)
                .setDataLocation(Onnx.TensorProto.DataLocation.EXTERNAL)
                .addExternalData(entry("location", DATA_FILE))
                .addExternalData(entry("offset", Long.toString(offset)));
        if (length != null) {
            tensor.addExternalData(entry("length", Long.toString(length)));
        }
        return tensor.build();
    }

    private static Onnx.StringStringEntryProto entry(String key, String value) {
        return Onnx.StringStringEntryProto.newBuilder().setKey(key).setValue(value).build();
    }
}
