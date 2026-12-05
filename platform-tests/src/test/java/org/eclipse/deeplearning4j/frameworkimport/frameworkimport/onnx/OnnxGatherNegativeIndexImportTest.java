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

import static org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.*;
import static org.junit.jupiter.api.Assertions.*;

/**
 * ONNX Gather, GatherElements and GatherND accept negative indices: index i addresses
 * i + dim (valid range [-dim, dim-1]). The native kernels zero-fill out-of-range indices (ADR
 * 0128) and never wrap negatives, so the ONNX import must wrap them. GatherND with more than one
 * coordinate per index tuple must also linearise the tuple in row-major (C) order.
 *
 * Every expected value is hand-computed from the ONNX operator spec; ONNX Runtime is run on the
 * same model as an independent check of that expectation. Data and indices are graph inputs, so
 * the import cannot fold them and has to handle the indices at runtime.
 */
@Tag(TagNames.ONNX)
public class OnnxGatherNegativeIndexImportTest {

    @TempDir
    Path tempDir;

    // ---------------------------------------------------------------- Gather

    /** data[i][j] = 4i + j, shape [3,4]; indices [-1, 0, -3] on axis 0 select rows 2, 0, 0. */
    @Test
    public void testGatherAxis0NegativeIndices() throws Exception {
        INDArray indices = Nd4j.createFromArray(-1L, 0L, -3L);
        INDArray expected = Nd4j.createFromArray(new float[][]{
                {8, 9, 10, 11},
                {0, 1, 2, 3},
                {0, 1, 2, 3}});

        assertImport(gatherModel(0, DataType.INT64), iota(3, 4), indices, expected);
    }

    /**
     * data[i][j] = 4i + j, shape [3,4]; INT32 indices [[-1, 1], [0, -4]] on axis 1 wrap to
     * [[3, 1], [0, 0]]: out[i][a][b] = data[i][wrapped[a][b]], shape [3,2,2].
     */
    @Test
    public void testGatherAxis1NegativeInt32Indices() throws Exception {
        INDArray indices = Nd4j.createFromArray(new int[][]{{-1, 1}, {0, -4}});
        assertImport(gatherModel(1, DataType.INT32), iota(3, 4), indices, gatherAxis1Expected());
    }

    /** axis = -1 on rank 2 is axis 1: same selection as the axis-1 case. */
    @Test
    public void testGatherNegativeAxisNegativeIndices() throws Exception {
        INDArray indices = Nd4j.createFromArray(new long[][]{{-1L, 1L}, {0L, -4L}});
        assertImport(gatherModel(-1, DataType.INT64), iota(3, 4), indices, gatherAxis1Expected());
    }

    private static INDArray gatherAxis1Expected() {
        return Nd4j.createFromArray(new float[][][]{
                {{3, 1}, {0, 0}},
                {{7, 5}, {4, 4}},
                {{11, 9}, {8, 8}}});
    }

    // -------------------------------------------------------- GatherElements

    /**
     * ONNX spec example (axis 1): data [[1,2],[3,4]], indices [[0,0],[1,0]] -> [[1,1],[4,3]].
     * Here the indices are written negatively: [[-2,0],[-1,-2]] wraps (dim 2) to [[0,0],[1,0]].
     */
    @Test
    public void testGatherElementsAxis1NegativeIndices() throws Exception {
        INDArray data = Nd4j.createFromArray(new float[][]{{1, 2}, {3, 4}});
        INDArray indices = Nd4j.createFromArray(new long[][]{{-2L, 0L}, {-1L, -2L}});
        INDArray expected = Nd4j.createFromArray(new float[][]{{1, 1}, {4, 3}});

        assertImport(gatherElementsModel(1, new long[]{2, 2}, new long[]{2, 2}), data, indices, expected);
    }

    /**
     * ONNX spec example (axis 0): data [[1,2,3],[4,5,6],[7,8,9]], indices [[1,2,0],[2,0,0]]
     * -> [[4,8,3],[7,2,3]]. Indices written negatively: [[-2,-1,0],[-1,0,-3]] wraps (dim 3)
     * to [[1,2,0],[2,0,0]].
     */
    @Test
    public void testGatherElementsAxis0NegativeIndices() throws Exception {
        INDArray data = Nd4j.createFromArray(new float[][]{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}});
        INDArray indices = Nd4j.createFromArray(new long[][]{{-2L, -1L, 0L}, {-1L, 0L, -3L}});
        INDArray expected = Nd4j.createFromArray(new float[][]{{4, 8, 3}, {7, 2, 3}});

        assertImport(gatherElementsModel(0, new long[]{3, 3}, new long[]{2, 3}), data, indices, expected);
    }

    /**
     * Rank 3 with a negative axis and indices smaller than data on a non-gathered dim.
     * data[i][j][k] = 12i + 4j + k, shape [2,3,4]; axis -1 (= 2); indices shape [2,2,2]
     * [[[-1,0],[1,-2]],[[3,-4],[2,-3]]] wrap (dim 4) to [[[3,0],[1,2]],[[3,0],[2,1]]];
     * out[i][j][k] = data[i][j][wrapped[i][j][k]].
     */
    @Test
    public void testGatherElementsRank3NegativeAxisNegativeIndices() throws Exception {
        INDArray indices = Nd4j.createFromArray(new long[][][]{
                {{-1L, 0L}, {1L, -2L}},
                {{3L, -4L}, {2L, -3L}}});
        INDArray expected = Nd4j.createFromArray(new float[][][]{
                {{3, 0}, {5, 6}},
                {{15, 12}, {18, 17}}});

        assertImport(gatherElementsModel(-1, new long[]{2, 3, 4}, new long[]{2, 2, 2}),
                iota(2, 3, 4), indices, expected);
    }

    // -------------------------------------------------------------- GatherND

    /**
     * Q = 2 on data[i][j][k] = 20i + 5j + k, shape [3,4,5]; indices [[1,2],[2,3],[0,-1]]
     * (the -1 wraps against dim 1 = 4 to 3) select rows data[1][2], data[2][3], data[0][3].
     * Row-major linear offsets into the flattened [12,5] data are 1*4+2=6, 2*4+3=11, 0*4+3=3.
     */
    @Test
    public void testGatherNdMultiCoordinateRowMajor() throws Exception {
        INDArray indices = Nd4j.createFromArray(new long[][]{{1L, 2L}, {2L, 3L}, {0L, -1L}});
        INDArray expected = Nd4j.createFromArray(new float[][]{
                {30, 31, 32, 33, 34},
                {55, 56, 57, 58, 59},
                {15, 16, 17, 18, 19}});

        assertImport(gatherNdModel(0, new long[]{3, 4, 5}, new long[]{3, 2}), iota(3, 4, 5), indices, expected);
    }

    /** Q = 1: data [[0,1],[2,3],[4,5]], indices [[-1],[0]] -> rows 2 and 0. */
    @Test
    public void testGatherNdSingleCoordinateNegativeIndices() throws Exception {
        INDArray indices = Nd4j.createFromArray(new long[][]{{-1L}, {0L}});
        INDArray expected = Nd4j.createFromArray(new float[][]{{4, 5}, {0, 1}});

        assertImport(gatherNdModel(0, new long[]{3, 2}, new long[]{2, 1}), iota(3, 2), indices, expected);
    }

    /**
     * Q = rank: every index tuple addresses a single element. data [[0,1],[2,3]],
     * indices [[-1,-2],[0,1]] wrap to [[1,0],[0,1]] -> [2, 1].
     */
    @Test
    public void testGatherNdFullCoordinateNegativeIndices() throws Exception {
        INDArray indices = Nd4j.createFromArray(new long[][]{{-1L, -2L}, {0L, 1L}});
        INDArray expected = Nd4j.createFromArray(2f, 1f);

        assertImport(gatherNdModel(0, new long[]{2, 2}, new long[]{2, 2}), iota(2, 2), indices, expected);
    }

    /**
     * ONNX spec example with batch_dims = 1: data [[[0,1],[2,3]],[[4,5],[6,7]]], indices [[1],[0]]
     * -> [[2,3],[4,5]]. Indices written negatively: [[-1],[0]] (dim 2) select the same rows.
     */
    @Test
    public void testGatherNdBatchDimsNegativeIndices() throws Exception {
        INDArray indices = Nd4j.createFromArray(new long[][]{{-1L}, {0L}});
        INDArray expected = Nd4j.createFromArray(new float[][]{{2, 3}, {4, 5}});

        assertImport(gatherNdModel(1, new long[]{2, 2, 2}, new long[]{2, 1}), iota(2, 2, 2), indices, expected);
    }

    // ---------------------------------------------------------------- models

    private static Onnx.ModelProto gatherModel(int axis, DataType indexType) {
        Onnx.NodeProto gather = Onnx.NodeProto.newBuilder()
                .setOpType("Gather").setName("gather")
                .addInput("data").addInput("indices").addOutput("output")
                .addAttribute(intAttr("axis", axis))
                .build();
        Onnx.GraphProto graph = Onnx.GraphProto.newBuilder()
                .setName("gather_negative_indices")
                .addNode(gather)
                .addInput(makeValueInfo("data", DataType.FLOAT, new long[]{3, 4}))
                .addInput(makeValueInfo("indices", indexType, null))
                .addOutput(makeValueInfo("output", DataType.FLOAT, null))
                .build();
        return model(graph);
    }

    private static Onnx.ModelProto gatherElementsModel(int axis, long[] dataShape, long[] indicesShape) {
        Onnx.NodeProto gather = Onnx.NodeProto.newBuilder()
                .setOpType("GatherElements").setName("gather_elements")
                .addInput("data").addInput("indices").addOutput("output")
                .addAttribute(intAttr("axis", axis))
                .build();
        Onnx.GraphProto graph = Onnx.GraphProto.newBuilder()
                .setName("gather_elements_negative_indices")
                .addNode(gather)
                .addInput(makeValueInfo("data", DataType.FLOAT, dataShape))
                .addInput(makeValueInfo("indices", DataType.INT64, indicesShape))
                .addOutput(makeValueInfo("output", DataType.FLOAT, null))
                .build();
        return model(graph);
    }

    private static Onnx.ModelProto gatherNdModel(int batchDims, long[] dataShape, long[] indicesShape) {
        Onnx.NodeProto gather = Onnx.NodeProto.newBuilder()
                .setOpType("GatherND").setName("gather_nd")
                .addInput("data").addInput("indices").addOutput("output")
                .addAttribute(intAttr("batch_dims", batchDims))
                .build();
        Onnx.GraphProto graph = Onnx.GraphProto.newBuilder()
                .setName("gather_nd_negative_indices")
                .addNode(gather)
                .addInput(makeValueInfo("data", DataType.FLOAT, dataShape))
                .addInput(makeValueInfo("indices", DataType.INT64, indicesShape))
                .addOutput(makeValueInfo("output", DataType.FLOAT, null))
                .build();
        return model(graph);
    }

    private static Onnx.ModelProto model(Onnx.GraphProto graph) {
        return Onnx.ModelProto.newBuilder()
                .setIrVersion(7)
                .setGraph(graph)
                .addOpsetImport(Onnx.OperatorSetIdProto.newBuilder().setDomain("").setVersion(DEFAULT_OPSET))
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

    /**
     * Imports the model, runs it on (data, indices) and asserts the SameDiff output equals the
     * hand-computed {@code expected}; then asserts ONNX Runtime agrees with that expectation.
     */
    private void assertImport(Onnx.ModelProto model, INDArray data, INDArray indices, INDArray expected)
            throws Exception {
        Map<String, INDArray> inputs = Map.of("data", data, "indices", indices);
        File modelFile = Files.createTempFile(tempDir, "gather", ".onnx").toFile();
        Files.write(modelFile.toPath(), model.toByteArray());
        Nd4j.getExecutioner().commit();

        SameDiff sd = new OnnxFrameworkImporter().runImport(modelFile.getAbsolutePath(), inputs, false, false);
        INDArray actual = sd.output(inputs, "output").get("output");
        assertArrayEquals(expected.shape(), actual.shape(), "imported output shape");
        assertEquals(expected, actual.castTo(expected.dataType()), "imported output values");

        INDArray reference;
        try (OnnxRuntimeRunner runner = OnnxRuntimeRunner.builder()
                .modelUri(modelFile.getAbsolutePath())
                .build()) {
            reference = runner.exec(inputs).get("output");
        }
        assertArrayEquals(expected.shape(), reference.shape(), "ONNX Runtime output shape");
        assertEquals(expected, reference.castTo(expected.dataType()), "ONNX Runtime output values");
    }
}
