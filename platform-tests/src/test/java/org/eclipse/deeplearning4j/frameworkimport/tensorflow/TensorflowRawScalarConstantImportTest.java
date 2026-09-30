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
package org.eclipse.deeplearning4j.frameworkimport.tensorflow;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.samediff.frameworkimport.tensorflow.importer.TensorflowFrameworkImporter;
import org.nd4j.samediff.frameworkimport.tensorflow.ir.TensorflowIRTensor;
import org.nd4j.shade.protobuf.ByteString;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;
import org.tensorflow.framework.TensorProto;
import org.tensorflow.framework.TensorShapeProto;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;
import static org.tensorflow.framework.DataType.DT_FLOAT;
import static org.tensorflow.framework.DataType.DT_INT32;
import static org.tensorflow.framework.DataType.DT_INT64;

/**
 * 0-d TensorFlow tensors stored in tensor_content must import as rank 0, like the typed *_val
 * fields and ONNX raw_data do. TensorflowIRTensor's direct tensor_content loader used to build
 * a [1] vector, so a Const loaded through it disagreed with the same tensor reaching the mapping
 * rules through toArgTensor(), and a Gather on it kept the gathered axis.
 */
@Tag(TagNames.TENSORFLOW)
public class TensorflowRawScalarConstantImportTest {

    @Test
    public void testTensorContentScalarImportsAsRank0() {
        INDArray scalar = new TensorflowIRTensor(int64Content(new long[0], 7L)).toNd4jNDArray();
        assertEquals(0, scalar.rank());
        assertEquals(DataType.INT64, scalar.dataType());
        assertEquals(7L, scalar.getLong(0));

        INDArray vector = new TensorflowIRTensor(int64Content(new long[]{1}, 7L)).toNd4jNDArray();
        assertArrayEquals(new long[]{1}, vector.shape());
        assertEquals(7L, vector.getLong(0));
    }

    @Test
    public void testGatherOnTensorContentScalarIndexDropsAxis() {
        INDArray data = gatherData();
        INDArray out = runGather(new long[0], data);
        assertArrayEquals(new long[]{2, 3}, out.shape());
        assertEquals(data.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.point(1)), out);
    }

    @Test
    public void testGatherOnTensorContentSingleElementIndexKeepsAxis() {
        INDArray data = gatherData();
        INDArray out = runGather(new long[]{1}, data);
        assertArrayEquals(new long[]{2, 3, 1}, out.shape());
        assertEquals(data.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(1, 2)), out);
    }

    /** GatherV2 along axis 2 of a [2,3,4] placeholder, with index 1 held by a tensor_content Const. */
    private static INDArray runGather(long[] indexShape, INDArray data) {
        NodeDef input = NodeDef.newBuilder().setName("data").setOp("Placeholder")
                .putAttr("dtype", AttrValue.newBuilder().setType(DT_FLOAT).build())
                .putAttr("shape", AttrValue.newBuilder().setShape(shape(2, 3, 4)).build())
                .build();
        NodeDef indices = NodeDef.newBuilder().setName("indices").setOp("Const")
                .putAttr("dtype", AttrValue.newBuilder().setType(DT_INT64).build())
                .putAttr("value", AttrValue.newBuilder().setTensor(int64Content(indexShape, 1L)).build())
                .build();
        NodeDef axis = NodeDef.newBuilder().setName("axis").setOp("Const")
                .putAttr("dtype", AttrValue.newBuilder().setType(DT_INT32).build())
                .putAttr("value", AttrValue.newBuilder().setTensor(TensorProto.newBuilder()
                        .setDtype(DT_INT32).setTensorShape(shape()).addIntVal(2)).build())
                .build();
        NodeDef gather = NodeDef.newBuilder().setName("gather").setOp("GatherV2")
                .addInput("data").addInput("indices").addInput("axis")
                .putAttr("Tparams", AttrValue.newBuilder().setType(DT_FLOAT).build())
                .putAttr("Tindices", AttrValue.newBuilder().setType(DT_INT64).build())
                .putAttr("Taxis", AttrValue.newBuilder().setType(DT_INT32).build())
                .build();
        GraphDef graph = GraphDef.newBuilder().addNode(input).addNode(indices).addNode(axis).addNode(gather).build();

        SameDiff sd = new TensorflowFrameworkImporter().importFromGraph(graph, Map.of("data", data));
        return sd.output(Map.of("data", data), "gather").get("gather");
    }

    private static INDArray gatherData() {
        float[] values = new float[24];
        for (int i = 0; i < values.length; i++) {
            values[i] = i;
        }
        return Nd4j.createFromArray(values).reshape(2, 3, 4);
    }

    private static TensorShapeProto shape(long... dims) {
        TensorShapeProto.Builder shape = TensorShapeProto.newBuilder();
        for (long dim : dims) {
            shape.addDim(TensorShapeProto.Dim.newBuilder().setSize(dim));
        }
        return shape.build();
    }

    private static TensorProto int64Content(long[] dims, long... values) {
        ByteBuffer bytes = ByteBuffer.allocate(values.length * Long.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (long value : values) {
            bytes.putLong(value);
        }
        return TensorProto.newBuilder()
                .setDtype(DT_INT64)
                .setTensorShape(shape(dims))
                .setTensorContent(ByteString.copyFrom(bytes.array()))
                .build();
    }
}
