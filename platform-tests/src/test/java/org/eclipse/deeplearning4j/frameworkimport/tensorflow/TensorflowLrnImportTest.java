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
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.samediff.frameworkimport.tensorflow.importer.TensorflowFrameworkImporter;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;
import org.tensorflow.framework.TensorShapeProto;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;
import static org.tensorflow.framework.DataType.DT_FLOAT;

/**
 * TensorFlow LRN import is attribute-for-attribute: the native lrn op normalises the last (NHWC channel) axis over the
 * symmetric window [d - depth_radius, d + depth_radius] with alpha as given (NOT divided by the window size):
 * sqr_sum[a, b, c, d] = sum(input[a, b, c, d - r : d + r + 1]^2), output = input / (bias + alpha * sqr_sum)^beta.
 * The ONNX LRN work (channel axis 1, alpha / size, asymmetric even windows) must leave this path unchanged: exactly one
 * INT arg (depth_radius), alpha undivided, no permutes.
 */
@Tag(TagNames.TENSORFLOW)
public class TensorflowLrnImportTest {

    private static final float ALPHA = 0.4f;
    private static final float BETA = 0.65f;
    private static final float BIAS = 1.3f;
    private static final double TOLERANCE = 2e-5;

    @ParameterizedTest(name = "depth_radius {0}")
    @ValueSource(ints = {0, 1, 2, 6})
    public void testLrnMatchesTensorflowSemantics(int depthRadius) {
        INDArray input = patterned(0.3, 2.2, 2, 3, 3, 5);
        GraphDef graph = lrnGraph(input.shape(), depthRadius);

        SameDiff sd = new TensorflowFrameworkImporter().importFromGraph(graph, Map.of("input", input));

        List<DynamicCustomOp> lrnOps = new ArrayList<>();
        for (SameDiffOp op : sd.getOps().values()) {
            DifferentialFunction function = op.getOp();
            if (function instanceof DynamicCustomOp && "lrn".equals(function.opName())) {
                lrnOps.add((DynamicCustomOp) function);
            }
            assertNotEquals("permute", function.opName(), "TF LRN import must not permute");
        }
        assertEquals(1, lrnOps.size(), "exactly one lrn op");
        DynamicCustomOp lrn = lrnOps.get(0);
        assertArrayEquals(new long[]{depthRadius}, lrn.iArgs(), "one INT arg: depth_radius");
        double[] tArgs = lrn.tArgs();
        assertEquals(3, tArgs.length);
        assertEquals(BIAS, tArgs[0], 1e-6, "bias");
        assertEquals(ALPHA, tArgs[1], 1e-6, "alpha (not divided by the window size)");
        assertEquals(BETA, tArgs[2], 1e-6, "beta");

        INDArray actual = sd.output(Map.of("input", input), "lrn").get("lrn");
        assertClose(referenceLrn(input, depthRadius), actual, "depth_radius " + depthRadius);
    }

    private static GraphDef lrnGraph(long[] shape, int depthRadius) {
        TensorShapeProto.Builder shapeProto = TensorShapeProto.newBuilder();
        for (long dim : shape) {
            shapeProto.addDim(TensorShapeProto.Dim.newBuilder().setSize(dim));
        }
        NodeDef input = NodeDef.newBuilder().setName("input").setOp("Placeholder")
                .putAttr("dtype", AttrValue.newBuilder().setType(DT_FLOAT).build())
                .putAttr("shape", AttrValue.newBuilder().setShape(shapeProto).build())
                .build();
        NodeDef lrn = NodeDef.newBuilder().setName("lrn").setOp("LRN")
                .addInput("input")
                .putAttr("T", AttrValue.newBuilder().setType(DT_FLOAT).build())
                .putAttr("depth_radius", AttrValue.newBuilder().setI(depthRadius).build())
                .putAttr("bias", AttrValue.newBuilder().setF(BIAS).build())
                .putAttr("alpha", AttrValue.newBuilder().setF(ALPHA).build())
                .putAttr("beta", AttrValue.newBuilder().setF(BETA).build())
                .build();
        return GraphDef.newBuilder().addNode(input).addNode(lrn).build();
    }

    /** tf.nn.local_response_normalization over the last axis, in double precision. */
    private static INDArray referenceLrn(INDArray input, int depthRadius) {
        long[] shape = input.shape();
        int channels = (int) shape[shape.length - 1];
        int rows = (int) (input.length() / channels);
        INDArray flat = input.castTo(DataType.DOUBLE).reshape('c', rows, channels);
        INDArray out = Nd4j.create(DataType.FLOAT, rows, channels);
        for (int row = 0; row < rows; row++) {
            for (int d = 0; d < channels; d++) {
                double sqrSum = 0.0;
                for (int k = Math.max(0, d - depthRadius); k <= Math.min(channels - 1, d + depthRadius); k++) {
                    double v = flat.getDouble(row, k);
                    sqrSum += v * v;
                }
                out.putScalar(new long[]{row, d},
                        flat.getDouble(row, d) / Math.pow((double) BIAS + (double) ALPHA * sqrSum, BETA));
            }
        }
        return out.reshape('c', shape);
    }

    private static void assertClose(INDArray expected, INDArray actual, String what) {
        assertNotNull(actual, what + " missing");
        assertArrayEquals(expected.shape(), actual.shape(), what + " shape");
        INDArray actualFloat = actual.castTo(DataType.FLOAT);
        List<String> mismatches = new ArrayList<>();
        for (long i = 0; i < expected.length(); i++) {
            double e = expected.getDouble(i);
            double a = actualFloat.getDouble(i);
            if (!(Math.abs(e - a) <= TOLERANCE)) {
                mismatches.add("[" + i + "] expected " + e + " got " + a);
            }
        }
        assertTrue(mismatches.isEmpty(), what + " values differ: " + mismatches);
    }

    /** Deterministic sign-mixed float tensor: scale * sin(0.61 i + phase) in row-major order. */
    private static INDArray patterned(double phase, double scale, long... shape) {
        long length = 1;
        for (long dim : shape) {
            length *= dim;
        }
        float[] values = new float[(int) length];
        for (int i = 0; i < values.length; i++) {
            values[i] = (float) (scale * Math.sin(0.61 * i + phase));
        }
        return Nd4j.createFromArray(values).reshape(shape);
    }
}
