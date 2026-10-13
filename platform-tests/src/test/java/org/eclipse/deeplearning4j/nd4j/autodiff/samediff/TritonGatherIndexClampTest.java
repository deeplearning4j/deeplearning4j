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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.shape.Gather;
import org.nd4j.linalg.api.ops.impl.shape.GatherNd;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Index contract of the Triton GATHER / GATHER_ND sections
 * (TritonIRBuilder::emitGatherSection) against the native CUDA kernels they
 * replace (helpers/cuda/gather.cu gatherCuda, helpers/cuda/gather_nd.cu
 * gatherNDCuda): every index is clamped to [0, dim - 1] of the dimension it
 * addresses. Negative indices are not wrapped and nothing is zero-filled.
 *
 * <p>INT64 cases carry indices whose low 32 bits alias an in-range index
 * (2^32 + 1 -> 1, -(2^32) + 1 -> 1): narrowing before the clamp would gather
 * the aliased row instead of the clamped one.
 *
 * <p>Data is rank 3 and indices are non-scalar so native gather takes the
 * per-axis clamping gatherCuda path (not the 1-D linear or scalar-index paths).
 * gather runs with index checking off (B_ARG(0) = false), the mode in which
 * native gather executes out-of-range indices instead of failing the op.
 */
class TritonGatherIndexClampTest {

    private static final long[] DATA_SHAPE = {4, 3, 5};
    private static final int GATHER_AXIS = 1;
    private static final int ITERATIONS = 6;

    private static boolean isTritonAvailable() {
        try {
            return Nd4j.backends().isCudaAvailable() && Nd4j.getNativeOps().isTritonAvailable();
        } catch (Throwable t) {
            return false;
        }
    }

    static final class ClampCase {
        final String name;
        final boolean gatherNd;
        final DataType indexType;
        final long[] indexShape;
        final long[] indexValues;

        ClampCase(String name, boolean gatherNd, DataType indexType, long[] indexShape, long[] indexValues) {
            this.name = name;
            this.gatherNd = gatherNd;
            this.indexType = indexType;
            this.indexShape = indexShape;
            this.indexValues = indexValues;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    static Stream<ClampCase> clampCases() {
        final long aliasHigh = (1L << 32) + 1;     // low 32 bits = 1, clamps to dim - 1
        final long aliasLow = -(1L << 32) + 1;     // low 32 bits = 1, clamps to 0
        return Stream.of(
                new ClampCase("gather_int32", false, DataType.INT32, new long[]{2, 4},
                        new long[]{-7, -1, 0, 2, 3, Integer.MAX_VALUE, Integer.MIN_VALUE, 1}),
                new ClampCase("gather_int64", false, DataType.INT64, new long[]{2, 4},
                        new long[]{-7, -1, 0, 2, 3, aliasHigh, aliasLow, Long.MAX_VALUE}),
                // Tuples of depth 2 address dims {4, 3}; each coordinate clamps independently.
                new ClampCase("gather_nd_int32", true, DataType.INT32, new long[]{2, 3, 2},
                        new long[]{-1, 1, 4, -3, 2, 3, Integer.MAX_VALUE, 0, Integer.MIN_VALUE, 7, 1, 2}),
                new ClampCase("gather_nd_int64", true, DataType.INT64, new long[]{2, 3, 2},
                        new long[]{-1, 1, 4, -3, 2, 3, Long.MAX_VALUE, 0, aliasHigh, aliasLow, 1, 2}));
    }

    private static long clamp(long index, long dim) {
        return index < 0 ? 0 : (index >= dim ? dim - 1 : index);
    }

    private static float dataValue(long a, long b, long c) {
        return (float) (a * DATA_SHAPE[1] * DATA_SHAPE[2] + b * DATA_SHAPE[2] + c);
    }

    /** out[a, i, c] = data[a, clamp(idx[i], D1), c] over the flattened index positions i. */
    private static float[] expectedGather(long[] indexValues) {
        float[] out = new float[(int) (DATA_SHAPE[0] * indexValues.length * DATA_SHAPE[2])];
        int pos = 0;
        for (long a = 0; a < DATA_SHAPE[0]; a++)
            for (long index : indexValues)
                for (long c = 0; c < DATA_SHAPE[2]; c++)
                    out[pos++] = dataValue(a, clamp(index, DATA_SHAPE[GATHER_AXIS]), c);
        return out;
    }

    /** out[t, c] = data[clamp(idx[t,0], D0), clamp(idx[t,1], D1), c] for each depth-2 tuple t. */
    private static float[] expectedGatherNd(long[] indexValues) {
        int tuples = indexValues.length / 2;
        float[] out = new float[(int) (tuples * DATA_SHAPE[2])];
        int pos = 0;
        for (int t = 0; t < tuples; t++) {
            long a = clamp(indexValues[2 * t], DATA_SHAPE[0]);
            long b = clamp(indexValues[2 * t + 1], DATA_SHAPE[1]);
            for (long c = 0; c < DATA_SHAPE[2]; c++)
                out[pos++] = dataValue(a, b, c);
        }
        return out;
    }

    private static long[] expectedShape(ClampCase c) {
        if (c.gatherNd) {
            long[] shape = Arrays.copyOf(c.indexShape, c.indexShape.length);
            shape[shape.length - 1] = DATA_SHAPE[2];
            return shape;
        }
        return new long[]{DATA_SHAPE[0], c.indexShape[0], c.indexShape[1], DATA_SHAPE[2]};
    }

    private static INDArray indexArray(ClampCase c) {
        if (c.indexType == DataType.INT32) {
            int[] values = new int[c.indexValues.length];
            for (int i = 0; i < values.length; i++) values[i] = Math.toIntExact(c.indexValues[i]);
            return Nd4j.createFromArray(values).reshape(c.indexShape);
        }
        return Nd4j.createFromArray(c.indexValues).reshape(c.indexShape);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("clampCases")
    void outOfRangeIndicesClampLikeNativeCuda(ClampCase c) {
        assumeTrue(isTritonAvailable(), "CUDA backend with Triton JIT unavailable on this build");

        final boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        final String previousTypes = Nd4j.getEnvironment().tritonIncludeTypes();
        final float[] expected = c.gatherNd ? expectedGatherNd(c.indexValues) : expectedGather(c.indexValues);
        final long[] shape = expectedShape(c);

        final long dataLength = DATA_SHAPE[0] * DATA_SHAPE[1] * DATA_SHAPE[2];
        // data[a, b, c] = dataValue(a, b, c): every element is distinct and exactly representable.
        try (INDArray data = Nd4j.linspace(0, dataLength - 1, dataLength, DataType.FLOAT).reshape(DATA_SHAPE);
             INDArray indices = indexArray(c);
             SameDiff graph = SameDiff.create()) {

            // Native CUDA reference: the eager op runs the helper kernel directly.
            DynamicCustomOp.DynamicCustomOpsBuilder nativeOp = DynamicCustomOp.builder(c.gatherNd ? "gather_nd" : "gather")
                    .addInputs(data, indices);
            if (!c.gatherNd) nativeOp.addIntegerArguments(GATHER_AXIS).addBooleanArguments(false);
            INDArray nativeOut = Nd4j.exec(nativeOp.build())[0];
            assertArrayEquals(shape, nativeOut.shape(), c.name + ": native output shape");
            assertArrayEquals(expected, nativeOut.data().asFloat(), 0.0f,
                    c.name + ": native CUDA kernel does not clamp to [0, dim - 1]");

            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonIncludeTypes(c.gatherNd ? "GATHER_ND" : "GATHER");

            SDVariable dataPh = graph.placeHolder("data", DataType.FLOAT, DATA_SHAPE);
            SDVariable indicesPh = graph.placeHolder("indices", c.indexType, c.indexShape);
            SDVariable out;
            if (c.gatherNd) {
                out = new GatherNd(graph, dataPh, indicesPh).outputVariable();
            } else {
                Gather gather = new Gather(graph, dataPh, indicesPh, GATHER_AXIS, false);
                gather.addBArgument(false);
                out = gather.outputVariable();
            }
            graph.setOutputs(out.name());
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);

            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("data", data);
            placeholders.put("indices", indices);
            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray actual = graph.output(placeholders, out.name()).get(out.name());
                assertArrayEquals(shape, actual.shape(), c.name + ": shape at iteration " + iteration);
                assertArrayEquals(expected, actual.data().asFloat(), 0.0f,
                        c.name + ": Triton gather diverged from the clamped native contract at iteration "
                                + iteration + ", actual=" + actual);
                assertArrayEquals(nativeOut.data().asFloat(), actual.data().asFloat(), 0.0f,
                        c.name + ": Triton and native CUDA gather disagree at iteration " + iteration);
            }
            assertTrue(DspPlanAssertions.getSegmentCompiledBackend(graph, 0).contains("Triton"),
                    c.name + ": native execution must not conceal a failed Triton gather compilation; segment="
                            + DspPlanAssertions.snapshotSegmentState(graph, 0));
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
            Nd4j.getEnvironment().setTritonIncludeTypes(previousTypes);
        }
    }
}
