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
 * Index contract of Triton-compiled gather / gather_nd (the central index-read MAP,
 * kernelspec::planKernelExprIndexRead, KernelExprEmitter.cpp:903, whose unclamped range test is
 * the zero-fill condition, :1001-1002) against the native CUDA kernels they
 * replace (helpers/cuda/gather.cu, helpers/cuda/gather_nd.cu), per ADR 0128: an
 * index outside [0, dim) of the dimension it addresses gathers zero, and a
 * gather_nd tuple with any coordinate out of range gathers a zero slice.
 * Negative indices are not wrapped (import wraps them before the op runs).
 *
 * <p>Data values start at 1, so a zero in the output can only come from an
 * out-of-range index. INT64 cases carry indices whose low 32 bits alias an
 * in-range index (2^32 + 1 -> 1, -(2^32) + 1 -> 1): narrowing before the range
 * test would gather the aliased row instead of zeros.
 *
 * <p>Data is rank 3 and indices are non-scalar so native gather takes the
 * per-axis sub-array path (not the 1-D linear or scalar-index paths). gather
 * runs with index checking off (B_ARG(0) = false), the mode in which native
 * gather executes out-of-range indices instead of failing the op. Each case
 * runs with FLOAT and HALF data, since the zero a masked lane loads is typed by
 * the data.
 */
class TritonGatherIndexZeroFillTest {

    private static final long[] DATA_SHAPE = {4, 3, 5};
    private static final int GATHER_AXIS = 1;
    private static final int ITERATIONS = 6;

    private static boolean isTritonAvailable() {
        try {
            return Nd4j.getNativeOps().isTritonAvailable();
        } catch (Throwable t) {
            return false;
        }
    }

    static final class ZeroFillCase {
        final String name;
        final boolean gatherNd;
        final DataType dataType;
        final DataType indexType;
        final long[] indexShape;
        final long[] indexValues;

        ZeroFillCase(String name, boolean gatherNd, DataType dataType, DataType indexType, long[] indexShape,
                     long[] indexValues) {
            this.name = name;
            this.gatherNd = gatherNd;
            this.dataType = dataType;
            this.indexType = indexType;
            this.indexShape = indexShape;
            this.indexValues = indexValues;
        }

        @Override
        public String toString() {
            return name + "_" + dataType;
        }
    }

    static Stream<ZeroFillCase> zeroFillCases() {
        final long aliasHigh = (1L << 32) + 1;     // low 32 bits = 1, out of range
        final long aliasLow = -(1L << 32) + 1;     // low 32 bits = 1, out of range
        return Stream.of(DataType.FLOAT, DataType.HALF).flatMap(dataType -> Stream.of(
                new ZeroFillCase("gather_int32", false, dataType, DataType.INT32, new long[]{2, 4},
                        new long[]{-7, -1, 0, 2, 3, Integer.MAX_VALUE, Integer.MIN_VALUE, 1}),
                new ZeroFillCase("gather_int64", false, dataType, DataType.INT64, new long[]{2, 4},
                        new long[]{-7, -1, 0, 2, 3, aliasHigh, aliasLow, Long.MAX_VALUE}),
                // Tuples of depth 2 address dims {4, 3}: (1, 2) is the only fully in-range
                // tuple; the rest have one or both coordinates out of range.
                new ZeroFillCase("gather_nd_int32", true, dataType, DataType.INT32, new long[]{2, 3, 2},
                        new long[]{-1, 1, 4, -3, 2, 3, Integer.MAX_VALUE, 0, Integer.MIN_VALUE, 7, 1, 2}),
                new ZeroFillCase("gather_nd_int64", true, dataType, DataType.INT64, new long[]{2, 3, 2},
                        new long[]{-1, 1, 4, -3, 2, 3, Long.MAX_VALUE, 0, aliasHigh, aliasLow, 1, 2})));
    }

    private static boolean inRange(long index, long dim) {
        return index >= 0 && index < dim;
    }

    /** Every value is distinct, nonzero and exactly representable in HALF. */
    private static float dataValue(long a, long b, long c) {
        return (float) (a * DATA_SHAPE[1] * DATA_SHAPE[2] + b * DATA_SHAPE[2] + c + 1);
    }

    /** out[a, i, c] = data[a, idx[i], c], or 0 when idx[i] is outside [0, D1). */
    private static float[] expectedGather(long[] indexValues) {
        float[] out = new float[(int) (DATA_SHAPE[0] * indexValues.length * DATA_SHAPE[2])];
        int pos = 0;
        for (long a = 0; a < DATA_SHAPE[0]; a++)
            for (long index : indexValues)
                for (long c = 0; c < DATA_SHAPE[2]; c++)
                    out[pos++] = inRange(index, DATA_SHAPE[GATHER_AXIS]) ? dataValue(a, index, c) : 0.0f;
        return out;
    }

    /** out[t, c] = data[idx[t,0], idx[t,1], c], or 0 when either coordinate is out of range. */
    private static float[] expectedGatherNd(long[] indexValues) {
        int tuples = indexValues.length / 2;
        float[] out = new float[(int) (tuples * DATA_SHAPE[2])];
        int pos = 0;
        for (int t = 0; t < tuples; t++) {
            long a = indexValues[2 * t];
            long b = indexValues[2 * t + 1];
            boolean valid = inRange(a, DATA_SHAPE[0]) && inRange(b, DATA_SHAPE[1]);
            for (long c = 0; c < DATA_SHAPE[2]; c++)
                out[pos++] = valid ? dataValue(a, b, c) : 0.0f;
        }
        return out;
    }

    private static long[] expectedShape(ZeroFillCase c) {
        if (c.gatherNd) {
            long[] shape = Arrays.copyOf(c.indexShape, c.indexShape.length);
            shape[shape.length - 1] = DATA_SHAPE[2];
            return shape;
        }
        return new long[]{DATA_SHAPE[0], c.indexShape[0], c.indexShape[1], DATA_SHAPE[2]};
    }

    private static INDArray indexArray(ZeroFillCase c) {
        if (c.indexType == DataType.INT32) {
            int[] values = new int[c.indexValues.length];
            for (int i = 0; i < values.length; i++) values[i] = Math.toIntExact(c.indexValues[i]);
            return Nd4j.createFromArray(values).reshape(c.indexShape);
        }
        return Nd4j.createFromArray(c.indexValues).reshape(c.indexShape);
    }

    private static float[] asFloat(INDArray array) {
        return array.castTo(DataType.FLOAT).data().asFloat();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("zeroFillCases")
    void outOfRangeIndicesGatherZerosLikeNativeCuda(ZeroFillCase c) {
        assumeTrue(isTritonAvailable(), "CUDA backend with Triton JIT unavailable on this build");

        final boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        final String previousTypes = Nd4j.getEnvironment().tritonIncludeTypes();
        final float[] expected = c.gatherNd ? expectedGatherNd(c.indexValues) : expectedGather(c.indexValues);
        final long[] shape = expectedShape(c);

        final long dataLength = DATA_SHAPE[0] * DATA_SHAPE[1] * DATA_SHAPE[2];
        // data[a, b, c] = dataValue(a, b, c).
        try (INDArray data = Nd4j.linspace(1, dataLength, dataLength, c.dataType).reshape(DATA_SHAPE);
             INDArray indices = indexArray(c);
             SameDiff graph = SameDiff.create()) {

            // Native CUDA reference: the eager op runs the helper kernel directly.
            DynamicCustomOp.DynamicCustomOpsBuilder nativeOp = DynamicCustomOp.builder(c.gatherNd ? "gather_nd" : "gather")
                    .addInputs(data, indices);
            if (!c.gatherNd) nativeOp.addIntegerArguments(GATHER_AXIS).addBooleanArguments(false);
            INDArray nativeOut = Nd4j.exec(nativeOp.build())[0];
            assertArrayEquals(shape, nativeOut.shape(), c + ": native output shape");
            assertArrayEquals(expected, asFloat(nativeOut),
                    c + ": native CUDA kernel does not gather zeros for out-of-range indices");

            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonIncludeTypes(c.gatherNd ? "GATHER_ND" : "GATHER");

            SDVariable dataPh = graph.placeHolder("data", c.dataType, DATA_SHAPE);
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
                assertArrayEquals(shape, actual.shape(), c + ": shape at iteration " + iteration);
                assertArrayEquals(expected, asFloat(actual),
                        c + ": Triton gather diverged from the zero-fill native contract at iteration "
                                + iteration + ", actual=" + actual);
                assertArrayEquals(asFloat(nativeOut), asFloat(actual),
                        c + ": Triton and native CUDA gather disagree at iteration " + iteration);
            }
            assertTrue(DspPlanAssertions.getSegmentCompiledBackend(graph, 0).contains("Triton"),
                    c + ": native execution must not conceal a failed Triton gather compilation; segment="
                            + DspPlanAssertions.snapshotSegmentState(graph, 0));
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
            Nd4j.getEnvironment().setTritonIncludeTypes(previousTypes);
        }
    }
}
