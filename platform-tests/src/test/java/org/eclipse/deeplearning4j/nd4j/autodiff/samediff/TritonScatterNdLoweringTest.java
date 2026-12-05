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
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterNd;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * scatter_nd_update compiled to a Triton section must equal the native op: index row r names the output's leading
 * coordinates, rows apply in order (the last row wins a repeated destination), and a row with a coordinate outside
 * the output is skipped. The lowering it replaced assumed index depth 1, sized its grid by the output (so it never
 * applied updates beyond the output's length, and read indices and updates past their ends when there were fewer),
 * and raced its copy of the input against the scatter.
 *
 * <p>Walks of up to 16 rows are unrolled and longer ones loop ("manyRows", "rowLoop"), so both shapes of the emitted
 * row walk are covered. scatter_nd sums HALF and BFLOAT16 rows in a FLOAT carry and rounds once at the store, as the
 * native kernel does.
 */
class TritonScatterNdLoweringTest {

    @ParameterizedTest
    @ValueSource(strings = {"repeatedRows", "elementRows", "moreUpdatesThanOutput", "oneUpdateIntoMany",
            "manyRows", "unsignedIndices"})
    void scatterNdUpdateMatchesTheNativeContract(String name) {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable());
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        String previousTypes = Nd4j.getEnvironment().tritonIncludeTypes();
        try {
            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonIncludeTypes("SCATTER_ND_UPDATE");
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF}) {
                run(name, type);
            }
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
            Nd4j.getEnvironment().setTritonIncludeTypes(previousTypes);
        }
    }

    private static void run(String name, DataType type) {
        long[] refShape;
        long[][] rows;
        DataType indexType = DataType.INT64;
        switch (name) {
            case "repeatedRows":
                refShape = new long[]{6, 3};
                rows = new long[][]{{1}, {4}, {1}, {0}, {1}};
                break;
            case "elementRows":
                refShape = new long[]{5, 4};
                rows = new long[][]{{0, 1}, {4, 3}, {0, 1}, {9, 0}, {2, 2}, {-1, 2}};
                break;
            case "moreUpdatesThanOutput":
                refShape = new long[]{2, 3};
                rows = new long[][]{{0}, {1}, {0}, {1}, {0}, {1}, {0}};
                break;
            case "oneUpdateIntoMany":
                refShape = new long[]{4096};
                rows = new long[][]{{17}};
                break;
            case "manyRows": {
                refShape = new long[]{8, 2};
                Random random = new Random(3);
                rows = new long[40][1];
                for (long[] row : rows) row[0] = random.nextInt(9);   // 8 is outside the output
                break;
            }
            case "unsignedIndices":
                // UINT8 values of 128 and above are in range only when zero-extended; 255 is outside the output.
                refShape = new long[]{200, 2};
                rows = new long[][]{{150}, {3}, {255}, {150}, {199}, {0}, {128}};
                indexType = DataType.UINT8;
                break;
            default:
                throw new IllegalArgumentException(name);
        }
        int depth = rows[0].length;
        long sliceLength = 1;
        for (int d = depth; d < refShape.length; d++) sliceLength *= refShape[d];
        long[] updatesShape = new long[1 + refShape.length - depth];
        updatesShape[0] = rows.length;
        System.arraycopy(refShape, depth, updatesShape, 1, refShape.length - depth);

        String label = name + " " + type;
        try (SameDiff graph = SameDiff.create()) {
            SDVariable ref = graph.placeHolder("ref", type, refShape);
            SDVariable indices = graph.placeHolder("indices", indexType, rows.length, depth);
            SDVariable updates = graph.placeHolder("updates", type, updatesShape);
            graph.scatterNdUpdate("out", ref, indices, updates);
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);
            INDArray indexArray = Nd4j.createFromArray(rows).castTo(indexType);
            for (int iteration = 0; iteration < 6; iteration++) {
                // Small integers and halves: exact in every type, so the comparison is exact.
                INDArray refArray = Nd4j.linspace(DataType.DOUBLE, 1, lengthOf(refShape), 1)
                        .muli(0.5).reshape(refShape).castTo(type);
                INDArray updateArray = Nd4j.linspace(DataType.DOUBLE, -100 - iteration, lengthOf(updatesShape), 1)
                        .reshape(updatesShape).castTo(type);
                double[] expected = reference(refArray, rows, updateArray, refShape, sliceLength);
                try (INDArray output = graph.output(Map.of("ref", refArray, "indices", indexArray,
                        "updates", updateArray), "out").get("out")) {
                    assertArrayEquals(refShape, output.shape(), label);
                    assertArrayEquals(expected, output.dup('c').data().asDouble(),
                            label + " iteration " + iteration);
                }
            }
            assertTrue(DspPlanAssertions.getSegmentCompiledBackend(graph, 0).contains("Triton"),
                    label + ": native execution must not conceal a failed Triton compilation");
        }
    }

    /**
     * scatter_nd adds every row naming a slice into zeros. Slice 1 receives a large value and then several 1s: each
     * partial sum after the large value falls between two values of the type (HALF spaces them 2 apart from 2048,
     * BFLOAT16 from 256), while the total is exact. Adding in the element type would round every 1 away; the native
     * kernel and the section both sum in FLOAT and round once at the store.
     */
    @ParameterizedTest
    @ValueSource(strings = {"unrolledRows", "rowLoop"})
    void scatterNdSumsInAFloatCarry(String name) {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable());
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        String previousTypes = Nd4j.getEnvironment().tritonIncludeTypes();
        try {
            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonIncludeTypes("SCATTER_ND");
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
                runScatterNd(name, type);
            }
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
            Nd4j.getEnvironment().setTritonIncludeTypes(previousTypes);
        }
    }

    private static void runScatterNd(String name, DataType type) {
        long[] outShape = {3, 2};
        long[][] rows;
        switch (name) {
            case "unrolledRows":
                // 3 is outside the output.
                rows = new long[][]{{1}, {0}, {1}, {3}, {1}, {2}};
                break;
            case "rowLoop":
                // 20 rows (past the unrolled walk); 3 and -1 are outside the output.
                rows = new long[][]{{1}, {0}, {1}, {2}, {3}, {1}, {0}, {2}, {-1}, {1}, {0}, {2}, {3}, {0}, {2},
                        {1}, {0}, {2}, {3}, {0}};
                break;
            default:
                throw new IllegalArgumentException(name);
        }
        double large = type == DataType.BFLOAT16 ? 256 : 2048;
        double[][] values = new double[rows.length][2];
        boolean first = true;
        for (int r = 0; r < rows.length; r++) {
            for (int c = 0; c < 2; c++) {
                if (rows[r][0] == 1) {
                    values[r][c] = first ? large : 1;
                } else {
                    // Small multiples of 0.5: every partial sum is exact in each type.
                    values[r][c] = (r % 7) * 0.5 - 1 + c;
                }
            }
            if (rows[r][0] == 1) first = false;
        }

        double[] expected = new double[(int) lengthOf(outShape)];
        for (int r = 0; r < rows.length; r++) {
            if (rows[r][0] < 0 || rows[r][0] >= outShape[0]) continue;
            for (int c = 0; c < 2; c++) expected[(int) (rows[r][0] * 2 + c)] += values[r][c];
        }

        String label = name + " " + type;
        try (SameDiff graph = SameDiff.create()) {
            SDVariable indices = graph.placeHolder("indices", DataType.INT64, rows.length, 1);
            SDVariable updates = graph.placeHolder("updates", type, rows.length, 2);
            SDVariable shape = graph.constant("shape", Nd4j.createFromArray(outShape));
            ScatterNd op = new ScatterNd();
            op.setSameDiff(graph);
            op.setInstanceId();
            graph.addArgsFor(new SDVariable[]{indices, updates, shape}, op);
            String out = op.outputVariables("out")[0].name();
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);
            INDArray indexArray = Nd4j.createFromArray(rows);
            INDArray updateArray = Nd4j.createFromArray(values).castTo(type);
            for (int iteration = 0; iteration < 6; iteration++) {
                try (INDArray output = graph.output(Map.of("indices", indexArray, "updates", updateArray), out)
                        .get(out)) {
                    assertArrayEquals(outShape, output.shape(), label);
                    assertArrayEquals(expected, output.dup('c').data().asDouble(),
                            label + " iteration " + iteration);
                }
            }
            assertTrue(DspPlanAssertions.getSegmentCompiledBackend(graph, 0).contains("Triton"),
                    label + ": native execution must not conceal a failed Triton compilation");
        }
    }

    /** The native contract: rows in order, the last row wins, rows outside the output skipped. */
    private static double[] reference(INDArray ref, long[][] rows, INDArray updates, long[] refShape,
                                      long sliceLength) {
        double[] out = ref.dup('c').data().asDouble();
        double[] values = updates.dup('c').data().asDouble();
        for (int r = 0; r < rows.length; r++) {
            long slice = 0;
            boolean inRange = true;
            for (int d = 0; d < rows[r].length; d++) {
                inRange &= rows[r][d] >= 0 && rows[r][d] < refShape[d];
                slice = slice * refShape[d] + rows[r][d];
            }
            if (!inRange) continue;
            for (int p = 0; p < sliceLength; p++) {
                out[(int) (slice * sliceLength + p)] = values[(int) (r * sliceLength + p)];
            }
        }
        return out;
    }

    private static long lengthOf(long[] shape) {
        long length = 1;
        for (long dim : shape) length *= dim;
        return length;
    }
}
