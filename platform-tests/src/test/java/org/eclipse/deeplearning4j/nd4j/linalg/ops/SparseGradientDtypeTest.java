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
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.sparse.BsrSpmmBp;
import org.nd4j.linalg.api.ops.impl.sparse.CsrDiagMmBp;
import org.nd4j.linalg.api.ops.impl.sparse.CsrEdgeGatherBp;
import org.nd4j.linalg.api.ops.impl.sparse.CsrRowSoftmaxBp;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSegmentMaxBp;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSpmmBp;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSpmvBp;
import org.nd4j.linalg.api.ops.impl.sparse.CsrToDenseBp;
import org.nd4j.linalg.api.ops.impl.sparse.SddmmBp;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * Dtypes of the sparse backward ops. Every sparse helper runs one call in ONE value type and ONE index type, picked
 * from one value array and one index array, and reinterprets every other array of the call as those types (bufferAsT
 * does not convert), while the ops admit each value and index input in its own type. The ops now hand their helpers
 * one value type (the floating join of the value inputs and gradients) and one index type (INT32 when every index
 * array is INT32, otherwise INT64), converting only the arrays that differ (native sparse_operand_stage.h).
 * <ul>
 *   <li>Mixed value types: csr_row_softmax_bp (HALF alpha, FLOAT gradOut), csr_spmv_bp (HALF values, FLOAT x and
 *   gradY) and csr_diag_mm_bp (HALF, FLOAT and DOUBLE operands, rejected before the fix) give the exact gradients, each
 *   in its operand's type. Before the fix the FLOAT arrays were read as HALF.</li>
 *   <li>Mixed index types: csr_segment_max_bp and csr_to_dense_bp with INT32 column indices and INT64 row pointers
 *   (csr_to_dense_bp rejected the pair before the fix; csr_segment_max_bp read the INT64 row pointers as INT32).</li>
 *   <li>Integer values: csr_spmv_bp with INT32 values gives a FLOAT gradient (it had the INT32 type, which the
 *   floating-only output rejected).</li>
 *   <li>Accumulation: csr_edge_gather_bp scatter-adds 4096 HALF ones into one row and gives 4096 (a HALF accumulator
 *   stops at 2048).</li>
 *   <li>{@link #anyInputGradientsJavaMatchesNative}: for csr_spmv_bp, csr_spmm_bp, sddmm_bp and bsr_spmm_bp, whose
 *   inputs are admitted in any type, calculateOutputDataTypes equals the native shape function's dtypes for every
 *   triple of value operand types.</li>
 * </ul>
 * Run under -Dbackend.artifactId=nd4j-native and nd4j-cuda-12.9.
 */
@NativeTag
public class SparseGradientDtypeTest extends BaseNd4jTestWithBackends {

    private static final DataType[] SWEEP = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16,
            DataType.INT64, DataType.INT32, DataType.INT8, DataType.UINT8, DataType.BOOL};

    // A = [[1, 0, 2], [0, 3, 0]] in CSR: values [1, 2, 3], column indices [0, 2, 1], row pointers [0, 2, 3].
    private static INDArray values(DataType type) {
        return Nd4j.createFromArray(1.0, 2.0, 3.0).castTo(type);
    }

    private static INDArray colIdx(DataType type) {
        return Nd4j.createFromArray(0L, 2L, 1L).castTo(type);
    }

    private static INDArray rowPtr(DataType type) {
        return Nd4j.createFromArray(0L, 2L, 3L).castTo(type);
    }

    private static void expect(String context, INDArray actual, DataType expectedType, INDArray expected, double eps,
                               List<String> failures) {
        if (actual.dataType() != expectedType) {
            failures.add(context + ": type " + actual.dataType() + ", expected " + expectedType);
            return;
        }
        INDArray want = expected.castTo(DataType.DOUBLE).reshape(actual.shape());
        if (!actual.castTo(DataType.DOUBLE).equalsWithEps(want, eps))
            failures.add(context + ": " + actual + ", expected " + want);
    }

    private static INDArray[] run(String context, DynamicCustomOp op, List<String> failures) {
        try {
            return Nd4j.exec(op);
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + e.getMessage());
            return null;
        }
    }

    private static void assertNoFailures(List<String> failures) {
        if (!failures.isEmpty())
            fail(failures.size() + " failure(s):\n" + String.join("\n", failures));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void rowSoftmaxBpMixedValueTypes(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        INDArray alpha = Nd4j.createFromArray(0.25, 0.75, 1.0).castTo(DataType.HALF);
        INDArray gradOut = Nd4j.createFromArray(0.5, -1.25, 2.0).castTo(DataType.FLOAT);
        // Row 0: dot = 0.25 * 0.5 + 0.75 * -1.25 = -0.8125; row 1: dot = 2. dValues = alpha * (gradOut - dot).
        INDArray expected = Nd4j.createFromArray(0.328125, -0.328125, 0.0);
        INDArray[] out = run("csr_row_softmax_bp", new CsrRowSoftmaxBp(alpha, rowPtr(DataType.INT32), gradOut, 2),
                failures);
        if (out != null)
            expect("csr_row_softmax_bp HALF alpha, FLOAT gradOut", out[0], DataType.HALF, expected, 1e-3, failures);
        assertNoFailures(failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void segmentMaxBpMixedIndexTypes(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        INDArray x = Nd4j.createFromArray(new double[][]{{1, 5}, {4, 2}, {3, 0}}).castTo(DataType.FLOAT);
        INDArray gradOut = Nd4j.createFromArray(new double[][]{{1, 2}, {3, 4}}).castTo(DataType.HALF);
        // Row 0 holds nodes 0 and 2: feature 0's max is node 2 (3 > 1), feature 1's is node 0 (5 > 0). Row 1 holds node 1.
        INDArray expected = Nd4j.createFromArray(new double[][]{{0, 2}, {3, 4}, {1, 0}});
        INDArray[] out = run("csr_segment_max_bp",
                new CsrSegmentMaxBp(colIdx(DataType.INT32), rowPtr(DataType.INT64), x, gradOut, 2), failures);
        if (out != null)
            expect("csr_segment_max_bp INT32 colIdx, INT64 rowPtr, HALF gradOut", out[0], DataType.FLOAT, expected, 0.0,
                    failures);
        assertNoFailures(failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void spmvBpMixedAndIntegerValues(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        INDArray x = Nd4j.createFromArray(0.5, -1.0, 2.0).castTo(DataType.FLOAT);
        INDArray gradY = Nd4j.createFromArray(1.5, -0.5).castTo(DataType.FLOAT);
        // dValues[k] = gradY[row k] * x[col k]; dx = A^T gradY.
        INDArray dValues = Nd4j.createFromArray(0.75, 3.0, 0.5);
        INDArray dx = Nd4j.createFromArray(1.5, -1.5, 3.0);

        INDArray[] out = run("csr_spmv_bp HALF values", new CsrSpmvBp(values(DataType.HALF), colIdx(DataType.INT64),
                rowPtr(DataType.INT32), x, gradY, 2, 3, false), failures);
        if (out != null) {
            expect("csr_spmv_bp HALF values: dValues", out[0], DataType.HALF, dValues, 1e-3, failures);
            expect("csr_spmv_bp HALF values: dx", out[1], DataType.FLOAT, dx, 1e-6, failures);
        }

        out = run("csr_spmv_bp INT32 values", new CsrSpmvBp(values(DataType.INT32), colIdx(DataType.INT32),
                rowPtr(DataType.INT32), x, gradY, 2, 3, false), failures);
        if (out != null) {
            expect("csr_spmv_bp INT32 values: dValues", out[0], DataType.FLOAT, dValues, 1e-6, failures);
            expect("csr_spmv_bp INT32 values: dx", out[1], DataType.FLOAT, dx, 1e-6, failures);
        }
        assertNoFailures(failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void diagMmBpMixedTypes(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        INDArray dl = Nd4j.createFromArray(2.0, -1.0);
        INDArray dr = Nd4j.createFromArray(1.0, 0.5, 4.0);
        INDArray gradOut = Nd4j.createFromArray(1.0, 1.0, 2.0);
        // The oracle: every value array FLOAT and both index arrays INT64, which stages nothing.
        INDArray[] oracle = run("csr_diag_mm_bp oracle", new CsrDiagMmBp(values(DataType.FLOAT),
                colIdx(DataType.INT64), rowPtr(DataType.INT64), dl.castTo(DataType.FLOAT), dr.castTo(DataType.FLOAT),
                gradOut.castTo(DataType.FLOAT), 2, 3), failures);
        INDArray[] out = run("csr_diag_mm_bp mixed", new CsrDiagMmBp(values(DataType.HALF), colIdx(DataType.INT32),
                rowPtr(DataType.INT64), dl.castTo(DataType.FLOAT), dr.castTo(DataType.DOUBLE),
                gradOut.castTo(DataType.FLOAT), 2, 3), failures);
        if (oracle != null && out != null) {
            expect("csr_diag_mm_bp mixed: dAValues", out[0], DataType.HALF, oracle[0], 1e-2, failures);
            expect("csr_diag_mm_bp mixed: ddl", out[1], DataType.FLOAT, oracle[1], 1e-5, failures);
            expect("csr_diag_mm_bp mixed: ddr", out[2], DataType.DOUBLE, oracle[2], 1e-5, failures);
        }
        assertNoFailures(failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void csrToDenseBpMixedIndexTypes(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        INDArray gradDense = Nd4j.createFromArray(new double[][]{{1, 2, 3}, {4, 5, 6}}).castTo(DataType.FLOAT);
        INDArray[] out = run("csr_to_dense_bp", new CsrToDenseBp(colIdx(DataType.INT32), rowPtr(DataType.INT64),
                gradDense, 2, 3), failures);
        if (out != null)
            expect("csr_to_dense_bp INT32 colIdx, INT64 rowPtr", out[0], DataType.FLOAT,
                    Nd4j.createFromArray(1.0, 3.0, 5.0), 0.0, failures);
        assertNoFailures(failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void edgeGatherBpHalfSumAccumulatesInFloat(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        int nnz = 4096;
        INDArray colIdx = Nd4j.zeros(DataType.INT32, nnz);
        INDArray x = Nd4j.zeros(DataType.HALF, 1, 1);
        INDArray gradEdge = Nd4j.ones(DataType.HALF, nnz, 1);
        INDArray[] out = run("csr_edge_gather_bp", new CsrEdgeGatherBp(colIdx, x, gradEdge), failures);
        if (out != null)
            expect("csr_edge_gather_bp 4096 HALF ones into one row", out[0], DataType.HALF,
                    Nd4j.createFromArray((double) nnz), 0.0, failures);
        assertNoFailures(failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void anyInputGradientsJavaMatchesNative(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType a : SWEEP) {
            for (DataType b : SWEEP) {
                for (DataType g : SWEEP) {
                    String types = "(" + a + ", " + b + ", " + g + ")";
                    INDArray idx3 = Nd4j.zeros(DataType.INT64, 3);
                    compare("csr_spmv_bp " + types, new CsrSpmvBp(Nd4j.zeros(a, 3), idx3, idx3, Nd4j.zeros(b, 3),
                            Nd4j.zeros(g, 2), 2, 3, false), failures);
                    compare("csr_spmm_bp " + types, new CsrSpmmBp(Nd4j.zeros(a, 3), idx3, idx3, Nd4j.zeros(b, 3, 2),
                            Nd4j.zeros(g, 2, 2), 2, 3, false), failures);
                    compare("sddmm_bp " + types, new SddmmBp(idx3, idx3, Nd4j.zeros(a, 2, 4), Nd4j.zeros(b, 3, 4),
                            Nd4j.zeros(g, 3), 2, 3), failures);
                    compare("bsr_spmm_bp " + types, new BsrSpmmBp(Nd4j.zeros(a, 4), Nd4j.zeros(DataType.INT64, 1),
                            Nd4j.zeros(DataType.INT64, 2), Nd4j.zeros(b, 2, 2), Nd4j.zeros(g, 2, 2), 2, 2, 2),
                            failures);
                }
            }
        }
        assertNoFailures(failures);
    }

    private static void compare(String context, DynamicCustomOp op, List<String> failures) {
        List<DataType> inputTypes = new ArrayList<>();
        for (INDArray input : op.inputArguments()) inputTypes.add(input.dataType());
        List<DataType> javaTypes;
        try {
            javaTypes = op.calculateOutputDataTypes(inputTypes);
        } catch (RuntimeException e) {
            failures.add(context + ": Java threw " + e.getMessage());
            return;
        }
        List<DataBuffer> nativeShapes;
        try {
            nativeShapes = Nd4j.getExecutioner().calculateOutputShape(op);
        } catch (RuntimeException e) {
            failures.add(context + ": native shape function threw " + e.getMessage());
            return;
        }
        List<DataType> nativeTypes = new ArrayList<>();
        for (DataBuffer shape : nativeShapes) nativeTypes.add(Shape.dataType(shape.asLong()));
        if (!javaTypes.equals(nativeTypes))
            failures.add(context + ": Java " + javaTypes + " != native " + nativeTypes);
        for (DataType type : nativeTypes) {
            if (!type.isFPType())
                failures.add(context + ": non-floating gradient " + type + " in " + nativeTypes);
        }
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
