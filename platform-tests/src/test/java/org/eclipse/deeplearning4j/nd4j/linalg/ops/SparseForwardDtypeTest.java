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

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.sparse.CsrDiagMm;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSegmentMax;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSpmv;
import org.nd4j.linalg.api.ops.impl.sparse.CsrToCsc;
import org.nd4j.linalg.api.ops.impl.sparse.GraphDisjointUnion;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Dtypes of the sparse forward ops. Their helpers run one call in one value type and one index type picked from
 * single arrays and reinterpret every other array as those types; the ops now hand them arrays of one value type and
 * one index type (native sparse_operand_stage.h), where several used to reject (REQUIRE) or misread a call whose
 * inputs differ.
 * <ul>
 *   <li>INT32 column indices with INT64 row pointers: csr_spmv and csr_to_csc rejected the pair, csr_segment_max read
 *   the INT64 row pointers as INT32. Each now gives the exact result.</li>
 *   <li>csr_diag_mm with HALF values, FLOAT dl and DOUBLE dr (rejected before) equals the all-FLOAT call.</li>
 *   <li>graph_disjoint_union of a HALF/INT32 graph and a FLOAT/INT64 graph: the outputs take the joined types (FLOAT
 *   values, INT64 indices; they took graph 0's and misread graph 1) and hold the exact union; Java's
 *   calculateOutputDataTypes equals the executed types.</li>
 * </ul>
 * Run under -Dbackend.artifactId=nd4j-native and nd4j-cuda-12.9.
 */
@Slf4j
@NativeTag
public class SparseForwardDtypeTest extends BaseNd4jTestWithBackends {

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
    public void mixedIndexTypes(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        INDArray x = Nd4j.createFromArray(0.5, -1.0, 2.0).castTo(DataType.FLOAT);
        INDArray[] out = run("csr_spmv", new CsrSpmv(values(DataType.FLOAT), colIdx(DataType.INT32),
                rowPtr(DataType.INT64), x, 2, 3, false), failures);
        if (out != null)
            expect("csr_spmv INT32 colIdx, INT64 rowPtr", out[0], DataType.FLOAT, Nd4j.createFromArray(4.5, -3.0), 1e-6,
                    failures);

        INDArray nodes = Nd4j.createFromArray(new double[][]{{1, 5}, {4, 2}, {3, 0}}).castTo(DataType.FLOAT);
        out = run("csr_segment_max", new CsrSegmentMax(colIdx(DataType.INT32), rowPtr(DataType.INT64), nodes, 2),
                failures);
        if (out != null)
            expect("csr_segment_max INT32 colIdx, INT64 rowPtr", out[0], DataType.FLOAT,
                    Nd4j.createFromArray(new double[][]{{3, 5}, {4, 2}}), 0.0, failures);

        out = run("csr_to_csc", new CsrToCsc(values(DataType.FLOAT), colIdx(DataType.INT32), rowPtr(DataType.INT64),
                2, 3), failures);
        if (out != null) {
            expect("csr_to_csc values", out[0], DataType.FLOAT, Nd4j.createFromArray(1.0, 3.0, 2.0), 0.0, failures);
            expect("csr_to_csc row indices", out[1], DataType.INT32, Nd4j.createFromArray(0.0, 1.0, 0.0), 0.0,
                    failures);
            expect("csr_to_csc column pointers", out[2], DataType.INT32, Nd4j.createFromArray(0.0, 1.0, 2.0, 3.0), 0.0,
                    failures);
        }
        assertNoFailures(failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void diagMmMixedValueTypes(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        INDArray dl = Nd4j.createFromArray(2.0, -1.0);
        INDArray dr = Nd4j.createFromArray(1.0, 0.5, 4.0);
        INDArray[] oracle = run("csr_diag_mm oracle", new CsrDiagMm(values(DataType.FLOAT), colIdx(DataType.INT64),
                rowPtr(DataType.INT64), dl.castTo(DataType.FLOAT), dr.castTo(DataType.FLOAT), 2, 3), failures);
        INDArray[] out = run("csr_diag_mm mixed", new CsrDiagMm(values(DataType.HALF), colIdx(DataType.INT32),
                rowPtr(DataType.INT64), dl.castTo(DataType.FLOAT), dr.castTo(DataType.DOUBLE), 2, 3), failures);
        if (oracle != null && out != null)
            expect("csr_diag_mm HALF values, FLOAT dl, DOUBLE dr", out[0], out[0].dataType(), oracle[0], 1e-2,
                    failures);
        assertNoFailures(failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void disjointUnionJoinsTypes(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        INDArray[] xs = {Nd4j.createFromArray(new double[][]{{1, 2}, {3, 4}}).castTo(DataType.HALF),
                Nd4j.createFromArray(new double[][]{{5, 6}}).castTo(DataType.FLOAT)};
        INDArray[] vals = {Nd4j.createFromArray(0.5).castTo(DataType.HALF),
                Nd4j.createFromArray(0.25).castTo(DataType.FLOAT)};
        INDArray[] colIdxs = {Nd4j.createFromArray(1).castTo(DataType.INT32),
                Nd4j.createFromArray(0L).castTo(DataType.INT64)};
        INDArray[] rowPtrs = {Nd4j.createFromArray(0, 1, 1).castTo(DataType.INT32),
                Nd4j.createFromArray(0L, 1L).castTo(DataType.INT64)};
        GraphDisjointUnion op = new GraphDisjointUnion(xs, vals, colIdxs, rowPtrs);
        List<DataType> inputTypes = new ArrayList<>();
        for (INDArray input : op.inputArguments()) inputTypes.add(input.dataType());
        List<DataType> javaTypes = op.calculateOutputDataTypes(inputTypes);

        INDArray[] out = run("graph_disjoint_union", op, failures);
        if (out != null) {
            expect("graph_disjoint_union X", out[0], DataType.FLOAT,
                    Nd4j.createFromArray(new double[][]{{1, 2}, {3, 4}, {5, 6}}), 0.0, failures);
            expect("graph_disjoint_union values", out[1], DataType.FLOAT, Nd4j.createFromArray(0.5, 0.25), 0.0,
                    failures);
            expect("graph_disjoint_union column indices", out[2], DataType.INT64, Nd4j.createFromArray(1.0, 2.0), 0.0,
                    failures);
            expect("graph_disjoint_union row pointers", out[3], DataType.INT64,
                    Nd4j.createFromArray(0.0, 1.0, 1.0, 2.0), 0.0, failures);
            expect("graph_disjoint_union batch vector", out[4], DataType.INT32, Nd4j.createFromArray(0.0, 0.0, 1.0),
                    0.0, failures);
            for (int i = 0; i < out.length; i++) {
                if (javaTypes.get(i) != out[i].dataType())
                    failures.add("graph_disjoint_union output " + i + ": Java " + javaTypes.get(i) + ", native "
                            + out[i].dataType());
            }
        }
        assertNoFailures(failures);
    }

    /**
     * Opt-in probe measuring native intra-column tie order of {@code csr_to_csc} (for cuSPARSE
     * {@code cusparseCsr2cscEx2} vs CPU ascending-row order) before deciding whether {@code csr_to_csc} can carry a
     * single static RowGraph or stays body-less ({@code TIE_ORDER_BACKEND_DEFINED}). Run with
     * {@code -Dnd4j.csrToCsc.tieProbe=true -Dtest=SparseForwardDtypeTest#csrToCscTieOrderProbe*}.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void csrToCscTieOrderProbe(Nd4jBackend backend) {
        assumeTrue(Boolean.getBoolean("nd4j.csrToCsc.tieProbe"), "opt-in tie-order probe");

        INDArray[] smallOut = Nd4j.exec(new CsrToCsc(
                Nd4j.createFromArray(10.0f, 20.0f, 30.0f),
                Nd4j.createFromArray(1, 0, 1),
                Nd4j.createFromArray(0, 1, 3),
                2, 2));

        INDArray[] dupOut = Nd4j.exec(new CsrToCsc(
                Nd4j.createFromArray(10.0f, 20.0f, 30.0f, 40.0f),
                Nd4j.createFromArray(1, 1, 0, 1),
                Nd4j.createFromArray(0, 2, 4),
                2, 2));

        int wideN = 64;
        float[] wideVals = new float[wideN];
        int[] wideCols = new int[wideN];
        int[] wideRowPtr = new int[wideN + 1];
        for (int i = 0; i < wideN; i++) {
            wideVals[i] = i;
            wideRowPtr[i] = i;
        }
        wideRowPtr[wideN] = wideN;
        INDArray[] wideOut = Nd4j.exec(new CsrToCsc(
                Nd4j.createFromArray(wideVals),
                Nd4j.createFromArray(wideCols),
                Nd4j.createFromArray(wideRowPtr),
                wideN, 1));
        int[] wideRows = wideOut[1].toIntVector();
        boolean wideAscending = true;
        for (int i = 0; i < wideN; i++) {
            if (wideRows[i] != i) {
                wideAscending = false;
                break;
            }
        }

        log.info("CSR_TO_CSC_TIE_PROBE backend={} small_rowIdx={} small_values={} small_colPtr={} dup_rowIdx={} dup_values={} wide_ascending={}",
                backend.getClass().getSimpleName(),
                Arrays.toString(smallOut[1].toIntVector()),
                Arrays.toString(smallOut[0].toFloatVector()),
                Arrays.toString(smallOut[2].toIntVector()),
                Arrays.toString(dupOut[1].toIntVector()),
                Arrays.toString(dupOut[0].toFloatVector()),
                wideAscending);
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
