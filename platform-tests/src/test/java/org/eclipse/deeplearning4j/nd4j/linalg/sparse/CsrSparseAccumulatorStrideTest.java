/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.nd4j.linalg.sparse;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ndarray.SparseFormat;
import org.nd4j.linalg.api.ndarray.SparseNDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSpmm;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSpmv;
import org.nd4j.linalg.api.ops.impl.sparse.Sddmm;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * csr_spmv / csr_spmm / sddmm accumulate in the DOUBLE_OR_FLOAT32 accumulator of the value type and read every
 * sparse operand through its own stride (helpers/{cpu,cuda}/sparse_blas).
 *
 * <p>Accumulator: a sum of 4096 ones is exactly 4096 in HALF and BFLOAT16 storage. An accumulator in the storage
 * type stops at 2048 (HALF: 2048 + 1 rounds back to 2048) or 256 (BFLOAT16). Each op is checked, plain and
 * transposed, so the CUDA transposed scatter's AccT scratch is covered too.
 *
 * <p>Strides: values / colIdx / rowPtr are stride-2 views over a buffer whose odd positions hold poison. A raw read
 * of the buffer sees the poison and gives a different product.
 */
@DisplayName("CSR sparse BLAS accumulator and stride contract")
public class CsrSparseAccumulatorStrideTest {

    private static final int LONG_ROW = 4096;
    private static final double TOL = 1e-4;

    private static INDArray ones(DataType type, long... shape) {
        return Nd4j.ones(type, shape);
    }

    private static INDArray indices(long length) {
        return Nd4j.arange(length).castTo(DataType.INT32);
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Accumulator width: 4096 ones sum to 4096
    // ---------------------------------------------------------------------------------------------------------------

    @ParameterizedTest(name = "{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    @DisplayName("csr_spmv: one row of 4096 ones times ones is 4096")
    public void spmvLongRowSumsExactly(DataType type) {
        INDArray values = ones(type, LONG_ROW);
        INDArray colIdx = indices(LONG_ROW);
        INDArray rowPtr = Nd4j.createFromArray(0, LONG_ROW);
        INDArray x = ones(type, LONG_ROW);
        INDArray y = Nd4j.exec(new CsrSpmv(values, colIdx, rowPtr, x, 1, LONG_ROW, false))[0];
        assertEquals(type, y.dataType());
        assertEquals(1, y.length());
        assertEquals(LONG_ROW, y.getDouble(0), 0.0, "csr_spmv " + type);
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    @DisplayName("csr_spmv transposed: 4096 rows scattering into one column is 4096")
    public void spmvTransposedColumnSumsExactly(DataType type) {
        INDArray values = ones(type, LONG_ROW);
        INDArray colIdx = Nd4j.zeros(DataType.INT32, LONG_ROW);
        INDArray rowPtr = indices(LONG_ROW + 1);
        INDArray x = ones(type, LONG_ROW);
        INDArray y = Nd4j.exec(new CsrSpmv(values, colIdx, rowPtr, x, LONG_ROW, 1, true))[0];
        assertEquals(1, y.length());
        assertEquals(LONG_ROW, y.getDouble(0), 0.0, "csr_spmv transposed " + type);
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    @DisplayName("csr_spmm: one row of 4096 ones times a [4096, 2] ones matrix is 4096")
    public void spmmLongRowSumsExactly(DataType type) {
        INDArray values = ones(type, LONG_ROW);
        INDArray colIdx = indices(LONG_ROW);
        INDArray rowPtr = Nd4j.createFromArray(0, LONG_ROW);
        INDArray b = ones(type, LONG_ROW, 2);
        INDArray c = Nd4j.exec(new CsrSpmm(values, colIdx, rowPtr, b, 1, LONG_ROW, false))[0];
        assertEquals(2, c.length());
        for (long j = 0; j < 2; j++)
            assertEquals(LONG_ROW, c.getDouble(0, j), 0.0, "csr_spmm " + type + " column " + j);
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    @DisplayName("csr_spmm transposed: 4096 rows scattering into one row is 4096")
    public void spmmTransposedRowSumsExactly(DataType type) {
        INDArray values = ones(type, LONG_ROW);
        INDArray colIdx = Nd4j.zeros(DataType.INT32, LONG_ROW);
        INDArray rowPtr = indices(LONG_ROW + 1);
        INDArray b = ones(type, LONG_ROW, 2);
        INDArray c = Nd4j.exec(new CsrSpmm(values, colIdx, rowPtr, b, LONG_ROW, 1, true))[0];
        assertEquals(2, c.length());
        for (long j = 0; j < 2; j++)
            assertEquals(LONG_ROW, c.getDouble(0, j), 0.0, "csr_spmm transposed " + type + " column " + j);
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    @DisplayName("sddmm: a 4096-long dot of ones is 4096")
    public void sddmmLongDotSumsExactly(DataType type) {
        INDArray rowPtr = Nd4j.createFromArray(0, 1);
        INDArray colIdx = Nd4j.createFromArray(0);
        INDArray d1 = ones(type, 1, LONG_ROW);
        INDArray d2 = ones(type, 1, LONG_ROW);
        INDArray out = Nd4j.exec(new Sddmm(rowPtr, colIdx, d1, d2, 1, 1))[0];
        assertEquals(1, out.length());
        assertEquals(LONG_ROW, out.getDouble(0), 0.0, "sddmm " + type);
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Strides: stepped values / colIdx / rowPtr
    // ---------------------------------------------------------------------------------------------------------------

    /** A stride-2 view holding {@code dense}; the buffer's odd positions hold {@code poison}. */
    private static INDArray stepped(INDArray dense, double poison) {
        long n = dense.length();
        INDArray base = Nd4j.create(dense.dataType(), 2 * n).assign(poison);
        INDArray view = base.get(NDArrayIndex.interval(0, 2, 2 * n));
        view.assign(dense);
        assertEquals(2, view.stride(0), "the witness operand must be a stepped view");
        return view;
    }

    /** A [rows, cols] matrix with a fixed mix of zeros and nonzeros (row 1 empty), in {@code type}. */
    private static INDArray pattern(int rows, int cols, DataType type) {
        double[] data = new double[rows * cols];
        int v = 1;
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                data[i * cols + j] = (i != 1 && (i + j) % 2 == 0) ? v++ : 0.0;
        return Nd4j.create(data, new long[]{rows, cols}).castTo(type);
    }

    private static void assertClose(INDArray expected, INDArray actual, String what) {
        assertEquals(expected.length(), actual.length(), what + ": length");
        for (long i = 0; i < expected.length(); i++)
            assertEquals(expected.getDouble(i), actual.getDouble(i), TOL, what + ": element " + i);
    }

    @ParameterizedTest(name = "transposeA={0}")
    @ValueSource(booleans = {false, true})
    @DisplayName("csr_spmv reads stepped values, colIdx and rowPtr through their strides")
    public void spmvSteppedSparseOperands(boolean transposeA) {
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF}) {
            INDArray a = pattern(3, 4, type);
            SparseNDArray csr = Nd4j.toSparse(a, SparseFormat.CSR);
            INDArray x = Nd4j.linspace(1, transposeA ? 3 : 4, transposeA ? 3 : 4, type);
            INDArray expected = transposeA ? a.transpose().mmul(x.reshape(3, 1)).reshape(4)
                                           : a.mmul(x.reshape(4, 1)).reshape(3);
            INDArray y = Nd4j.exec(new CsrSpmv(stepped(csr.getValues(), 7), stepped(csr.getColIdx(), 0),
                    stepped(csr.getRowPtr(), 0), x, 3, 4, transposeA))[0];
            assertClose(expected, y, "csr_spmv stepped " + type + " transposeA=" + transposeA);
        }
    }

    @ParameterizedTest(name = "transposeA={0}")
    @ValueSource(booleans = {false, true})
    @DisplayName("csr_spmm reads stepped values, colIdx and rowPtr through their strides")
    public void spmmSteppedSparseOperands(boolean transposeA) {
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF}) {
            INDArray a = pattern(3, 4, type);
            SparseNDArray csr = Nd4j.toSparse(a, SparseFormat.CSR);
            INDArray b = Nd4j.linspace(1, transposeA ? 6 : 8, transposeA ? 6 : 8, type).reshape(transposeA ? 3 : 4, 2);
            INDArray expected = transposeA ? a.transpose().mmul(b) : a.mmul(b);
            INDArray c = Nd4j.exec(new CsrSpmm(stepped(csr.getValues(), 7), stepped(csr.getColIdx(), 0),
                    stepped(csr.getRowPtr(), 0), b, 3, 4, transposeA))[0];
            assertClose(expected, c, "csr_spmm stepped " + type + " transposeA=" + transposeA);
        }
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "HALF"})
    @DisplayName("sddmm reads stepped rowPtr and colIdx through their strides")
    public void sddmmSteppedSparseOperands(DataType type) {
        INDArray a = pattern(3, 4, type);
        SparseNDArray csr = Nd4j.toSparse(a, SparseFormat.CSR);
        INDArray d1 = Nd4j.linspace(1, 6, 6, type).reshape(3, 2);
        INDArray d2 = Nd4j.linspace(1, 8, 8, type).reshape(4, 2);
        INDArray full = d1.mmul(d2.transpose());
        INDArray rowPtr = csr.getRowPtr();
        INDArray colIdx = csr.getColIdx();
        long nnz = colIdx.length();
        INDArray expected = Nd4j.create(type, nnz);
        for (int i = 0; i < 3; i++)
            for (int k = rowPtr.getInt(i); k < rowPtr.getInt(i + 1); k++)
                expected.putScalar(k, full.getDouble(i, colIdx.getInt(k)));
        INDArray out = Nd4j.exec(new Sddmm(stepped(rowPtr, 0), stepped(colIdx, 0), d1, d2, 3, 4))[0];
        assertClose(expected, out, "sddmm stepped " + type);
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Mixed types: FLOAT values x HALF dense operand -> DOUBLE caller output, any integer index type, against a
    // DOUBLE oracle
    // ---------------------------------------------------------------------------------------------------------------

    @ParameterizedTest(name = "{0}")
    // INT8/INT16/UINT8/INT32/INT64 are static aliases of BYTE/SHORT/UBYTE/INT/LONG, not enum constants.
    @EnumSource(value = DataType.class, names = {"BYTE", "SHORT", "UBYTE", "INT", "LONG"})
    @DisplayName("csr_spmv: FLOAT values, HALF x, DOUBLE output, any integer index type")
    public void spmvMixedTypes(DataType indexType) {
        INDArray oracle = pattern(3, 4, DataType.DOUBLE);
        SparseNDArray csr = Nd4j.toSparse(pattern(3, 4, DataType.FLOAT), SparseFormat.CSR);
        for (boolean transposeA : new boolean[]{false, true}) {
            long xLength = transposeA ? 3 : 4;
            INDArray x = Nd4j.linspace(1, xLength, xLength, DataType.HALF);
            INDArray xOracle = x.castTo(DataType.DOUBLE);
            INDArray expected = transposeA ? oracle.transpose().mmul(xOracle.reshape(3, 1)).reshape(4)
                                           : oracle.mmul(xOracle.reshape(4, 1)).reshape(3);
            INDArray out = Nd4j.create(DataType.DOUBLE, transposeA ? 4 : 3);
            DynamicCustomOp call = DynamicCustomOp.builder("csr_spmv")
                    .addInputs(csr.getValues(), csr.getColIdx().castTo(indexType), csr.getRowPtr().castTo(indexType), x)
                    .addOutputs(out)
                    .addIntegerArguments(3L, 4L, transposeA ? 1L : 0L)
                    .build();
            Nd4j.exec(call);
            assertEquals(DataType.DOUBLE, out.dataType());
            assertClose(expected, out, "csr_spmv mixed " + indexType + " transposeA=" + transposeA);
        }
    }

    @ParameterizedTest(name = "{0}")
    // INT8/INT16/UINT8/INT32/INT64 are static aliases of BYTE/SHORT/UBYTE/INT/LONG, not enum constants.
    @EnumSource(value = DataType.class, names = {"BYTE", "SHORT", "UBYTE", "INT", "LONG"})
    @DisplayName("csr_spmm: FLOAT values, HALF B, DOUBLE output, any integer index type")
    public void spmmMixedTypes(DataType indexType) {
        INDArray oracle = pattern(3, 4, DataType.DOUBLE);
        SparseNDArray csr = Nd4j.toSparse(pattern(3, 4, DataType.FLOAT), SparseFormat.CSR);
        for (boolean transposeA : new boolean[]{false, true}) {
            long bRows = transposeA ? 3 : 4;
            INDArray b = Nd4j.linspace(1, bRows * 2, bRows * 2, DataType.HALF).reshape(bRows, 2);
            INDArray bOracle = b.castTo(DataType.DOUBLE);
            INDArray expected = transposeA ? oracle.transpose().mmul(bOracle) : oracle.mmul(bOracle);
            INDArray out = Nd4j.create(DataType.DOUBLE, transposeA ? 4 : 3, 2);
            DynamicCustomOp call = DynamicCustomOp.builder("csr_spmm")
                    .addInputs(csr.getValues(), csr.getColIdx().castTo(indexType), csr.getRowPtr().castTo(indexType), b)
                    .addOutputs(out)
                    .addIntegerArguments(3L, 4L, transposeA ? 1L : 0L)
                    .build();
            Nd4j.exec(call);
            assertEquals(DataType.DOUBLE, out.dataType());
            assertClose(expected, out, "csr_spmm mixed " + indexType + " transposeA=" + transposeA);
        }
    }

    @ParameterizedTest(name = "{0}")
    // INT8/INT16/UINT8/INT32/INT64 are static aliases of BYTE/SHORT/UBYTE/INT/LONG, not enum constants.
    @EnumSource(value = DataType.class, names = {"BYTE", "SHORT", "UBYTE", "INT", "LONG"})
    @DisplayName("sddmm: FLOAT D1, HALF D2, DOUBLE output, any integer index type")
    public void sddmmMixedTypes(DataType indexType) {
        SparseNDArray csr = Nd4j.toSparse(pattern(3, 4, DataType.FLOAT), SparseFormat.CSR);
        INDArray d1 = Nd4j.linspace(1, 6, 6, DataType.FLOAT).reshape(3, 2);
        INDArray d2 = Nd4j.linspace(1, 8, 8, DataType.HALF).reshape(4, 2);
        INDArray full = d1.castTo(DataType.DOUBLE).mmul(d2.castTo(DataType.DOUBLE).transpose());
        INDArray rowPtr = csr.getRowPtr();
        INDArray colIdx = csr.getColIdx();
        long nnz = colIdx.length();
        INDArray expected = Nd4j.create(DataType.DOUBLE, nnz);
        for (int i = 0; i < 3; i++)
            for (int k = rowPtr.getInt(i); k < rowPtr.getInt(i + 1); k++)
                expected.putScalar(k, full.getDouble(i, colIdx.getInt(k)));
        INDArray out = Nd4j.create(DataType.DOUBLE, nnz);
        DynamicCustomOp call = DynamicCustomOp.builder("sddmm")
                .addInputs(rowPtr.castTo(indexType), colIdx.castTo(indexType), d1, d2)
                .addOutputs(out)
                .addIntegerArguments(3L, 4L)
                .build();
        Nd4j.exec(call);
        assertEquals(DataType.DOUBLE, out.dataType());
        assertClose(expected, out, "sddmm mixed " + indexType);
    }

    // ---------------------------------------------------------------------------------------------------------------
    // transposeA is read at its int64 width
    // ---------------------------------------------------------------------------------------------------------------

    @ParameterizedTest(name = "{0}")
    @ValueSource(strings = {"csr_spmv", "csr_spmm"})
    @DisplayName("transposeA = 2^32 transposes (no narrowing to int before the test)")
    public void transposeAIsReadAtFullWidth(String op) {
        INDArray a = pattern(3, 4, DataType.FLOAT);
        SparseNDArray csr = Nd4j.toSparse(a, SparseFormat.CSR);
        boolean vector = op.equals("csr_spmv");
        INDArray dense = vector ? Nd4j.linspace(1, 3, 3, DataType.FLOAT)
                                : Nd4j.linspace(1, 6, 6, DataType.FLOAT).reshape(3, 2);
        INDArray expected = vector ? a.transpose().mmul(dense.reshape(3, 1)).reshape(4) : a.transpose().mmul(dense);
        DynamicCustomOp call = DynamicCustomOp.builder(op)
                .addInputs(csr.getValues(), csr.getColIdx(), csr.getRowPtr(), dense)
                .addIntegerArguments(3L, 4L, 1L << 32)
                .build();
        INDArray result = Nd4j.exec(call)[0];
        assertClose(expected, result, op + " transposeA=2^32");
    }
}
