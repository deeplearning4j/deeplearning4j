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

package org.eclipse.deeplearning4j.nd4j.linalg.api.blas;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

@NativeTag
public class Level3Test extends BaseNd4jTestWithBackends {

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testGemm1(Nd4jBackend backend) {
        INDArray array1 = Nd4j.linspace(1, 100, 100).reshape(1, 100);
        INDArray array2 = Nd4j.linspace(1, 100, 100).reshape(100, 1);

        INDArray array3 = array1.mmul(array2);

        assertEquals(338350f, array3.getFloat(0), 0.001f);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testGemm2(Nd4jBackend backend) {
        INDArray array1 = Nd4j.linspace(1, 100, 100).reshape('f', 1, 100);
        INDArray array2 = Nd4j.linspace(1, 100, 100).reshape('f', 100, 1);

        INDArray array3 = array1.mmul(array2);

        assertEquals(338350f, array3.getFloat(0), 0.001f);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testGemm3(Nd4jBackend backend) {
        INDArray array1 = Nd4j.linspace(1, 1000, 1000).reshape(10, 100);
        INDArray array2 = Nd4j.linspace(1, 1000, 1000).reshape(100, 10);

        INDArray array3 = array1.mmul(array2, Nd4j.createUninitialized(new long[]{10, 10}, 'f'));


        //System.out.println("Array3: " + Arrays.toString(array3.data().asFloat()));

        assertEquals(3338050.0f, array3.data().getFloat(0), 0.001f);
        assertEquals(8298050.0f, array3.data().getFloat(1), 0.001f);
        assertEquals(3343100.0f, array3.data().getFloat(10), 0.001f);
        assertEquals(8313100.0f, array3.data().getFloat(11), 0.001f);
        assertEquals(3348150.0f, array3.data().getFloat(20), 0.001f);
        assertEquals(8328150.0f, array3.data().getFloat(21), 0.001f);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testGemm4(Nd4jBackend backend) {
        INDArray array1 = Nd4j.linspace(1, 1000, 1000).reshape(10, 100);
        INDArray array2 = Nd4j.linspace(1, 1000, 1000).reshape('f', 100, 10);

        INDArray array3 = array1.mmul(array2);

        //System.out.println("Array3: " + Arrays.toString(array3.data().asFloat()));

        assertEquals(338350f, array3.data().getFloat(0), 0.001f);
        assertEquals(843350f, array3.data().getFloat(1), 0.001f);
        assertEquals(843350f, array3.data().getFloat(10), 0.001f);
        assertEquals(2348350f, array3.data().getFloat(11), 0.001f);
        assertEquals(1348350f, array3.data().getFloat(20), 0.001f);
        assertEquals(3853350f, array3.data().getFloat(21), 0.001f);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testGemm5(Nd4jBackend backend) {
        INDArray array1 = Nd4j.linspace(1, 1000, 1000).reshape('f', 10, 100);
        INDArray array2 = Nd4j.linspace(1, 1000, 1000).reshape(100, 10);

        INDArray array3 = array1.mmul(array2);

        //System.out.println("Array3: " + Arrays.toString(array3.data().asFloat()));

        //assertEquals(3.29341E7f, array3.data().getFloat(0),10f);
        assertEquals(3.29837E7f, array3.data().getFloat(1), 10f);
        assertEquals(3.3835E7f, array3.data().getFloat(99), 10f);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testGemm6(Nd4jBackend backend) {
        INDArray array1 = Nd4j.linspace(1, 1000, 1000).reshape('f', 10, 100);
        INDArray array2 = Nd4j.linspace(1, 1000, 1000).reshape('f', 100, 10);

        INDArray array3 = array1.mmul(array2);

        //System.out.println("Array3: " + Arrays.toString(array3.data().asFloat()));

        assertEquals(3338050.0f, array3.data().getFloat(0), 0.001f);
        assertEquals(3343100f, array3.data().getFloat(1), 0.001f);
        assertEquals(8298050f, array3.data().getFloat(10), 0.001f);
        assertEquals(8313100.0f, array3.data().getFloat(11), 0.001f);
        assertEquals(1.325805E7f, array3.data().getFloat(20), 5f);
        assertEquals(1.32831E7f, array3.data().getFloat(21), 5f);
    }

    /**
     * BLAS gemm releases the 'f'-order operand copies it makes once the product is done. It
     * must never release the caller's own storage: c-order and f-order operands, views,
     * transpose views handed to the transposing overload, and the same array used for both
     * operands all have to stay open, unchanged and reusable across repeated gemms.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testGemmKeepsCallerOperandsOpen(Nd4jBackend backend) {
        for (DataType dtype : new DataType[] {DataType.FLOAT, DataType.DOUBLE, DataType.HALF}) {
            double tol = dtype == DataType.HALF ? 5e-2 : 1e-4;

            INDArray aC = Nd4j.rand(DataType.FLOAT, 4, 6).castTo(dtype);
            INDArray bC = Nd4j.rand(DataType.FLOAT, 6, 5).castTo(dtype);
            INDArray aF = aC.dup('f');
            INDArray bF = bC.dup('f');
            INDArray bWide = Nd4j.rand(DataType.FLOAT, 6, 9).castTo(dtype);
            INDArray bView = bWide.get(NDArrayIndex.all(), NDArrayIndex.interval(2, 7));
            INDArray bT = Nd4j.rand(DataType.FLOAT, 5, 6).castTo(dtype);
            INDArray square = Nd4j.rand(DataType.FLOAT, 5, 5).castTo(dtype);

            INDArray[][] pairs = {{aC, bC}, {aF, bF}, {aC, bF}, {aF, bC}, {aC, bView}, {square, square}};
            for (INDArray[] pair : pairs) {
                INDArray a = pair[0];
                INDArray b = pair[1];
                INDArray aBefore = a.dup();
                INDArray bBefore = b.dup();
                INDArray expected = reference(a, b);
                for (int repeat = 0; repeat < 2; repeat++) {
                    INDArray actual = a.mmul(b);
                    assertTrue(expected.equalsWithEps(actual.castTo(DataType.DOUBLE), tol),
                            dtype + " " + a.ordering() + "x" + b.ordering() + " gemm result, repeat " + repeat);
                    assertCallerOperandIntact(aBefore, a, dtype + " A");
                    assertCallerOperandIntact(bBefore, b, dtype + " B");
                }
            }

            // Transposing overload: GemmParams receives a transpose VIEW of the caller's B.
            INDArray bTBefore = bT.dup();
            INDArray expectedT = reference(aC, bT.transpose());
            for (int repeat = 0; repeat < 2; repeat++) {
                INDArray actual = Nd4j.gemm(aC, bT, false, true);
                assertTrue(expectedT.equalsWithEps(actual.castTo(DataType.DOUBLE), tol),
                        dtype + " transposed-B gemm result, repeat " + repeat);
                assertCallerOperandIntact(bTBefore, bT, dtype + " transposed B");
            }
            assertCallerOperandIntact(bWide.dup(), bWide, dtype + " view parent");
        }
    }

    // Independent of BLAS gemm: element-wise products summed over K in DOUBLE.
    private static INDArray reference(INDArray a, INDArray b) {
        INDArray a64 = a.castTo(DataType.DOUBLE);
        INDArray b64 = b.castTo(DataType.DOUBLE);
        long m = a64.rows();
        long n = b64.columns();
        long k = a64.columns();
        INDArray out = Nd4j.create(DataType.DOUBLE, m, n);
        for (long i = 0; i < m; i++) {
            for (long j = 0; j < n; j++) {
                double sum = 0;
                for (long p = 0; p < k; p++) {
                    sum += a64.getDouble(i, p) * b64.getDouble(p, j);
                }
                out.putScalar(new long[] {i, j}, sum);
            }
        }
        return out;
    }

    private static void assertCallerOperandIntact(INDArray before, INDArray operand, String what) {
        assertFalse(operand.wasClosed(), what + " was closed by gemm");
        assertFalse(operand.data().wasClosed(), what + " buffer was closed by gemm");
        assertEquals(before, operand, what + " changed by gemm");
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
