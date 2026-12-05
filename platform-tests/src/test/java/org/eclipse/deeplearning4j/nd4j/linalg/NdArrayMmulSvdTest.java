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

package org.eclipse.deeplearning4j.nd4j.linalg;

import lombok.extern.slf4j.Slf4j;
import lombok.val;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import org.nd4j.common.primitives.Pair;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.blas.params.GemmParams;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.executioner.DefaultOpExecutioner;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv2DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Svd;
import org.nd4j.linalg.api.ops.impl.transforms.floating.SqrtM;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.checkutil.NDArrayCreationUtil;
import org.nd4j.linalg.convolution.Convolution;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests for matrix multiplication (mmul/gemm) and SVD operations extracted from Nd4jTestsC.
 */
@Slf4j
@NativeTag
@Tag(TagNames.FILE_IO)
public class NdArrayMmulSvdTest extends BaseNd4jTestWithBackends {

    @BeforeEach
    public void before() throws Exception {
        Nd4j.getRandom().setSeed(123);
        Nd4j.getExecutioner().enableDebugMode(false);
        Nd4j.getExecutioner().enableVerboseMode(false);
    }

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMmulWithTranspose(Nd4jBackend backend) {
        INDArray arr = Nd4j.linspace(1,4,4, DataType.DOUBLE).reshape(2,2);
        INDArray arr2 = Nd4j.linspace(1,4,4, DataType.DOUBLE).reshape(2,2).transpose();
        INDArray arrTransposeAssertion = arr.transpose().mmul(arr2);
        MMulTranspose mMulTranspose = MMulTranspose.builder()
                .transposeA(true)
                .build();

        INDArray testResult = arr.mmul(arr2,mMulTranspose);
        assertEquals(arrTransposeAssertion,testResult);


        INDArray bTransposeAssertion = arr.mmul(arr2.transpose());
        mMulTranspose = MMulTranspose.builder()
                .transposeB(true)
                .build();

        INDArray bTest = arr.mmul(arr2,mMulTranspose);
        assertEquals(bTransposeAssertion,bTest);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testBatchedMmulWithTransposeFlags(Nd4jBackend backend) {
        INDArray a = Nd4j.createFromArray(new float[]{
                1, 2, 3, 4, 5, 6,
                2, 0, 1, 1, 3, 2
        }).reshape(2, 2, 3);
        INDArray aTransposedStorage = Nd4j.createFromArray(new float[]{
                1, 4, 2, 5, 3, 6,
                2, 1, 0, 3, 1, 2
        }).reshape(2, 3, 2);
        INDArray b = Nd4j.createFromArray(new float[]{
                1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1,
                1, 0, 2, 1, 2, 1, 0, 1, 0, 2, 1, 0
        }).reshape(2, 3, 4);
        INDArray bTransposedStorage = Nd4j.createFromArray(new float[]{
                1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1,
                1, 2, 0, 0, 1, 2, 2, 0, 1, 1, 1, 0
        }).reshape(2, 4, 3);
        INDArray expected = Nd4j.createFromArray(new float[]{
                1, 2, 3, 6, 4, 5, 6, 15,
                2, 2, 5, 2, 7, 7, 4, 4
        }).reshape(2, 2, 4);

        MMulTranspose transposeB = MMulTranspose.builder().transposeB(true).build();
        MMulTranspose transposeA = MMulTranspose.builder().transposeA(true).build();
        MMulTranspose transposeBoth = MMulTranspose.builder()
                .transposeA(true).transposeB(true).build();

        assertTrue(expected.equalsWithEps(a.mmul(bTransposedStorage, transposeB), 1e-5),
                getFailureMessage(backend) + " batched transposeB");
        assertTrue(expected.equalsWithEps(aTransposedStorage.mmul(b, transposeA), 1e-5),
                getFailureMessage(backend) + " batched transposeA");
        assertTrue(expected.equalsWithEps(
                        aTransposedStorage.mmul(bTransposedStorage, transposeBoth), 1e-5),
                getFailureMessage(backend) + " batched transposeA+transposeB");

        INDArray a4d = a.reshape(1, 2, 2, 3);
        INDArray aTransposedStorage4d = aTransposedStorage.reshape(1, 2, 3, 2);
        INDArray b4d = b.reshape(1, 2, 3, 4);
        INDArray bTransposedStorage4d = bTransposedStorage.reshape(1, 2, 4, 3);
        INDArray expected4d = expected.reshape(1, 2, 2, 4);

        INDArray transposeB4d = Nd4j.create(DataType.FLOAT, 1, 2, 2, 4);
        INDArray transposeA4d = Nd4j.create(DataType.FLOAT, 1, 2, 2, 4);
        INDArray transposeBoth4d = Nd4j.create(DataType.FLOAT, 1, 2, 2, 4);
        Nd4j.getExecutioner().execAndReturn(
                new Mmul(a4d, bTransposedStorage4d, transposeB4d, transposeB));
        Nd4j.getExecutioner().execAndReturn(
                new Mmul(aTransposedStorage4d, b4d, transposeA4d, transposeA));
        Nd4j.getExecutioner().execAndReturn(
                new Mmul(aTransposedStorage4d, bTransposedStorage4d, transposeBoth4d, transposeBoth));

        assertTrue(expected4d.equalsWithEps(transposeB4d, 1e-5),
                getFailureMessage(backend) + " 4D batched transposeB");
        assertTrue(expected4d.equalsWithEps(transposeA4d, 1e-5),
                getFailureMessage(backend) + " 4D batched transposeA");
        assertTrue(expected4d.equalsWithEps(transposeBoth4d, 1e-5),
                getFailureMessage(backend) + " 4D batched transposeA+transposeB");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testBatchedMmulAlternatingScaleAsyncQueue(Nd4jBackend backend) {
        int queueDepth = 256;
        int batch = 8;
        int rows = 64;
        int inner = 128;
        int columns = 64;
        INDArray a = Nd4j.ones(DataType.FLOAT, batch, rows, inner);
        INDArray bTransposedStorage = Nd4j.ones(DataType.FLOAT, batch, columns, inner);
        MMulTranspose transposeB = MMulTranspose.builder().transposeB(true).build();
        List<INDArray> outputs = new ArrayList<>(queueDepth);
        double[] alphas = new double[queueDepth];

        // Queue every GEMM before reading an output. Alternating alpha values expose a
        // shared host-scalar lifetime race without adding a stream synchronization.
        for (int i = 0; i < queueDepth; i++) {
            double alpha = i % 3 == 0 ? 0.03125 : i % 3 == 1 ? 0.5 : 2.0;
            INDArray output = Nd4j.create(DataType.FLOAT, batch, rows, columns);
            Nd4j.getExecutioner().execAndReturn(
                    new Mmul(a, bTransposedStorage, output, alpha, 0.0, transposeB));
            outputs.add(output);
            alphas[i] = alpha;
        }

        for (int i = 0; i < queueDepth; i++) {
            float expected = (float) (inner * alphas[i]);
            INDArray output = outputs.get(i);
            assertEquals(expected, output.getFloat(0), 1e-4f,
                    getFailureMessage(backend) + " queued alpha at index " + i);
            assertEquals(expected, output.getFloat(output.length() - 1), 1e-4f,
                    getFailureMessage(backend) + " queued alpha tail at index " + i);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testConcurrentBatchedMmulWithTransposeFlags(Nd4jBackend backend) throws Exception {
        int workers = 4;
        int queueDepth = 128;
        int batch = 4;
        int rows = 32;
        int inner = 64;
        int columns = 32;
        CountDownLatch ready = new CountDownLatch(workers);
        CountDownLatch start = new CountDownLatch(1);
        ExecutorService executor = Executors.newFixedThreadPool(workers);
        List<Future<?>> futures = new ArrayList<>(workers);

        try {
            for (int worker = 0; worker < workers; worker++) {
                final int workerId = worker;
                futures.add(executor.submit(() -> {
                    INDArray a = Nd4j.ones(DataType.FLOAT, batch, rows, inner);
                    INDArray bTransposedStorage =
                            Nd4j.ones(DataType.FLOAT, batch, columns, inner);
                    MMulTranspose transposeB =
                            MMulTranspose.builder().transposeB(true).build();
                    List<INDArray> outputs = new ArrayList<>(queueDepth);
                    double[] alphas = new double[queueDepth];

                    ready.countDown();
                    assertTrue(start.await(30, TimeUnit.SECONDS),
                            "Timed out waiting to start concurrent batched mmul workers");

                    for (int i = 0; i < queueDepth; i++) {
                        double alpha = ((workerId + i) % 5 + 1) * 0.125;
                        INDArray output =
                                Nd4j.create(DataType.FLOAT, batch, rows, columns);
                        Nd4j.getExecutioner().execAndReturn(
                                new Mmul(a, bTransposedStorage, output,
                                        alpha, 0.0, transposeB));
                        outputs.add(output);
                        alphas[i] = alpha;
                    }

                    for (int i = 0; i < queueDepth; i++) {
                        float expected = (float) (inner * alphas[i]);
                        INDArray output = outputs.get(i);
                        assertEquals(expected, output.getFloat(0), 1e-4f,
                                getFailureMessage(backend)
                                        + " concurrent worker " + workerId
                                        + " alpha at index " + i);
                        assertEquals(expected,
                                output.getFloat(output.length() - 1), 1e-4f,
                                getFailureMessage(backend)
                                        + " concurrent worker " + workerId
                                        + " alpha tail at index " + i);
                    }
                    return null;
                }));
            }

            assertTrue(ready.await(30, TimeUnit.SECONDS),
                    "Timed out waiting for concurrent batched mmul workers");
            start.countDown();
            for (Future<?> future : futures) {
                future.get();
            }
        } finally {
            start.countDown();
            executor.shutdownNow();
            assertTrue(executor.awaitTermination(30, TimeUnit.SECONDS),
                    "Concurrent batched mmul executor did not terminate");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMMul(Nd4jBackend backend) {
        INDArray arr = Nd4j.create(new double[][] {{1, 2, 3}, {4, 5, 6}});

        INDArray assertion = Nd4j.create(new double[][] {{14, 32}, {32, 77}});

        INDArray test = arr.mmul(arr.transpose());
        assertEquals(assertion, test,getFailureMessage(backend));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMmulOp(Nd4jBackend backend) throws Exception {
        INDArray arr = Nd4j.create(new double[][] {{1, 2, 3}, {4, 5, 6}});
        INDArray z = Nd4j.create(2, 2);
        INDArray assertion = Nd4j.create(new double[][] {{14, 32}, {32, 77}});
        MMulTranspose mMulTranspose = MMulTranspose.builder()
                .transposeB(true)
                .build();

        DynamicCustomOp op = new Mmul(arr, arr, z, mMulTranspose);
        Nd4j.getExecutioner().execAndReturn(op);

        assertEquals(assertion, z,getFailureMessage(backend));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testFloatTransposeBGemmBetaZeroIgnoresPoisonedOutput(Nd4jBackend backend) {
        int m = 4;
        int n = 3;
        int k = 32 * 27 * 27;

        INDArray a = Nd4j.valueArrayOf(new long[]{m, k}, 0.25f).dup('c');
        INDArray b = Nd4j.valueArrayOf(new long[]{n, k}, 0.5f).dup('c');
        INDArray result = Nd4j.valueArrayOf(new long[]{m, n}, Float.NaN).dup('c');

        MMulTranspose transpose = MMulTranspose.builder()
                .transposeB(true)
                .build();
        DynamicCustomOp op = new Mmul(a, b, result, transpose);
        Nd4j.getExecutioner().execAndReturn(op);

        INDArray expected = Nd4j.valueArrayOf(new long[]{m, n}, k * 0.125f);
        assertEquals(expected, result,
                "FP32 GEMM with beta=0 must overwrite C without propagating its prior NaNs");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRowVectorGemm(Nd4jBackend backend) {
        INDArray linspace = Nd4j.linspace(1, 4, 4, DataType.DOUBLE).reshape(1, 4);
        INDArray other = Nd4j.linspace(1, 16, 16, DataType.DOUBLE).reshape(4, 4);
        INDArray result = linspace.mmul(other);
        INDArray assertion = Nd4j.create(new double[] {90, 100, 110, 120}).reshape(1, 4);
        assertEquals(assertion, result);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testGemmStrided(){

        for( val x : new int[]{5, 1}) {

            List<Pair<INDArray, String>> la = NDArrayCreationUtil.getAllTestMatricesWithShape(5, x, 12345, DataType.DOUBLE);
            List<Pair<INDArray, String>> lb = NDArrayCreationUtil.getAllTestMatricesWithShape(x, 4, 12345, DataType.DOUBLE);

            for (int i = 0; i < la.size(); i++) {
                for (int j = 0; j < lb.size(); j++) {

                    String msg = "x=" + x + ", i=" + i + ", j=" + j;

                    INDArray a = la.get(i).getFirst();
                    INDArray b = lb.get(i).getFirst();

                    INDArray result1 = Nd4j.createUninitialized(DataType.DOUBLE, new long[]{5, 4}, 'f');
                    INDArray result2 = Nd4j.createUninitialized(DataType.DOUBLE, new long[]{5, 4}, 'f');
                    INDArray result3 = Nd4j.createUninitialized(DataType.DOUBLE, new long[]{5, 4}, 'f');

                    Nd4j.gemm(a.dup('c'), b.dup('c'), result1, false, false, 1.0, 0.0);
                    Nd4j.gemm(a.dup('f'), b.dup('f'), result2, false, false, 1.0, 0.0);
                    Nd4j.gemm(a, b, result3, false, false, 1.0, 0.0);

                    assertEquals(result1, result2,msg);
                    assertEquals(result1, result3,msg);     // Fails here
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTADMMul(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);
        val shape = new long[] {4, 5, 7};
        INDArray arr = Nd4j.rand(shape).castTo(DataType.DOUBLE);

        INDArray tad = arr.tensorAlongDimension(0, 1, 2);
        assertArrayEquals(tad.shape(), new long[] {5, 7});


        INDArray copy = Nd4j.zeros(5, 7).assign(0.0);
        for (int i = 0; i < 5; i++) {
            for (int j = 0; j < 7; j++) {
                copy.putScalar(new long[] {i, j}, tad.getDouble(i, j));
            }
        }


        assertTrue(tad.equals(copy));
        tad = tad.reshape(7, 5);
        copy = copy.reshape(7, 5);
        INDArray first = Nd4j.rand(new long[] {2, 7}).castTo(DataType.DOUBLE);
        INDArray mmul = first.mmul(tad);
        INDArray mmulCopy = first.mmul(copy);

        assertEquals(mmul, mmulCopy);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTADMMulLeadingOne(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);
        val shape = new long[] {1, 5, 7};
        INDArray arr = Nd4j.rand(shape).castTo(DataType.DOUBLE);

        INDArray tad = arr.tensorAlongDimension(0, 1, 2);
        boolean order = Shape.cOrFortranOrder(tad.shape(), tad.stride(), 1);
        assertArrayEquals(tad.shape(), new long[] {5, 7});


        INDArray copy = Nd4j.zeros(5, 7).castTo(DataType.DOUBLE);
        for (int i = 0; i < 5; i++) {
            for (int j = 0; j < 7; j++) {
                copy.putScalar(new long[] {i, j}, tad.getDouble(i, j));
            }
        }

        assertTrue(tad.equals(copy));

        tad = tad.reshape(7, 5);
        copy = copy.reshape(7, 5);
        INDArray first = Nd4j.rand(new long[] {2, 7}).castTo(DataType.DOUBLE);
        INDArray mmul = first.mmul(tad);
        INDArray mmulCopy = first.mmul(copy);

        assertTrue(mmul.equals(mmulCopy));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMmul(Nd4jBackend backend) {
        DataBuffer data = Nd4j.linspace(1, 10, 10, DataType.DOUBLE).data();
        INDArray n = Nd4j.create(data, new long[] {1, 10}).castTo(DataType.DOUBLE);
        INDArray transposed = n.transpose();
        assertEquals(true, n.isRowVector());
        assertEquals(true, transposed.isColumnVector());

        INDArray d = Nd4j.create(n.rows(), n.columns()).castTo(DataType.DOUBLE);
        d.setData(n.data());


        INDArray d3 = Nd4j.create(new double[] {1, 2}).reshape(2, 1);
        INDArray d4 = Nd4j.create(new double[] {3, 4}).reshape(1, 2);
        INDArray resultNDArray = d3.mmul(d4);
        INDArray result = Nd4j.create(new double[][] {{3, 4}, {6, 8}}).castTo(DataType.DOUBLE);
        assertEquals(result, resultNDArray);


        INDArray innerProduct = n.mmul(transposed);

        INDArray scalar = Nd4j.scalar(385.0).reshape(1,1);
        assertEquals(scalar, innerProduct,getFailureMessage(backend));

        INDArray outerProduct = transposed.mmul(n);
        assertEquals(true, Shape.shapeEquals(new long[] {10, 10}, outerProduct.shape()),getFailureMessage(backend));



        INDArray three = Nd4j.create(new double[] {3, 4}).castTo(DataType.DOUBLE);
        INDArray test = Nd4j.create(Nd4j.linspace(1, 30, 30, DataType.DOUBLE).data(), new long[] {3, 5, 2});
        INDArray sliceRow = test.slice(0).getRow(1);
        assertEquals(three, sliceRow,getFailureMessage(backend));

        INDArray twoSix = Nd4j.create(new double[] {2, 6}, new long[] {2, 1}).castTo(DataType.DOUBLE);
        INDArray threeTwoSix = three.mmul(twoSix);

        INDArray sliceRowTwoSix = sliceRow.mmul(twoSix);

        assertEquals(threeTwoSix, sliceRowTwoSix);


        INDArray vectorVector = Nd4j.create(new double[] {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4,
                5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                30, 0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 0, 4, 8, 12, 16, 20, 24, 28, 32,
                36, 40, 44, 48, 52, 56, 60, 0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 0, 6,
                12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90, 0, 7, 14, 21, 28, 35, 42, 49, 56, 63,
                70, 77, 84, 91, 98, 105, 0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 0, 9,
                18, 27, 36, 45, 54, 63, 72, 81, 90, 99, 108, 117, 126, 135, 0, 10, 20, 30, 40, 50, 60, 70, 80,
                90, 100, 110, 120, 130, 140, 150, 0, 11, 22, 33, 44, 55, 66, 77, 88, 99, 110, 121, 132, 143,
                154, 165, 0, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120, 132, 144, 156, 168, 180, 0, 13, 26, 39,
                52, 65, 78, 91, 104, 117, 130, 143, 156, 169, 182, 195, 0, 14, 28, 42, 56, 70, 84, 98, 112, 126,
                140, 154, 168, 182, 196, 210, 0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180, 195, 210,
                225}, new long[] {16, 16}).castTo(DataType.DOUBLE);


        INDArray n1 = Nd4j.create(Nd4j.linspace(0, 15, 16, DataType.DOUBLE).data(), new long[] {1, 16});
        INDArray k1 = n1.transpose();

        INDArray testVectorVector = k1.mmul(n1);
        assertEquals(vectorVector, testVectorVector,getFailureMessage(backend));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMMulMatrixTimesColVector(Nd4jBackend backend) {
        //[1 1 1 1 1; 10 10 10 10 10; 100 100 100 100 100] x [1; 1; 1; 1; 1] = [5; 50; 500]
        INDArray matrix = Nd4j.ones(3, 5).castTo(DataType.DOUBLE);
        matrix.getRow(1).muli(10);
        matrix.getRow(2).muli(100);

        INDArray colVector = Nd4j.ones(5, 1).castTo(DataType.DOUBLE);
        INDArray out = matrix.mmul(colVector);

        INDArray expected = Nd4j.create(new double[] {5, 50, 500}, new long[] {3, 1});
        assertEquals(expected, out);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMMulMixedOrder(Nd4jBackend backend) {
        INDArray first = Nd4j.ones(5, 2).castTo(DataType.DOUBLE);
        INDArray second = Nd4j.ones(2, 3).castTo(DataType.DOUBLE);
        INDArray out = first.mmul(second);
        assertArrayEquals(out.shape(), new long[] {5, 3});
        assertTrue(out.equals(Nd4j.ones(5, 3).muli(2)));
        //Above: OK

        INDArray firstC = Nd4j.create(new long[] {5, 2}, 'c');
        INDArray secondF = Nd4j.create(new long[] {2, 3}, 'f');
        for (int i = 0; i < firstC.length(); i++)
            firstC.putScalar(i, 1.0);
        for (int i = 0; i < secondF.length(); i++)
            secondF.putScalar(i, 1.0);
        assertTrue(first.equals(firstC));
        assertTrue(second.equals(secondF));

        INDArray outCF = firstC.mmul(secondF);
        assertArrayEquals(outCF.shape(), new long[] {5, 3});
        assertEquals(outCF, Nd4j.ones(5, 3).muli(2));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMmulGet(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345L);
        INDArray elevenByTwo = Nd4j.rand(new long[] {11, 2}).castTo(DataType.DOUBLE);
        INDArray twoByEight = Nd4j.rand(new long[] {2, 8}).castTo(DataType.DOUBLE);

        INDArray view = twoByEight.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2));
        INDArray viewCopy = view.dup();
        assertTrue(view.equals(viewCopy));

        INDArray mmul1 = elevenByTwo.mmul(view);
        INDArray mmul2 = elevenByTwo.mmul(viewCopy);

        assertTrue(mmul1.equals(mmul2));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMMulRowColVectorMixedOrder(Nd4jBackend backend) {
        INDArray colVec = Nd4j.ones(5, 1).castTo(DataType.DOUBLE);
        INDArray rowVec = Nd4j.ones(1, 3).castTo(DataType.DOUBLE);
        INDArray out = colVec.mmul(rowVec);
        assertArrayEquals(out.shape(), new long[] {5, 3});
        assertTrue(out.equals(Nd4j.ones(5, 3)));
        //Above: OK

        INDArray colVectorC = Nd4j.create(new long[] {5, 1}, 'c').castTo(DataType.DOUBLE);
        INDArray rowVectorF = Nd4j.create(new long[] {1, 3}, 'f').castTo(DataType.DOUBLE);
        for (int i = 0; i < colVectorC.length(); i++)
            colVectorC.putScalar(i, 1.0);
        for (int i = 0; i < rowVectorF.length(); i++)
            rowVectorF.putScalar(i, 1.0);
        assertTrue(colVec.equals(colVectorC));
        assertTrue(rowVec.equals(rowVectorF));

        INDArray outCF = colVectorC.mmul(rowVectorF);
        assertArrayEquals(outCF.shape(), new long[] {5, 3});
        assertEquals(outCF, Nd4j.ones(5, 3));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMMulRowColVectorMixedOrderLarge(Nd4jBackend backend) {
        INDArray colVectorC = Nd4j.linspace(1, 96, 96, DataType.FLOAT).reshape('c', 96, 1);
        INDArray rowVectorF = Nd4j.linspace(1, 384, 384, DataType.FLOAT).reshape('f', 1, 384);

        boolean originalBlas = Nd4j.getEnvironment().isEnableBlas();
        INDArray expected;
        INDArray actual;
        try {
            Nd4j.getEnvironment().setEnableBlas(false);
            expected = colVectorC.mmul(rowVectorF);

            Nd4j.getEnvironment().setEnableBlas(true);
            actual = colVectorC.mmul(rowVectorF);
        } finally {
            Nd4j.getEnvironment().setEnableBlas(originalBlas);
        }

        assertEquals(expected, actual);
    }

    /**
     * The SVD of random wide, tall and square FLOAT matrices returns, and U diag(s) V^T rebuilds
     * the input, both through divide and conquer (switchNum 16: Jacobi leaves merged by the
     * secular equation) and through one Jacobi leaf (the default switchNum, 128), with full and
     * thin U and V. On CPU the secular-equation root finder cycled forever once float evaluation
     * noise stalled its rational steps, a wide matrix's singular values came out multiplied by its
     * largest |element|, and a thin SVD copied an (n + 1) x n leaf U into an (n + 1) x (n + 1)
     * block and threw.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSvdDivideAndConquerReconstructsInput(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (long[] shape : new long[][] {{96, 384}, {384, 96}, {40, 40}}) {
            long k = Math.min(shape[0], shape[1]);
            for (int switchNum : new int[] {16, Svd.DEFAULT_SWITCHNUM}) {
                for (boolean fullUV : new boolean[] {false, true}) {
                    for (long seed = 1; seed <= 3; seed++) {
                        Nd4j.getRandom().setSeed(seed);
                        INDArray input = Nd4j.randn(DataType.FLOAT, shape);
                        INDArray original = input.dup();
                        INDArray[] usv = Nd4j.exec(new Svd(input, fullUV, true, switchNum));
                        INDArray u = usv[1].get(NDArrayIndex.all(), NDArrayIndex.interval(0, k));
                        INDArray v = usv[2].get(NDArrayIndex.all(), NDArrayIndex.interval(0, k));
                        INDArray rebuilt = u.mulRowVector(usv[0]).mmul(v.transpose());
                        double error = rebuilt.sub(original).norm2Number().doubleValue()
                                / original.norm2Number().doubleValue();
                        double uOrthogonality = u.transpose().mmul(u).sub(Nd4j.eye(k).castTo(DataType.FLOAT))
                                .norm2Number().doubleValue();
                        double vOrthogonality = v.transpose().mmul(v).sub(Nd4j.eye(k).castTo(DataType.FLOAT))
                                .norm2Number().doubleValue();
                        String label = "shape " + shape[0] + "x" + shape[1] + ", switchNum " + switchNum
                                + ", fullUV " + fullUV + ", seed " + seed + ": reconstruction " + error
                                + ", |U'U - I| " + uOrthogonality + ", |V'V - I| " + vOrthogonality
                                + (input.equals(original) ? "" : ", input modified");
                        // Written as !(x < limit) so that a NaN fails: x >= limit is false for NaN.
                        if (!(error < 1e-4) || !(uOrthogonality < 1e-3) || !(vOrthogonality < 1e-3)
                                || !input.equals(original)) {
                            failures.add(label);
                        }
                    }
                }
            }
        }
        assertTrue(failures.isEmpty(), failures.size() + " cases:\n" + String.join("\n", failures));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSvdLargeRectangularFullUV(Nd4jBackend backend) {
        INDArray input = Nd4j.randn(DataType.FLOAT, 96, 384);
        INDArray s = Nd4j.linalg().svd(input, true, true);
        assertArrayEquals(new long[] {96}, s.shape());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSvdLargeRectangularFullUVPreallocatedCOrderV(Nd4jBackend backend) {
        INDArray input = Nd4j.randn(DataType.FLOAT, 96, 384);
        INDArray s = Nd4j.create(DataType.FLOAT, 96);
        INDArray u = Nd4j.create(DataType.FLOAT, 96, 96);
        INDArray v = Nd4j.create(DataType.FLOAT, new long[] {384, 384}, 'c');
        Nd4j.exec(new Svd(input, true, s, u, v));
        assertArrayEquals(new long[] {384, 384}, v.shape());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSvdLargeRectangularFullUVPreallocatedFOrderV(Nd4jBackend backend) {
        INDArray input = Nd4j.randn(DataType.FLOAT, 96, 384);
        INDArray s = Nd4j.create(DataType.FLOAT, 96);
        INDArray u = Nd4j.create(DataType.FLOAT, 96, 96);
        INDArray v = Nd4j.create(DataType.FLOAT, new long[] {384, 384}, 'f');
        Nd4j.exec(new Svd(input, true, s, u, v));
        assertArrayEquals(new long[] {384, 384}, v.shape());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSvdLargeRectangularDescriptorOutputsPreallocated(Nd4jBackend backend) {
        INDArray input = Nd4j.randn(DataType.FLOAT, 96, 384);
        List<DataBuffer> shapes = Nd4j.getExecutioner().calculateOutputShape(new Svd(input, true, true, 16));

        INDArray s = Nd4j.createFromDescriptor(shapes.get(0));
        INDArray u = Nd4j.createFromDescriptor(shapes.get(1));
        INDArray v = Nd4j.createFromDescriptor(shapes.get(2));

        INDArray manualS = Nd4j.create(DataType.FLOAT, 96);
        INDArray manualU = Nd4j.create(DataType.FLOAT, 96, 96);
        INDArray manualV = Nd4j.create(DataType.FLOAT, 384, 384);

        assertArrayEquals(manualS.shape(), s.shape());
        assertArrayEquals(manualU.shape(), u.shape());
        assertArrayEquals(manualV.shape(), v.shape());
        assertArrayEquals(manualS.stride(), s.stride());
        assertArrayEquals(manualU.stride(), u.stride());
        assertArrayEquals(manualV.stride(), v.stride());
        assertEquals(manualS.data().length(), s.data().length());
        assertEquals(manualU.data().length(), u.data().length());
        assertEquals(manualV.data().length(), v.data().length());
        assertEquals(manualS.ordering(), s.ordering());
        assertEquals(manualU.ordering(), u.ordering());
        assertEquals(manualV.ordering(), v.ordering());

        Nd4j.exec(new Svd(input, true, s, u, v));
        assertArrayEquals(new long[] {384, 384}, v.shape());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSvdLargeRectangularDescriptorOutputsPreallocatedWithShapeOverride(Nd4jBackend backend) throws Exception {
        INDArray input = Nd4j.randn(DataType.FLOAT, 96, 384);
        List<DataBuffer> shapes = Nd4j.getExecutioner().calculateOutputShape(new Svd(input, true, true, 16));

        INDArray s = Nd4j.createFromDescriptor(shapes.get(0));
        INDArray u = Nd4j.createFromDescriptor(shapes.get(1));
        INDArray v = Nd4j.createFromDescriptor(shapes.get(2));
        Svd op = new Svd(input, true, s, u, v);

        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            op.setupOpContextFromCustomOp(ctx);
            ctx.shapeFunctionOverride(true);
            Nd4j.getExecutioner().exec(op, ctx);
        }

        assertArrayEquals(new long[] {384, 384}, v.shape());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSvdLargeRectangularManualOutputsPreallocatedWithShapeOverride(Nd4jBackend backend) throws Exception {
        INDArray input = Nd4j.randn(DataType.FLOAT, 96, 384);
        INDArray s = Nd4j.create(DataType.FLOAT, 96);
        INDArray u = Nd4j.create(DataType.FLOAT, 96, 96);
        INDArray v = Nd4j.create(DataType.FLOAT, 384, 384);
        Svd op = new Svd(input, true, s, u, v);

        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            op.setupOpContextFromCustomOp(ctx);
            ctx.shapeFunctionOverride(true);
            Nd4j.getExecutioner().exec(op, ctx);
        }

        assertArrayEquals(new long[] {384, 384}, v.shape());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSvdLargeRectangularAutoOutputsReusedOpFreshContext(Nd4jBackend backend) throws Exception {
        INDArray input = Nd4j.randn(DataType.FLOAT, 96, 384);
        Svd op = new Svd(input, true, true, 16);
        boolean shapeOverride;

        try (OpContext shapeCtx = Nd4j.getExecutioner().buildContext()) {
            op.setupOpContextFromCustomOp(shapeCtx);
            shapeOverride = op.initializeOutputs(shapeCtx);
        }

        try (OpContext execCtx = Nd4j.getExecutioner().buildContext()) {
            DefaultOpExecutioner.initOpContext(op, shapeOverride, execCtx);
            Nd4j.getExecutioner().exec(op, execCtx);
        }

        assertArrayEquals(new long[] {384, 384}, op.getOutputArgument(2).shape());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSvdLargeRectangularLateOutputBindingFreshOp(Nd4jBackend backend) throws Exception {
        INDArray input = Nd4j.randn(DataType.FLOAT, 96, 384);
        INDArray s = Nd4j.create(DataType.FLOAT, 96);
        INDArray u = Nd4j.create(DataType.FLOAT, 96, 96);
        INDArray v = Nd4j.create(DataType.FLOAT, 384, 384);
        Svd op = new Svd(input, true, true, 16);
        op.addOutputArgument(s, u, v);

        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            DefaultOpExecutioner.initOpContext(op, true, ctx);
            Nd4j.getExecutioner().exec(op, ctx);
        }

        assertArrayEquals(new long[] {384, 384}, v.shape());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSvdLargeRectangularFullUVAutoOutputsRawOp(Nd4jBackend backend) {
        INDArray input = Nd4j.randn(DataType.FLOAT, 96, 384);
        INDArray[] out = Nd4j.exec(new Svd(input, true, true, 16));
        try {
            assertArrayEquals(new long[] {96}, out[0].shape());
            assertArrayEquals(new long[] {96, 96}, out[1].shape());
            assertArrayEquals(new long[] {384, 384}, out[2].shape());
        } finally {
            out[1].close();
            out[2].close();
        }
    }

    static Stream<Arguments> svdInputOwnershipCases() {
        return configs().flatMap(config -> {
            Stream.Builder<Arguments> cases = Stream.builder();
            for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
                for (int[] shape : new int[][]{{7, 5}, {5, 7}}) {
                    for (String layout : new String[]{"c", "f", "offset", "stepped"}) {
                        for (boolean computeUv : new boolean[]{false, true}) {
                            cases.add(Arguments.of(config.get()[0], dtype, shape[0], shape[1], layout, computeUv));
                        }
                    }
                }
            }
            return cases.build();
        });
    }

    @ParameterizedTest(name = "{0} dtype={1} shape=[{2},{3}] layout={4} computeUv={5}")
    @MethodSource("svdInputOwnershipCases")
    public void testSvdPreservesInput(Nd4jBackend backend, DataType dtype, int rows, int cols,
                                      String layout, boolean computeUv) {
        INDArray parent = null;
        INDArray input;
        if (layout.equals("offset") || layout.equals("stepped")) {
            parent = Nd4j.randn(dtype, 2 * rows + 2, 2 * cols + 2);
            int step = layout.equals("stepped") ? 2 : 1;
            input = parent.get(NDArrayIndex.interval(1, step, 1 + step * rows),
                    NDArrayIndex.interval(1, step, 1 + step * cols));
        } else {
            input = Nd4j.randn(dtype, rows, cols).dup(layout.charAt(0));
        }
        INDArray expected = input.dup('c');
        INDArray expectedParent = parent == null ? null : parent.dup('c');
        try {
            for (int execution = 0; execution < 2; execution++) {
                INDArray[] result = Nd4j.exec(new Svd(input, false, computeUv, 16));
                try (INDArray actual = input.dup('c')) {
                    // A device-side duplicate observes writes even if a solver forgot to invalidate
                    // the caller's primary-buffer cache when modifying its device allocation.
                    assertTrue(expected.equalsWithEps(actual, 0), "SVD modified input on execution " + execution);
                } finally {
                    for (INDArray out : result) out.close();
                }
                if (parent != null) {
                    try (INDArray actualParent = parent.dup('c')) {
                        assertTrue(expectedParent.equalsWithEps(actualParent, 0), "SVD modified view backing storage");
                    }
                }
            }
        } finally {
            expected.close();
            if (expectedParent != null) expectedParent.close();
            if (parent != null) parent.close();
            else input.close();
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSvdMixedOutputOrders(Nd4jBackend backend) {
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            for (int[] shape : new int[][]{{7, 5}, {5, 7}}) {
                for (char uOrder : new char[]{'c', 'f'}) {
                    for (boolean fullUv : new boolean[]{false, true}) {
                        int rows = shape[0], cols = shape[1], k = Math.min(rows, cols);
                        try (INDArray input = Nd4j.randn(dtype, rows, cols);
                             INDArray expected = input.dup('c');
                             INDArray s = Nd4j.create(dtype, k);
                             INDArray u = Nd4j.create(dtype, new long[]{rows, fullUv ? rows : k}, uOrder);
                             INDArray v = Nd4j.create(dtype, new long[]{cols, fullUv ? cols : k}, uOrder == 'c' ? 'f' : 'c')) {
                            Nd4j.exec(new Svd(input, fullUv, s, u, v));
                            INDArray uk = u.get(NDArrayIndex.all(), NDArrayIndex.interval(0, k));
                            INDArray vk = v.get(NDArrayIndex.all(), NDArrayIndex.interval(0, k));
                            try (INDArray reconstructed = uk.mulRowVector(s).mmul(vk.transpose())) {
                                double tolerance = (dtype == DataType.FLOAT ? 1e-4 : 1e-8) * s.getDouble(0);
                                assertTrue(expected.equalsWithEps(reconstructed, tolerance),
                                        "SVD failed with mixed output orders for " + dtype + Arrays.toString(shape)
                                                + " uOrder=" + uOrder + " fullUv=" + fullUv);
                            }
                        }
                    }
                }
            }
        }
    }

    /**
     * Value-level check of the divide-and-conquer SVD (cols > switchNum) in both orientations.
     * A wide matrix (cols > rows) is factored through its transpose; that path must normalise by
     * max|A| exactly like the tall path, because the singular values are rescaled by max|A| at
     * the end. A and A^T share their singular values, sum(s^2) is ||A||_F^2, and both the thin
     * and the full factors must be orthonormal and reconstruct A. The shapes cover a bidiagonal
     * size handled by one Jacobi block (12), sizes that recurse and merge once (24, 30), and a
     * size whose merges nest several levels deep (70), tall and wide. Entries are scaled well away
     * from 1 so a missing normalisation cannot cancel out.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSvdDivideAndConquerValuesBothOrientations(Nd4jBackend backend) {
        long[][] shapes = {{12, 40}, {60, 24}, {30, 70}, {150, 70}, {70, 150}};
        for (long[] shape : shapes) {
            Nd4j.getRandom().setSeed(12345);
            INDArray a = Nd4j.randn(DataType.DOUBLE, shape).muli(7.0);
            INDArray aT = a.transpose().dup('c');
            long k = Math.min(shape[0], shape[1]);

            String label = Arrays.toString(shape);

            INDArray s = Nd4j.exec(new Svd(a, false, false, 16))[0];
            INDArray sT = Nd4j.exec(new Svd(aT, false, false, 16))[0];
            assertArrayEquals(new long[] {k}, s.shape());
            assertEquals(sT, s, "singular values of A and A^T differ for shape " + label);

            double frobSq = a.mul(a).sumNumber().doubleValue();
            double sSq = s.mul(s).sumNumber().doubleValue();
            assertEquals(frobSq, sSq, 1e-8 * frobSq, "sum(s^2) != ||A||_F^2 for shape " + label);

            // Thin factors from the same divide-and-conquer path (cols > switchNum 16).
            INDArray[] factors = Nd4j.exec(new Svd(a, false, true, 16));
            INDArray su = factors[0];
            INDArray u = factors[1];
            INDArray v = factors[2];
            assertArrayEquals(new long[] {shape[0], k}, u.shape());
            assertArrayEquals(new long[] {shape[1], k}, v.shape());
            assertEquals(s, su, "singular values differ between computeUv=false and computeUv=true for shape " + label);
            double reconstructionEps = 1e-8 * a.amaxNumber().doubleValue();
            assertOrthonormalColumns(u, "thin U for shape " + label);
            assertOrthonormalColumns(v, "thin V for shape " + label);
            INDArray reconstructed = u.mulRowVector(su).mmul(v.transpose());
            assertTrue(reconstructed.equalsWithEps(a, reconstructionEps),
                    "U diag(s) V^T does not reconstruct A for shape " + label);

            // Full factors: square orthogonal U [rows, rows] and V [cols, cols]; their first k
            // columns are the thin factors' column space and reconstruct A with s.
            INDArray[] full = Nd4j.exec(new Svd(a, true, true, 16));
            INDArray sf = full[0];
            INDArray uf = full[1];
            INDArray vf = full[2];
            assertArrayEquals(new long[] {shape[0], shape[0]}, uf.shape());
            assertArrayEquals(new long[] {shape[1], shape[1]}, vf.shape());
            assertEquals(s, sf, "singular values differ between thin and full factors for shape " + label);
            assertOrthonormalColumns(uf, "full U for shape " + label);
            assertOrthonormalColumns(vf, "full V for shape " + label);
            INDArray ufk = uf.get(NDArrayIndex.all(), NDArrayIndex.interval(0, k));
            INDArray vfk = vf.get(NDArrayIndex.all(), NDArrayIndex.interval(0, k));
            INDArray reconstructedFull = ufk.mulRowVector(sf).mmul(vfk.transpose());
            assertTrue(reconstructedFull.equalsWithEps(a, reconstructionEps),
                    "full U diag(s) V^T does not reconstruct A for shape " + label);
        }
    }

    /**
     * Float divide-and-conquer SVD, including the 96x384 case whose secular-equation bisection
     * never terminated: the bracket end next to the shift pole was min_positive&lt;float&gt;() == 0,
     * the secular function evaluated at the pole returned an infinity of the wrong sign, and the
     * bracket shrank into subnormals where the midpoint rounds onto an endpoint. Singular values
     * must match the double factorisation of the same matrix to float accuracy, and the full
     * factors must be orthonormal and reconstruct A, tall and wide.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSvdDivideAndConquerFloatValues(Nd4jBackend backend) {
        long[][] shapes = {{96, 384}, {384, 96}, {12, 40}, {60, 24}, {30, 70}, {150, 70}, {70, 150}};
        for (long[] shape : shapes) {
            Nd4j.getRandom().setSeed(12345);
            INDArray a = Nd4j.randn(DataType.FLOAT, shape);
            long k = Math.min(shape[0], shape[1]);
            String label = Arrays.toString(shape);

            INDArray reference = Nd4j.exec(new Svd(a.castTo(DataType.DOUBLE), false, false, 16))[0];
            double sMax = reference.getDouble(0);

            INDArray[] full = Nd4j.exec(new Svd(a, true, true, 16));
            INDArray s = full[0];
            INDArray u = full[1];
            INDArray v = full[2];
            assertEquals(DataType.FLOAT, s.dataType());
            assertArrayEquals(new long[] {k}, s.shape());
            assertArrayEquals(new long[] {shape[0], shape[0]}, u.shape());
            assertArrayEquals(new long[] {shape[1], shape[1]}, v.shape());
            assertTrue(s.castTo(DataType.DOUBLE).equalsWithEps(reference, 1e-4 * sMax),
                    "float singular values differ from the double factorisation for shape " + label);
            assertOrthonormalColumns(u, 1e-4, "full float U for shape " + label);
            assertOrthonormalColumns(v, 1e-4, "full float V for shape " + label);
            INDArray uk = u.get(NDArrayIndex.all(), NDArrayIndex.interval(0, k));
            INDArray vk = v.get(NDArrayIndex.all(), NDArrayIndex.interval(0, k));
            INDArray reconstructed = uk.mulRowVector(s).mmul(vk.transpose());
            assertTrue(reconstructed.equalsWithEps(a, 1e-4 * sMax),
                    "float U diag(s) V^T does not reconstruct A for shape " + label);
        }
    }

    /**
     * sqrtm runs through the real Schur decomposition, which returns T = 0, U = I when max|a| is
     * below the smallest normal number. For float that threshold was min_positive&lt;float&gt;() == 0,
     * so the zero matrix was not caught and was scaled by 1/0. The square root of the zero matrix
     * is zero, and the square root of an SPD matrix squares back to it, in float and double.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSqrtmZeroAndSpdMatrices(Nd4jBackend backend) {
        for (DataType dataType : new DataType[] {DataType.FLOAT, DataType.DOUBLE}) {
            INDArray zero = Nd4j.zeros(dataType, 4, 4);
            INDArray zeroRoot = Nd4j.exec(new SqrtM(zero))[0];
            assertEquals(zero, zeroRoot, "sqrtm of the zero matrix for " + dataType);

            Nd4j.getRandom().setSeed(12345);
            INDArray b = Nd4j.randn(dataType, 5, 5);
            INDArray spd = b.mmul(b.transpose()).addi(Nd4j.eye(5).castTo(dataType));
            INDArray root = Nd4j.exec(new SqrtM(spd))[0];
            double eps = dataType == DataType.FLOAT ? 1e-4 : 1e-10;
            assertTrue(root.mmul(root).equalsWithEps(spd, eps * spd.amaxNumber().doubleValue()),
                    "sqrtm(A)^2 does not reproduce A for " + dataType);
        }
    }

    /**
     * sqrtm of a matrix with complex eigenvalues: its real Schur form has 2x2 diagonal blocks next
     * to 1x1 blocks, which exercises every off-diagonal case of the quasi-triangular solve
     * (1x1/1x1, 2x2/1x1, 1x1/2x2 and 2x2/2x2). The eigenvalues 2 +- i, 4 and 3 +- 0.5i have
     * positive real parts, so the principal square root exists and squares back to A.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSqrtmComplexEigenvalueBlocks(Nd4jBackend backend) {
        double[][] quasiTriangular = {
                {2.0, -1.0, 0.3, 0.1, 0.2},
                {1.0, 2.0, 0.2, 0.0, 0.1},
                {0.0, 0.0, 4.0, 0.1, 0.3},
                {0.0, 0.0, 0.0, 3.0, -0.5},
                {0.0, 0.0, 0.0, 0.5, 3.0}};
        for (DataType dataType : new DataType[] {DataType.FLOAT, DataType.DOUBLE}) {
            INDArray blocks = Nd4j.createFromArray(quasiTriangular).castTo(dataType);
            // A = Q B Q^T with the Householder reflection Q = I - 2 w w^T / (w^T w)
            Nd4j.getRandom().setSeed(12345);
            INDArray w = Nd4j.randn(dataType, 5, 1);
            INDArray q = Nd4j.eye(5).castTo(dataType)
                    .subi(w.mmul(w.transpose()).muli(2.0 / w.mul(w).sumNumber().doubleValue()));
            INDArray a = q.mmul(blocks).mmul(q.transpose());

            INDArray root = Nd4j.exec(new SqrtM(a))[0];
            double eps = dataType == DataType.FLOAT ? 1e-4 : 1e-10;
            assertTrue(root.mmul(root).equalsWithEps(a, eps * a.amaxNumber().doubleValue()),
                    "sqrtm(A)^2 does not reproduce A with complex eigenvalues for " + dataType);
        }
    }

    /**
     * One-sided Jacobi SVD (switchNum at least the number of columns): tall, wide and square, C
     * and F order, thin and full factors, float and double. The plane rotations are applied in
     * place through the arrays' strides, so the F-order factors must be as accurate as the C-order
     * ones. Singular values must agree with the double divide-and-conquer factorisation of the same
     * matrix, and the factors must be orthonormal and reconstruct A.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSvdJacobiValues(Nd4jBackend backend) {
        long[][] shapes = {{150, 70}, {70, 150}, {40, 40}, {33, 17}};
        for (long[] shape : shapes) {
            for (DataType dataType : new DataType[] {DataType.DOUBLE, DataType.FLOAT}) {
                for (char order : new char[] {'c', 'f'}) {
                    for (boolean fullUv : new boolean[] {false, true}) {
                        Nd4j.getRandom().setSeed(12345);
                        INDArray a = Nd4j.randn(dataType, shape).muli(7.0).dup(order);
                        long k = Math.min(shape[0], shape[1]);
                        String label = Arrays.toString(shape) + " " + dataType + " order=" + order + " fullUv=" + fullUv;

                        INDArray reference = Nd4j.exec(new Svd(a.castTo(DataType.DOUBLE), false, false, 16))[0];
                        double sMax = reference.getDouble(0);
                        double eps = dataType == DataType.FLOAT ? 1e-4 : 1e-11;

                        INDArray[] factors = Nd4j.exec(new Svd(a, fullUv, true, 1024));
                        INDArray s = factors[0];
                        INDArray u = factors[1];
                        INDArray v = factors[2];
                        assertEquals(dataType, s.dataType());
                        assertArrayEquals(new long[] {shape[0], fullUv ? shape[0] : k}, u.shape());
                        assertArrayEquals(new long[] {shape[1], fullUv ? shape[1] : k}, v.shape());
                        assertTrue(s.castTo(DataType.DOUBLE).equalsWithEps(reference, eps * sMax),
                                "Jacobi singular values differ from divide-and-conquer for " + label);
                        assertOrthonormalColumns(u, dataType == DataType.FLOAT ? 1e-4 : 1e-10, "Jacobi U for " + label);
                        assertOrthonormalColumns(v, dataType == DataType.FLOAT ? 1e-4 : 1e-10, "Jacobi V for " + label);
                        INDArray uk = u.get(NDArrayIndex.all(), NDArrayIndex.interval(0, k));
                        INDArray vk = v.get(NDArrayIndex.all(), NDArrayIndex.interval(0, k));
                        INDArray reconstructed = uk.mulRowVector(s).mmul(vk.transpose());
                        assertTrue(reconstructed.equalsWithEps(a, eps * sMax),
                                "Jacobi U diag(s) V^T does not reconstruct A for " + label);
                    }
                }
            }
        }
    }

    private static void assertOrthonormalColumns(INDArray q, String label) {
        assertOrthonormalColumns(q, 1e-10, label);
    }

    private static void assertOrthonormalColumns(INDArray q, double eps, String label) {
        INDArray gram = q.transpose().mmul(q);
        INDArray identity = Nd4j.eye(q.size(1)).castTo(q.dataType());
        assertTrue(gram.equalsWithEps(identity, eps), label + " does not have orthonormal columns");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMMulFTimesC(Nd4jBackend backend) {
        int nRows = 3;
        int nCols = 3;
        Random r = new Random(12345);

        INDArray arrC = Nd4j.create(new long[] {nRows, nCols}, 'c').castTo(DataType.DOUBLE);
        INDArray arrF = Nd4j.create(new long[] {nRows, nCols}, 'f').castTo(DataType.DOUBLE);
        INDArray arrC2 = Nd4j.create(new long[] {nRows, nCols}, 'c').castTo(DataType.DOUBLE);
        for (int i = 0; i < nRows; i++) {
            for (int j = 0; j < nCols; j++) {
                double rv = r.nextDouble();
                arrC.putScalar(new long[] {i, j}, rv);
                arrF.putScalar(new long[] {i, j}, rv);
                arrC2.putScalar(new long[] {i, j}, r.nextDouble());
            }
        }
        assertTrue(arrF.equals(arrC));

        INDArray fTimesC = arrF.mmul(arrC2);
        INDArray cTimesC = arrC.mmul(arrC2);

        assertEquals(fTimesC, cTimesC);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMMulColVectorRowVectorMixedOrder(Nd4jBackend backend) {
        INDArray colVec = Nd4j.ones(5, 1).castTo(DataType.DOUBLE);
        INDArray rowVec = Nd4j.ones(1, 5).castTo(DataType.DOUBLE);
        INDArray out = rowVec.mmul(colVec);
        assertArrayEquals(new long[] {1, 1}, out.shape());
        assertTrue(out.equals(Nd4j.ones(1, 1).muli(5)));

        INDArray colVectorC = Nd4j.create(new long[] {5, 1}, 'c');
        INDArray rowVectorF = Nd4j.create(new long[] {1, 5}, 'f');
        for (int i = 0; i < colVectorC.length(); i++)
            colVectorC.putScalar(i, 1.0);
        for (int i = 0; i < rowVectorF.length(); i++)
            rowVectorF.putScalar(i, 1.0);
        assertTrue(colVec.equals(colVectorC));
        assertTrue(rowVec.equals(rowVectorF));

        INDArray outCF = rowVectorF.mmul(colVectorC);
        assertArrayEquals(outCF.shape(), new long[] {1, 1});
        assertTrue(outCF.equals(Nd4j.ones(1, 1).muli(5)));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void mmulToScalar(Nd4jBackend backend) {
        final INDArray arr1 = Nd4j.create(new float[] {1,2,3}).reshape(1,3);
        final INDArray arr2 = arr1.reshape(3,1);
        assertEquals( DataType.FLOAT, arr1.mmul(arr2).dataType(),"Incorrect type!");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMatMul1(Nd4jBackend backend) {
        val x = 2;
        val A1 = 3;
        val A2 = 4;
        val B1 = 4;
        val B2 = 3;

        val a = Nd4j.linspace(1, x * A1 * A2, x * A1 * A2, DataType.DOUBLE).reshape(x, A1, A2);
        val b = Nd4j.linspace(1, x * B1 * B2, x * B1 * B2, DataType.DOUBLE).reshape(x, B1, B2);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testGemmStrides(Nd4jBackend backend) {
        // 4x5 matrix from arange(20)
        final INDArray X = Nd4j.arange(20).reshape(4,5);
        for (int i=0; i<5; i++){
            // Get i-th column vector
            final INDArray xi = X.get(NDArrayIndex.all(), NDArrayIndex.point(i));
            // Build outer product
            val trans = xi;
            final INDArray outerProduct = xi.mmul(trans);
            // Build outer product from duplicated column vectors
            final INDArray outerProductDuped = xi.dup().mmul(xi.dup());
            // Matrices should equal
            assertEquals(outerProductDuped, outerProduct);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMatmul_128by256(Nd4jBackend backend) {
        val mA = Nd4j.create(128, 156).assign(1.0f);
        val mB = Nd4j.create(156, 256).assign(1.0f);

        val mC = Nd4j.create(128, 256);
        val mE = Nd4j.create(128, 256).assign(156.0f);
        val mL = mA.mmul(mB);

        val op = DynamicCustomOp.builder("matmul")
                .addInputs(mA, mB)
                .addOutputs(mC)
                .build();

        Nd4j.getExecutioner().exec(op);

        assertEquals(mE, mC);
    }

    /*
        Analog of this TF code:
         a = tf.constant([], shape=[0,1])
         b = tf.constant([], shape=[1, 0])
         c = tf.matmul(a, b)
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMatmul_Empty(Nd4jBackend backend) {
        val mA = Nd4j.create(0,1);
        val mB = Nd4j.create(1,0);
        val mC = Nd4j.create(0,0);

        val op = DynamicCustomOp.builder("matmul")
                .addInputs(mA, mB)
                .addOutputs(mC)
                .build();

        Nd4j.getExecutioner().exec(op);
        assertEquals(Nd4j.create(0,0), mC);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMatmul_Empty1(Nd4jBackend backend) {
        val mA = Nd4j.create(1,0, 4);
        val mB = Nd4j.create(1,4, 0);
        val mC = Nd4j.create(1,0, 0);

        val op = DynamicCustomOp.builder("mmul")
                .addInputs(mA, mB)
                .addOutputs(mC)
                .addIntegerArguments(0,0)
                .build();

        Nd4j.getExecutioner().exec(op);
        assertEquals(Nd4j.create(1,0,0), mC);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMmulViews_1(Nd4jBackend backend) {
        val arrayX = Nd4j.linspace(1, 27, 27, DataType.DOUBLE).reshape(3, 3, 3);

        val arrayA = Nd4j.linspace(1, 9, 9, DataType.DOUBLE).reshape(3, 3);

        val arrayB = arrayX.dup('f');

        val arraya = arrayX.slice(0);
        val arrayb = arrayB.slice(0);

        val exp = arrayA.mmul(arrayA);

        assertEquals(exp, arraya.mmul(arrayA));
        assertEquals(exp, arraya.mmul(arraya));

        assertEquals(exp, arrayb.mmul(arrayb));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSomething_1(Nd4jBackend backend) {
        val arrayX = Nd4j.create(128, 128, 'f');
        val arrayY = Nd4j.create(128, 128, 'f');
        val arrayZ = Nd4j.create(128, 128, 'f');

        int iterations = 100;
        // warmup
        for (int e = 0; e < 10; e++)
            arrayX.addi(arrayY);

        for (int e = 0; e < iterations; e++) {
            val c = new GemmParams(arrayX, arrayY, arrayZ);
        }

        val tS = System.nanoTime();
        for (int e = 0; e < iterations; e++) {
            arrayX.mmuli(arrayY, arrayZ);
        }

        val tE = System.nanoTime();

        log.info("Average time: {}", ((tE - tS) / iterations));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testINDArrayMmulWithTranspose(){
        Nd4j.getRandom().setSeed(12345);
        INDArray a = Nd4j.rand(2,5).castTo(DataType.DOUBLE);
        INDArray b = Nd4j.rand(5,3).castTo(DataType.DOUBLE);
        INDArray exp = a.mmul(b);
        Nd4j.getExecutioner().commit();

        exp = exp.transpose();

        INDArray act = a.mmul(b, MMulTranspose.builder().transposeResult(true).build());

        assertEquals(exp, act);

        a = Nd4j.rand(5,2).castTo(DataType.DOUBLE);
        b = Nd4j.rand(5,3).castTo(DataType.DOUBLE);
        exp = a.transpose().mmul(b);
        act = a.mmul(b, MMulTranspose.builder().transposeA(true).build());
        assertEquals(exp, act);

        a = Nd4j.rand(2,5).castTo(DataType.DOUBLE);
        b = Nd4j.rand(3,5).castTo(DataType.DOUBLE);
        exp = a.mmul(b.transpose());
        act = a.mmul(b, MMulTranspose.builder().transposeB(true).build());
        assertEquals(exp, act);

        a = Nd4j.rand(5,2).castTo(DataType.DOUBLE);
        b = Nd4j.rand(3,5).castTo(DataType.DOUBLE);
        exp = a.transpose().mmul(b.transpose());
        act = a.mmul(b, MMulTranspose.builder().transposeA(true).transposeB(true).build());
        assertEquals(exp, act);

        a = Nd4j.rand(5,2).castTo(DataType.DOUBLE);
        b = Nd4j.rand(3,5).castTo(DataType.DOUBLE);
        exp = a.transpose().mmul(b.transpose()).transpose();
        act = a.mmul(b, MMulTranspose.builder().transposeA(true).transposeB(true).transposeResult(true).build());
        assertEquals(exp, act);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testConv2DBackpropOiYxExactGradients(Nd4jBackend backend) {
        int batch = 32;
        int inputHeight = 28;
        int inputWidth = 28;
        int outputChannels = 3;
        int kernelHeight = 2;
        int kernelWidth = 2;
        int outputHeight = 27;
        int outputWidth = 27;
        float expectedGradient = batch * outputHeight * outputWidth;

        INDArray input = Nd4j.ones(DataType.FLOAT, batch, 1, inputHeight, inputWidth);
        INDArray weights = Nd4j.zeros(DataType.FLOAT, outputChannels, 1, kernelHeight, kernelWidth);
        INDArray bias = Nd4j.zeros(DataType.FLOAT, outputChannels);
        INDArray delta = Nd4j.ones(DataType.FLOAT, batch, outputChannels, outputHeight, outputWidth);
        INDArray gradInput = Nd4j.zerosLike(input);
        INDArray gradWeights = Nd4j.zerosLike(weights);
        INDArray gradBias = Nd4j.zerosLike(bias);

        Conv2DConfig config = Conv2DConfig.builder()
                .kH(kernelHeight).kW(kernelWidth)
                .sH(1).sW(1)
                .pH(0).pW(0)
                .dH(1).dW(1)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NCHW)
                .weightsFormat(WeightsFormat.OIYX)
                .build();
        Conv2DDerivative op = Conv2DDerivative.derivativeBuilder()
                .config(config)
                .build();
        op.addInputArgument(input, weights, bias, delta);
        op.addOutputArgument(gradInput, gradWeights, gradBias);
        Nd4j.getExecutioner().exec(op);

        assertEquals(Nd4j.valueArrayOf(gradBias.shape(), expectedGradient), gradBias,
                "Every bias gradient must sum the full all-ones minibatch");
        assertEquals(Nd4j.zerosLike(input), gradInput,
                "Zero weights must produce a zero input gradient");
        assertEquals(Nd4j.valueArrayOf(gradWeights.shape(), expectedGradient), gradWeights,
                "Every OIYX kernel gradient must sum the full all-ones minibatch");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testConv2DBackpropOiYxExactGradientsWithoutBias(Nd4jBackend backend) {
        int batch = 32;
        int inputHeight = 28;
        int inputWidth = 28;
        int outputChannels = 3;
        int kernelHeight = 2;
        int kernelWidth = 2;
        int outputHeight = 27;
        int outputWidth = 27;
        float expectedGradient = batch * outputHeight * outputWidth;

        INDArray input = Nd4j.ones(DataType.FLOAT, batch, 1, inputHeight, inputWidth);
        INDArray weights = Nd4j.zeros(DataType.FLOAT, outputChannels, 1, kernelHeight, kernelWidth);
        INDArray delta = Nd4j.ones(DataType.FLOAT, batch, outputChannels, outputHeight, outputWidth);
        INDArray gradInput = Nd4j.zerosLike(input);
        INDArray gradWeights = Nd4j.zerosLike(weights);

        Conv2DConfig config = Conv2DConfig.builder()
                .kH(kernelHeight).kW(kernelWidth)
                .sH(1).sW(1)
                .pH(0).pW(0)
                .dH(1).dW(1)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NCHW)
                .weightsFormat(WeightsFormat.OIYX)
                .build();
        Conv2DDerivative op = Conv2DDerivative.derivativeBuilder()
                .config(config)
                .build();
        op.addInputArgument(input, weights, delta);
        op.addOutputArgument(gradInput, gradWeights);
        Nd4j.getExecutioner().exec(op);

        assertEquals(Nd4j.zerosLike(input), gradInput,
                "Zero weights must produce a zero input gradient without bias");
        assertEquals(Nd4j.valueArrayOf(gradWeights.shape(), expectedGradient), gradWeights,
                "Every OIYX kernel gradient must be exact without the optional bias path");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testConv2DBackpropAllWeightFormatsExactGradients(Nd4jBackend backend) {
        int batch = 2;
        int inputChannels = 2;
        int outputChannels = 3;
        int inputHeight = 3;
        int inputWidth = 4;
        int kernelHeight = 2;
        int kernelWidth = 3;
        int outputHeight = 2;
        int outputWidth = 2;
        int sampleCount = batch * outputHeight * outputWidth;
        float[] inputValues = {1.0f, 2.0f};
        float[] deltaValues = {3.0f, 5.0f, 7.0f};

        INDArray input = Nd4j.concat(1,
                Nd4j.valueArrayOf(new long[]{batch, 1, inputHeight, inputWidth}, inputValues[0]),
                Nd4j.valueArrayOf(new long[]{batch, 1, inputHeight, inputWidth}, inputValues[1]));
        INDArray delta = Nd4j.concat(1,
                Nd4j.valueArrayOf(new long[]{batch, 1, outputHeight, outputWidth}, deltaValues[0]),
                Nd4j.valueArrayOf(new long[]{batch, 1, outputHeight, outputWidth}, deltaValues[1]),
                Nd4j.valueArrayOf(new long[]{batch, 1, outputHeight, outputWidth}, deltaValues[2]));

        WeightsFormat[] formats = {
                WeightsFormat.YXIO, WeightsFormat.OIYX, WeightsFormat.OYXI};
        long[][] weightShapes = {
                {kernelHeight, kernelWidth, inputChannels, outputChannels},
                {outputChannels, inputChannels, kernelHeight, kernelWidth},
                {outputChannels, kernelHeight, kernelWidth, inputChannels}};

        for (int formatIndex = 0; formatIndex < formats.length; formatIndex++) {
            WeightsFormat format = formats[formatIndex];
            INDArray weights = Nd4j.zeros(DataType.FLOAT, weightShapes[formatIndex]);
            INDArray bias = Nd4j.zeros(DataType.FLOAT, outputChannels);
            INDArray gradInput = Nd4j.zerosLike(input);
            INDArray gradWeights = Nd4j.zerosLike(weights);
            INDArray gradBias = Nd4j.zerosLike(bias);

            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(kernelHeight).kW(kernelWidth)
                    .sH(1).sW(1)
                    .pH(0).pW(0)
                    .dH(1).dW(1)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(Conv2DConfig.NCHW)
                    .weightsFormat(format)
                    .build();
            Conv2DDerivative op = Conv2DDerivative.derivativeBuilder()
                    .config(config)
                    .build();
            op.addInputArgument(input, weights, bias, delta);
            op.addOutputArgument(gradInput, gradWeights, gradBias);
            Nd4j.getExecutioner().exec(op);

            INDArray expectedWeights = Nd4j.zerosLike(weights);
            for (int outputChannel = 0; outputChannel < outputChannels; outputChannel++) {
                for (int inputChannel = 0; inputChannel < inputChannels; inputChannel++) {
                    float expected = sampleCount * inputValues[inputChannel]
                            * deltaValues[outputChannel];
                    for (int kernelRow = 0; kernelRow < kernelHeight; kernelRow++) {
                        for (int kernelColumn = 0; kernelColumn < kernelWidth; kernelColumn++) {
                            long[] index;
                            if (format == WeightsFormat.YXIO) {
                                index = new long[]{kernelRow, kernelColumn, inputChannel, outputChannel};
                            } else if (format == WeightsFormat.OIYX) {
                                index = new long[]{outputChannel, inputChannel, kernelRow, kernelColumn};
                            } else {
                                index = new long[]{outputChannel, kernelRow, kernelColumn, inputChannel};
                            }
                            expectedWeights.putScalar(index, expected);
                        }
                    }
                }
            }
            INDArray expectedBias = Nd4j.createFromArray(
                    sampleCount * deltaValues[0],
                    sampleCount * deltaValues[1],
                    sampleCount * deltaValues[2]);

            assertEquals(expectedWeights, gradWeights,
                    "Weight gradients must preserve " + format + " physical axis order");
            assertEquals(expectedBias, gradBias,
                    "Bias gradients must sum every sample for " + format);
            assertEquals(Nd4j.zerosLike(input), gradInput,
                    "Zero weights must produce zero input gradients for " + format);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testConv2DBackpropColumnOperandPipeline(Nd4jBackend backend) {
        int batch = 32;
        int inputHeight = 28;
        int inputWidth = 28;
        int outputChannels = 3;
        int kernelHeight = 2;
        int kernelWidth = 2;
        int outputHeight = 27;
        int outputWidth = 27;
        int sampleCount = batch * outputHeight * outputWidth;
        float expectedGradient = sampleCount;

        INDArray input = Nd4j.ones(DataType.FLOAT, batch, 1, inputHeight, inputWidth);
        INDArray columns = Convolution.im2col(
                input, kernelHeight, kernelWidth, 1, 1, 0, 0, 1, 1, false);
        assertEquals(Nd4j.valueArrayOf(columns.shape(), 1.0f), columns,
                "VALID im2col over an all-ones input must contain only ones");

        INDArray columnView = columns.permute(1, 2, 3, 0, 4, 5);
        INDArray columnMatrix = columnView.dup('c');
        columnMatrix = columnMatrix.reshape(
                'c', kernelHeight * kernelWidth, sampleCount);
        assertEquals(Nd4j.valueArrayOf(columnMatrix.shape(), 1.0f), columnMatrix,
                "Permute/dup/reshape must preserve the all-ones im2col operand");

        INDArray delta = Nd4j.ones(
                DataType.FLOAT, batch, outputChannels, outputHeight, outputWidth);
        INDArray gradOView = delta.permute(1, 0, 2, 3);
        INDArray gradOMatrix = gradOView.dup('c');
        gradOMatrix = gradOMatrix.reshape(
                'c', outputChannels, sampleCount);
        INDArray weightGradientMatrix = Nd4j.zeros(
                DataType.FLOAT, kernelHeight * kernelWidth, outputChannels);
        MMulTranspose transposeB = MMulTranspose.builder().transposeB(true).build();
        Nd4j.getExecutioner().execAndReturn(
                new Mmul(columnMatrix, gradOMatrix, weightGradientMatrix, transposeB));

        assertEquals(
                Nd4j.valueArrayOf(weightGradientMatrix.shape(), expectedGradient),
                weightGradientMatrix,
                "The exact conv2d_bp column operand GEMM must produce 23,328");

        INDArray outputMajorGradientMatrix = Nd4j.zeros(
                DataType.FLOAT, outputChannels, kernelHeight * kernelWidth);
        Nd4j.getExecutioner().execAndReturn(
                new Mmul(gradOMatrix, columnMatrix, outputMajorGradientMatrix, transposeB));
        assertEquals(
                Nd4j.valueArrayOf(outputMajorGradientMatrix.shape(), expectedGradient),
                outputMajorGradientMatrix,
                "The direct OIYX [oC,S] x [K,S]^T GEMM must produce 23,328");

        INDArray weightGradientOiYx = Nd4j.zeros(
                DataType.FLOAT, outputChannels, 1, kernelHeight, kernelWidth);
        INDArray weightGradientView = weightGradientMatrix
                .reshape('c', 1, kernelHeight, kernelWidth, outputChannels)
                .permute(3, 0, 1, 2);
        weightGradientOiYx.assign(weightGradientView);
        assertEquals(
                Nd4j.valueArrayOf(weightGradientOiYx.shape(), expectedGradient),
                weightGradientOiYx,
                "The final [K,oC] to OIYX assignment must preserve every gradient");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testConv2DForwardNhWCNoBiasChainedExact(Nd4jBackend backend) {
        int batchSize = 100;
        Conv2DConfig config = Conv2DConfig.builder()
                .kH(3).kW(3)
                .sH(1).sW(1)
                .pH(0).pW(0)
                .dH(1).dW(1)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NHWC)
                .weightsFormat(WeightsFormat.YXIO)
                .build();

        INDArray input = Nd4j.ones(DataType.FLOAT, batchSize, 28, 28, 1);
        INDArray weights1 = Nd4j.ones(DataType.FLOAT, 3, 3, 1, 32);
        INDArray weights2 = Nd4j.ones(DataType.FLOAT, 3, 3, 32, 64);

        INDArray first = Nd4j.exec(new Conv2D(input, weights1, null, config))[0];
        INDArray second = Nd4j.exec(new Conv2D(first, weights2, null, config))[0];

        double firstMaxAbsError = first.sub(9.0).amaxNumber().doubleValue();
        double secondMaxAbsError = second.sub(2592.0).amaxNumber().doubleValue();
        assertEquals(0.0, firstMaxAbsError, 0.0,
                "The first no-bias NHWC convolution max absolute error was " + firstMaxAbsError);
        assertEquals(0.0, secondMaxAbsError, 0.0,
                "The chained no-bias NHWC convolution max absolute error was " + secondMaxAbsError);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testConv2DWeightsFormat1(Nd4jBackend backend) {
        int bS = 2, iH = 4, iW = 3, iC = 4, oC = 3, kH = 3, kW = 2, sH = 1, sW = 1, pH = 0, pW = 0, dH = 1, dW = 1;
        int       oH=2,oW=2;
        // Weights format tip :
        // 0 - kH, kW, iC, oC
        // 1 - oC, iC, kH, kW
        // 2 - oC, kH, kW, iC
        WeightsFormat format = WeightsFormat.OIYX;

        INDArray inArr = Nd4j.linspace(DataType.FLOAT, 25, -0.5, 96).reshape(new long[]{bS, iC, iH, iW});
        INDArray weights = Nd4j.createFromArray(new float[]{
                        -3.f, -1.8f, -0.6f, 0.6f, 1.8f, 3.f, -2.7f, -1.5f, -0.3f, 0.9f, 2.1f, 3.3f, -2.4f, -1.2f, 0.f, 1.2f, 2.4f, 3.6f, -2.1f, -0.9f, 0.3f, 1.5f,
                        2.7f, 3.9f, -2.9f, -1.7f, -0.5f, 0.7f, 1.9f, 3.1f, -2.6f, -1.4f, -0.2f, 1.f, 2.2f, 3.4f, -2.3f, -1.1f, 0.1f, 1.3f, 2.5f, 3.7f, -2.f, -0.8f, 0.4f, 1.6f,
                        2.8f, 4.f, -2.8f, -1.6f, -0.4f, 0.8f, 2.f, 3.2f, -2.5f, -1.3f, -0.1f, 1.1f, 2.3f, 3.5f, -2.2f, -1.f, 0.2f, 1.4f, 2.6f, 3.8f, -1.9f, -0.7f, 0.5f, 1.7f, 2.9f, 4.1f}).
                reshape(new long[]{oC, iC, kH, kW});

        INDArray bias = Nd4j.createFromArray(new float[]{-1, 2, 0.5f});

        Conv2DConfig c = Conv2DConfig.builder()
                .kH(kH).kW(kW)
                .pH(pH).pW(pW)
                .sH(sH).sW(sW)
                .dH(dH).dW(dW)
                .paddingMode(PaddingMode.VALID)
                .weightsFormat(format)
                .build();

        INDArray[] ret = Nd4j.exec(new Conv2D(inArr, weights, bias, c));
        assertArrayEquals(new long[]{bS, oC, oH, oW}, ret[0].shape());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testConv2DWeightsFormat2(Nd4jBackend backend) {
        int bS=2, iH=4,iW=3,  iC=4,oC=3,  kH=3,kW=2,  sH=1,sW=1,  pH=0,pW=0,  dH=1,dW=1;
        int oH=4,oW=3;
        WeightsFormat format = WeightsFormat.OYXI;

        INDArray inArr = Nd4j.linspace(DataType.FLOAT, 25, -0.5, 96).reshape(new long[]{bS, iH, iW, iC});
        INDArray weights = Nd4j.createFromArray(new float[]{
                        -3.f, -1.8f, -0.6f, 0.6f, 1.8f, 3.f, -2.7f, -1.5f, -0.3f, 0.9f, 2.1f, 3.3f, -2.4f, -1.2f, 0.f, 1.2f, 2.4f, 3.6f, -2.1f, -0.9f, 0.3f, 1.5f,
                        2.7f, 3.9f, -2.9f, -1.7f, -0.5f, 0.7f, 1.9f, 3.1f, -2.6f, -1.4f, -0.2f, 1.f, 2.2f, 3.4f, -2.3f, -1.1f, 0.1f, 1.3f, 2.5f, 3.7f, -2.f, -0.8f, 0.4f, 1.6f,
                        2.8f, 4.f, -2.8f, -1.6f, -0.4f, 0.8f, 2.f, 3.2f, -2.5f, -1.3f, -0.1f, 1.1f, 2.3f, 3.5f, -2.2f, -1.f, 0.2f, 1.4f, 2.6f, 3.8f, -1.9f, -0.7f, 0.5f, 1.7f, 2.9f, 4.1f}).
                reshape(new long[]{oC, kH, kW, iC});

        INDArray bias = Nd4j.createFromArray(new float[]{-1, 2, 0.5f});

        Conv2DConfig c = Conv2DConfig.builder()
                .kH(kH).kW(kW)
                .pH(pH).pW(pW)
                .sH(sH).sW(sW)
                .dH(dH).dW(dW)
                .paddingMode(PaddingMode.SAME)
                .dataFormat("NHWC")
                .weightsFormat(format)
                .build();

        INDArray[] ret = Nd4j.exec(new Conv2D(inArr, weights, bias, c));
        System.out.println(java.util.Arrays.toString(ret[0].shape()));
        assertArrayEquals(new long[]{bS, oH, oW, oC}, ret[0].shape());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMatmulMethod_8(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.INT8, 3, 5).assign(1);
        val y = Nd4j.create(DataType.INT8, 5, 3).assign(1);
        val e = Nd4j.create(DataType.INT8, 3, 3).assign(5);

        val z = x.mmul(y);
        assertEquals(e, z);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMatmulMethod_7(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.INT16, 3, 5).assign(1);
        val y = Nd4j.create(DataType.INT16, 5, 3).assign(1);
        val e = Nd4j.create(DataType.INT16, 3, 3).assign(5);

        val z = x.mmul(y);
        assertEquals(e, z);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMatmulMethod_1(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.INT32, 3, 5).assign(1);
        val y = Nd4j.create(DataType.INT32, 5, 3).assign(1);
        val e = Nd4j.create(DataType.INT32, 3, 3).assign(5);

        val z = x.mmul(y);
        assertEquals(e, z);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMatmulMethod_2(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.INT64, 3, 5).assign(1);
        val y = Nd4j.create(DataType.INT64, 5, 3).assign(1);
        val e = Nd4j.create(DataType.INT64, 3, 3).assign(5);

        val z = x.mmul(y);
        assertEquals(e, z);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMatmulMethod_6(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.UINT8, 3, 5).assign(1);
        val y = Nd4j.create(DataType.UINT8, 5, 3).assign(1);
        val e = Nd4j.create(DataType.UINT8, 3, 3).assign(5);

        val z = x.mmul(y);
        assertEquals(e, z);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMatmulMethod_5(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.UINT16, 3, 5).assign(1);
        val y = Nd4j.create(DataType.UINT16, 5, 3).assign(1);
        val e = Nd4j.create(DataType.UINT16, 3, 3).assign(5);

        val z = x.mmul(y);
        assertEquals(e, z);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMatmulMethod_3(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.UINT32, 3, 5).assign(1);
        val y = Nd4j.create(DataType.UINT32, 5, 3).assign(1);
        val e = Nd4j.create(DataType.UINT32, 3, 3).assign(5);

        val z = x.mmul(y);
        assertEquals(e, z);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMatmulMethod_4(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.UINT64, 3, 5).assign(1);
        val y = Nd4j.create(DataType.UINT64, 5, 3).assign(1);
        val e = Nd4j.create(DataType.UINT64, 3, 3).assign(5);

        val z = x.mmul(y);
        assertEquals(e, z);
    }
}
