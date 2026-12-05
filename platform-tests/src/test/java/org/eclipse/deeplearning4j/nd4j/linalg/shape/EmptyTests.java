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

package org.eclipse.deeplearning4j.nd4j.linalg.shape;

import lombok.extern.slf4j.Slf4j;
import lombok.val;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.reduce.bool.All;
import org.nd4j.linalg.exception.ND4JIllegalStateException;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.*;

@Slf4j
@NativeTag
@Tag(TagNames.NDARRAY_INDEXING)
public class EmptyTests extends BaseNd4jTestWithBackends {

    DataType initialType = Nd4j.dataType();


    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEmpyArray_1(Nd4jBackend backend) {
        val array = Nd4j.empty();

        assertNotNull(array);
        assertTrue(array.isEmpty());

        assertFalse(array.isScalar());
        assertFalse(array.isVector());
        assertFalse(array.isRowVector());
        assertFalse(array.isColumnVector());
        assertFalse(array.isCompressed());
        assertFalse(array.isSparse());

        assertFalse(array.isAttached());

        assertEquals(Nd4j.dataType(), array.dataType());
    }


    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEmptyWithShapeRankZero(Nd4jBackend backend) {
        for (DataType dt : new DataType[]{DataType.FLOAT, DataType.INT, DataType.BOOL}) {
            INDArray empty = Nd4j.emptyWithShape(new long[0], dt);
            assertTrue(empty.isEmpty());
            assertEquals(dt, empty.dataType());
            assertEquals(0, empty.length());

            INDArray dup = Nd4j.empty(dt).dup();
            assertTrue(dup.isEmpty());
            assertEquals(dt, dup.dataType());
        }
    }

    /**
     * A zero extent holds no element, so every factory returns an empty array for it. Nd4j.zeros(DataType, long...),
     * createUninitialized and Nd4j.zeros(long[], char) reached BaseNDArray constructors that left the empty flag unset
     * for a 0-length buffer (the ONNX import reads an empty tensor back through Nd4j.zeros).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testZeroExtentArraysAreEmptyFromEveryFactory(Nd4jBackend backend) {
        for (DataType dt : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.INT64, DataType.INT32,
                DataType.BOOL, DataType.FLOAT16, DataType.BFLOAT16, DataType.UINT8}) {
            assertZeroExtentEmpty(Nd4j.zeros(dt, 2, 0), dt, 2, 0);
            assertZeroExtentEmpty(Nd4j.zeros(dt, 0), dt, 0);
            assertZeroExtentEmpty(Nd4j.createUninitialized(dt, 0, 3), dt, 0, 3);
            assertZeroExtentEmpty(Nd4j.create(dt, 2, 0), dt, 2, 0);
        }
        assertZeroExtentEmpty(Nd4j.zeros(new long[]{2, 0}, 'c'), Nd4j.dataType(), 2, 0);
        assertZeroExtentEmpty(Nd4j.zeros(new long[]{0, 4}, 'f'), Nd4j.dataType(), 0, 4);
    }

    private static void assertZeroExtentEmpty(INDArray array, DataType dataType, long... shape) {
        assertTrue(array.isEmpty(), "zero-extent " + Arrays.toString(shape) + " " + dataType + " must be empty");
        assertArrayEquals(shape, array.shape());
        assertEquals(dataType, array.dataType());
        assertEquals(0, array.length());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEmptyDtype_1(Nd4jBackend backend) {
        val array = Nd4j.empty(DataType.INT);

        assertTrue(array.isEmpty());
        assertEquals(DataType.INT, array.dataType());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEmptyDtype_2(Nd4jBackend backend) {
        val array = Nd4j.empty(DataType.LONG);

        assertTrue(array.isEmpty());
        assertEquals(DataType.LONG, array.dataType());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testConcat_1(Nd4jBackend backend) {
        val row1 = Nd4j.create(new double[]{1, 1, 1, 1}, new long[]{1, 4});
        val row2 = Nd4j.create(new double[]{2, 2, 2, 2}, new long[]{1, 4});
        val row3 = Nd4j.create(new double[]{3, 3, 3, 3}, new long[]{1, 4});

        val exp = Nd4j.create(new double[]{1, 1, 1, 1,    2, 2, 2, 2,   3, 3, 3, 3}, new int[]{3, 4});

        val op = DynamicCustomOp.builder("concat")
                .addInputs(row1, row2, row3)
                .addIntegerArguments(0)
                .build();

        Nd4j.getExecutioner().exec(op);

        val z = op.getOutputArgument(0);

        assertEquals(exp, z);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEmptyReductions(Nd4jBackend backend){

        INDArray empty = Nd4j.empty(DataType.FLOAT);
        try {
            empty.sumNumber();
        } catch (Exception e){
            assertTrue(e.getMessage().contains("empty"));
        }

        try {
            empty.varNumber();
        } catch (Exception e){
            assertTrue(e.getMessage().contains("empty"));
        }

        try {
            empty.stdNumber();
        } catch (Exception e){
            assertTrue(e.getMessage().contains("empty"));
        }

        try {
            empty.meanNumber();
        } catch (Exception e){
            assertTrue(e.getMessage().contains("empty"));
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testGetEmpty(Nd4jBackend backend){
        INDArray empty = Nd4j.empty(DataType.FLOAT);
        try {
            empty.getFloat(0);
        } catch (Exception e){
            assertTrue(e.getMessage().contains("empty"));
        }

        try {
            empty.getDouble(0);
        } catch (Exception e){
            assertTrue(e.getMessage().contains("empty"));
        }

        try {
            empty.getLong(0);
        } catch (Exception e){
            assertTrue(e.getMessage().contains("empty"));
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEmptyWithShape_1(Nd4jBackend backend) {
        val array = Nd4j.create(DataType.FLOAT, 2, 0, 3);

        assertNotNull(array);
        assertEquals(DataType.FLOAT, array.dataType());
        assertEquals(0, array.length());
        assertTrue(array.isEmpty());
        assertArrayEquals(new long[]{2, 0, 3}, array.shape());
        assertArrayEquals(new long[]{0, 0, 0}, array.stride());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEmptyWithShape_2(Nd4jBackend backend){
        val array = Nd4j.create(DataType.FLOAT, 0);

        assertNotNull(array);
        assertEquals(DataType.FLOAT, array.dataType());
        assertEquals(0, array.length());
        assertTrue(array.isEmpty());
        assertArrayEquals(new long[]{0}, array.shape());
        assertArrayEquals(new long[]{0}, array.stride());
        assertEquals(1, array.rank());
    }

     @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")

    public void testEmptyWithShape_3(Nd4jBackend backend) {
        assertThrows(IllegalArgumentException.class,() -> {
            val array = Nd4j.create(DataType.FLOAT, 2, 0, 3);
            array.tensorAlongDimension(0, 2);
        });

    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")

    public void testEmptyWithShape_4(Nd4jBackend backend){
        val array = Nd4j.create(DataType.FLOAT, 0, 3);

        assertNotNull(array);
        assertEquals(DataType.FLOAT, array.dataType());
        assertEquals(0, array.length());
        assertTrue(array.isEmpty());
        assertArrayEquals(new long[]{0, 3}, array.shape());
        assertArrayEquals(new long[]{0, 0}, array.stride());
        assertEquals(2, array.rank());
        assertEquals(0, array.rows());
        assertEquals(3, array.columns());
        assertEquals(0, array.size(0));
        assertEquals(3, array.size(1));
        assertEquals(0, array.stride(0));
        assertEquals(0, array.stride(1));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEmptyReduction_1(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.FLOAT, 2, 0, 3);
        val e = Nd4j.create(DataType.FLOAT, 2, 1, 3).assign(0);

        val reduced = x.sum(true, 1);

        assertArrayEquals(e.shape(), reduced.shape());
        assertEquals(e, reduced);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEmptyReduction_2(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.FLOAT, 2, 0, 3);
        val e = Nd4j.create(DataType.FLOAT, 2, 3).assign(0);

        val reduced = x.sum(false, 1);

        assertArrayEquals(e.shape(), reduced.shape());
        assertEquals(e, reduced);
    }


    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")

    public void testEmptyReduction_3(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.FLOAT, 2, 0);
        val e = Nd4j.create(DataType.LONG, 0);

        val reduced = x.argMax(0);

        assertArrayEquals(e.shape(), reduced.shape());
        assertEquals(e.dataType(), reduced.dataType());
        assertEquals(e, reduced);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEmptyReduction_4(Nd4jBackend backend) {
        assertThrows(ND4JIllegalStateException.class,() -> {
            val x = Nd4j.create(DataType.FLOAT, 2, 0);
            val e = Nd4j.create(DataType.FLOAT, 0);

            val reduced = x.argMax(1);

            assertArrayEquals(e.shape(), reduced.shape());
            assertEquals(e, reduced);
        });

    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEmptyCreateMethods(Nd4jBackend backend){
        DataType dt = DataType.FLOAT;
        assertArrayEquals(new long[]{0}, Nd4j.create(0).shape());
        assertArrayEquals(new long[]{0,0}, Nd4j.create(0,0).shape());
        assertArrayEquals(new long[]{0,0,0}, Nd4j.create(0,0,0).shape());
        assertArrayEquals(new long[]{0}, Nd4j.create(0L).shape());
        assertArrayEquals(new long[]{0}, Nd4j.create(dt, 0L).shape());

        assertArrayEquals(new long[]{0}, Nd4j.zeros(0).shape());
        assertArrayEquals(new long[]{0,0}, Nd4j.zeros(0,0).shape());
        assertArrayEquals(new long[]{0,0,0}, Nd4j.zeros(0,0,0).shape());
        assertArrayEquals(new long[]{0,0,0}, Nd4j.zeros(new int[]{0,0,0}, 'f').shape());
        assertArrayEquals(new long[]{0}, Nd4j.zeros(0L).shape());
        assertArrayEquals(new long[]{0}, Nd4j.zeros(dt, 0L).shape());

        assertArrayEquals(new long[]{0}, Nd4j.ones(0).shape());
        assertArrayEquals(new long[]{0,0}, Nd4j.ones(0,0).shape());
        assertArrayEquals(new long[]{0,0,0}, Nd4j.ones(0,0,0).shape());
        assertArrayEquals(new long[]{0}, Nd4j.ones(0L).shape());
        assertArrayEquals(new long[]{0}, Nd4j.ones(dt, 0L).shape());

        assertArrayEquals(new long[]{0}, Nd4j.valueArrayOf(0, 1.0).shape());
        assertArrayEquals(new long[]{0}, Nd4j.valueArrayOf(0,1.0).shape());
        assertArrayEquals(new long[]{0,0}, Nd4j.valueArrayOf(0,0,1.0).shape());
        assertArrayEquals(new long[]{1,0}, Nd4j.valueArrayOf(new long[]{1,0}, 1.0).shape());
        assertArrayEquals(new long[]{1,0}, Nd4j.valueArrayOf(new long[]{1,0}, 1.0f).shape());
        assertArrayEquals(new long[]{1,0}, Nd4j.valueArrayOf(new long[]{1,0}, 1L).shape());
        assertArrayEquals(new long[]{1,0}, Nd4j.valueArrayOf(new long[]{1,0}, 1).shape());

        assertArrayEquals(new long[]{0}, Nd4j.createUninitialized(0).shape());
        assertArrayEquals(new long[]{0,0}, Nd4j.createUninitialized(0,0).shape());
        assertArrayEquals(new long[]{0,0}, Nd4j.createUninitialized(dt, 0,0).shape());

        assertArrayEquals(new long[]{0,0}, Nd4j.zerosLike(Nd4j.ones(0,0)).shape());
        assertArrayEquals(new long[]{0,0}, Nd4j.onesLike(Nd4j.ones(0,0)).shape());
        assertArrayEquals(new long[]{0,0}, Nd4j.ones(0,0).like().shape());
        assertArrayEquals(new long[]{0,0}, Nd4j.ones(0,0).ulike().shape());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")

    public void testEqualShapesEmpty(Nd4jBackend backend){
        assertTrue(Nd4j.create(0).equalShapes(Nd4j.create(0)));
        assertFalse(Nd4j.create(0).equalShapes(Nd4j.create(1, 0)));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEmptyWhere(Nd4jBackend backend) {
        val mask = Nd4j.createFromArray(false,     false,     false,     false,     false);
        val result = Nd4j.where(mask, null, null);

        assertTrue(result[0].isEmpty());
        assertNotNull(result[0].shapeInfoDataBuffer().asLong());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAllEmptyReduce(Nd4jBackend backend){
        INDArray x = Nd4j.createFromArray(true, true, true);
        val all = new All(x);
        all.setEmptyReduce(true);   //For TF compatibility - empty array for axis (which means no-op - and NOT all array reduction)
        INDArray out = Nd4j.exec(all);
        assertEquals(x, out);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEmptyNoop(Nd4jBackend backend) {
        val output = Nd4j.empty(DataType.LONG);

        val op = DynamicCustomOp.builder("noop")
                .addOutputs(output)
                .build();

        Nd4j.exec(op);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEmptyConstructor_1(Nd4jBackend backend) {
        val x = Nd4j.create(new double[0]);
        assertTrue(x.isEmpty());
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
