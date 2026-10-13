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

package org.eclipse.deeplearning4j.nd4j.linalg.broadcast;

import lombok.extern.slf4j.Slf4j;
import lombok.val;
import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.shape.options.ArrayOptionsHelper;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LessThan;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.AddOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RealDivOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.*;


@Slf4j
@NativeTag
@Tag(TagNames.NDARRAY_INDEXING)
public class BasicBroadcastTests extends BaseNd4jTestWithBackends {

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSameDiffBroadcast(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.constant(Nd4j.createFromArray(true, false, false, true).reshape(2, 2));
        SDVariable b = sd.constant(Nd4j.createFromArray(true, true).reshape(1, 2)); // with .reshape(2, 1) or .reshape(2) it doesn't work either
        SDVariable result = sd.math().and(a, b);
        INDArray eval = result.eval();
        // a = [[true,false],[false,true]], b = [[true,true]] broadcast to [[true,true],[true,true]]
        // a AND b: [[T&&T,F&&T],[F&&T,T&&T]] = [[true,false],[false,true]]
        assertEquals(Nd4j.createFromArray(new boolean[][] {
                {true,false},
                {false,true}
        }),eval);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void basicBroadcastTest_1(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.FLOAT, 3, 5);
        val y = Nd4j.createFromArray(new float[]{1.f, 1.f, 1.f, 1.f, 1.f});
        val e = Nd4j.create(DataType.FLOAT, 3, 5).assign(1.f);

        // inplace setup
        val op = new AddOp(new INDArray[]{x, y}, new INDArray[]{x});

        Nd4j.exec(op);

        assertEquals(e, x);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void basicBroadcastTest_2(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.FLOAT, 3, 1, 2);
        val y = Nd4j.createFromArray(new float[]{1.f, 1.f, 1.f, 1.f}).reshape(2, 2);
        val e = Nd4j.create(DataType.FLOAT, 3, 2, 2).assign(1.f);

        //Nd4j.exec(new PrintVariable(x, "X array"));
        //Nd4j.exec(new PrintVariable(y, "Y array"));

        val z = x.add(y);

        assertEquals(e, z);
    }


    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void basicBroadcastTest_3(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.FLOAT, 3, 1, 2).assign(1);
        val y = Nd4j.createFromArray(new float[]{2.f, 2.f, 2.f, 2.f}).reshape(2, 2);
        val e = Nd4j.create(DataType.FLOAT, 3, 2, 2).assign(2.f);

        val z = x.mul(y);

        assertEquals(e, z);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void basicBroadcastTest_4(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.FLOAT, 3, 1, 2).assign(4.f);
        val y = Nd4j.createFromArray(new float[]{2.f, 2.f, 2.f, 2.f}).reshape(2, 2);
        val e = Nd4j.create(DataType.FLOAT, 3, 2, 2).assign(2.f);

        val z = x.div(y);

        assertEquals(e, z);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void basicBroadcastTest_5(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.FLOAT, 3, 1, 2).assign(4.f);
        val y = Nd4j.createFromArray(new float[]{2.f, 2.f, 2.f, 2.f}).reshape(2, 2);
        val e = Nd4j.create(DataType.FLOAT, 3, 2, 2).assign(2.f);

        val z = x.sub(y);

        assertEquals(e, z);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void basicBroadcastTest_6(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.FLOAT, 3, 1, 2).assign(4.f);
        val y = Nd4j.createFromArray(new float[]{2.f, 2.f, 2.f, 2.f}).reshape(2, 2);
        val e = Nd4j.create(DataType.FLOAT, 3, 2, 2).assign(-2.f);

        val z = x.rsub(y);

        assertEquals(e, z);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void basicBroadcastTest_7(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.FLOAT, 3, 1, 2).assign(4.f);
        val y = Nd4j.createFromArray(new float[]{2.f, 2.f, 2.f, 2.f}).reshape(2, 2);
        val e = Nd4j.create(DataType.BOOL, 3, 2, 2).assign(false);

        val z = x.lt(y);

        assertEquals(e, z);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void basicBroadcastFailureTest_1(Nd4jBackend backend) {
        assertThrows(IllegalStateException.class,() -> {
            val x = Nd4j.create(DataType.FLOAT, 3, 1, 2).assign(4.f);
            val y = Nd4j.createFromArray(new float[]{2.f, 2.f, 2.f, 2.f}).reshape(2, 2);
            val z = x.subi(y);
        });
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void basicBroadcastFailureTest_2(Nd4jBackend backend) {
        assertThrows(IllegalStateException.class,() -> {
            val x = Nd4j.create(DataType.FLOAT, 3, 1, 2).assign(4.f);
            val y = Nd4j.createFromArray(new float[]{2.f, 2.f, 2.f, 2.f}).reshape(2, 2);
            val z = x.divi(y);
        });

    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void basicBroadcastFailureTest_3(Nd4jBackend backend) {
        assertThrows(IllegalStateException.class, () -> {
            val x = Nd4j.create(DataType.FLOAT, 3, 1, 2).assign(4.f);
            val y = Nd4j.createFromArray(new float[]{2.f, 2.f, 2.f, 2.f}).reshape(2, 2);
            val z = x.muli(y);
        });

    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void basicBroadcastFailureTest_4(Nd4jBackend backend) {
        assertThrows(IllegalStateException.class,() -> {
            val x = Nd4j.create(DataType.FLOAT, 3, 1, 2).assign(4.f);
            val y = Nd4j.createFromArray(new float[]{2.f, 2.f, 2.f, 2.f}).reshape(2, 2);
            val z = x.addi(y);
        });
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void basicBroadcastFailureTest_5(Nd4jBackend backend) {
        assertThrows(IllegalStateException.class,() -> {
            val x = Nd4j.create(DataType.FLOAT, 3, 1, 2).assign(4.f);
            val y = Nd4j.createFromArray(new float[]{2.f, 2.f, 2.f, 2.f}).reshape(2, 2);
            val z = x.rsubi(y);
        });

    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void basicBroadcastFailureTest_6(Nd4jBackend backend) {
        assertThrows(IllegalStateException.class,() -> {
            val x = Nd4j.create(DataType.FLOAT, 3, 1, 2).assign(4.f);
            val y = Nd4j.createFromArray(new float[]{2.f, 2.f, 2.f, 2.f}).reshape(2, 2);
            val z = x.rdivi(y);
        });

    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void basicBroadcastTest_8(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.FLOAT, 3, 1, 2).assign(4.f);
        val y = Nd4j.createFromArray(new float[]{2.f, 2.f, 2.f, 2.f}).reshape(2, 2);
        val e = Nd4j.create(DataType.BOOL, 3, 2, 2).assign(true);

        val z = x.gt(y);

        assertEquals(e, z);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void basicBroadcastTest_9(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.FLOAT, 3, 1, 2).assign(2.f);
        val y = Nd4j.createFromArray(new float[]{2.f, 2.f, 2.f, 2.f}).reshape(2, 2);
        val e = Nd4j.create(DataType.BOOL, 3, 2, 2).assign(true);

        val z = x.eq(y);

        assertEquals(e, z);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void basicBroadcastTest_10(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.FLOAT, 3, 1, 2).assign(1.f);
        val y = Nd4j.createFromArray(new float[]{2.f, 2.f, 2.f, 2.f}).reshape(2, 2);
        val e = Nd4j.create(DataType.BOOL, 3, 2, 2).assign(false);

        val z = x.eq(y);

        assertEquals(e, z);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void emptyBroadcastTest_1(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.FLOAT, 1, 2);
        val y = Nd4j.create(DataType.FLOAT, 0, 2);

        val z = x.add(y);
        assertEquals(y, z);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void emptyBroadcastTest_2(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.FLOAT, 1, 2);
        val y = Nd4j.create(DataType.FLOAT, 0, 2);

        // In-place addi cannot change the shape of x from [1,2] to [0,2]
        assertThrows(IllegalStateException.class, () -> x.addi(y));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void emptyBroadcastTest_3(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.FLOAT, 1, 0, 1);
        val y = Nd4j.create(DataType.FLOAT, 1, 0, 2);

        val op = new RealDivOp(new INDArray[]{x, y}, new INDArray[]{});
        val z = Nd4j.exec(op)[0];

        assertArrayEquals(y.shape(), z.shape());
        assertEquals(y.dataType(), z.dataType());
        assertEquals(0, z.length());
    }

    /**
     * NumPy broadcast semantics for a zero-length axis: 0-vs-1 resolves to 0
     * (emptyBroadcastTest_1) and 0-vs-0 resolves to 0 (emptyBroadcastTest_3),
     * but 0-vs-N with N>1 is NOT broadcastable -- NumPy raises a ValueError,
     * it never silently resolves to N. This exercises
     * ShapeUtils::areShapesBroadcastable's "same-or-one" gate inside
     * evalBroadcastShapeInfo (libnd4j/include/helpers/impl/ShapeUtils.cpp),
     * which runs before the per-dimension resolution loop and must reject
     * this pairing for every dimension position, regardless of which operand
     * carries the 0.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void emptyBroadcastTest_4_zeroVsNGreaterThanOneThrows(Nd4jBackend backend) {
        val x = Nd4j.create(DataType.FLOAT, 3, 0);
        val y = Nd4j.create(DataType.FLOAT, 3, 5);

        assertThrows(Exception.class, () -> x.add(y));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void emptyBroadcastTest_5_zeroVsNGreaterThanOneThrowsReversed(Nd4jBackend backend) {
        // Same as emptyBroadcastTest_4 with operands swapped, to confirm the
        // rejection doesn't depend on which side is passed as "max" vs "min".
        val x = Nd4j.create(DataType.FLOAT, 3, 5);
        val y = Nd4j.create(DataType.FLOAT, 3, 0);

        assertThrows(Exception.class, () -> x.add(y));
    }


    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testValidInvalidBroadcast(Nd4jBackend backend){
        INDArray x = Nd4j.rand(3,1);
        INDArray y = Nd4j.create(3, 4);

        x.add(y);
        y.addi(x);
        try {
            x.addi(y);
        } catch (Exception e){
            String s = e.getMessage();
            assertTrue(s.contains("broadcast") && s.contains("shape"),s);
        }

        x.sub(y);
        y.subi(x);
        try {
            x.subi(y);
        } catch (Exception e){
            String s = e.getMessage();
            assertTrue(s.contains("broadcast") && s.contains("shape"),s);
        }

        x.mul(y);
        y.muli(x);
        try {
            x.muli(y);
        } catch (Exception e){
            String s = e.getMessage();
            assertTrue(s.contains("broadcast") && s.contains("shape"),s);
        }

        x.div(y);
        y.divi(x);
        try {
            x.divi(y);
        } catch (Exception e){
            String s = e.getMessage();
            assertTrue(s.contains("broadcast") && s.contains("shape"),s);
        }

        x.rsub(y);
        y.rsubi(x);
        try {
            x.rsubi(y);
        } catch (Exception e){
            String s = e.getMessage();
            assertTrue(s.contains("broadcast") && s.contains("shape"),s);
        }

        x.rdiv(y);
        y.rdivi(x);
        try {
            x.rdivi(y);
        } catch (Exception e){
            String s = e.getMessage();
            assertTrue(s.contains("broadcast") && s.contains("shape"),s);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLt(Nd4jBackend backend){
        INDArray x = Nd4j.scalar(0);
        INDArray y = Nd4j.createFromArray(2,1,2);

        INDArray result = Nd4j.create(DataType.BOOL, 3);
        INDArray lt = Nd4j.exec(new LessThan(x,y,result))[0];

        INDArray exp = Nd4j.createFromArray(true, true, true);
        assertEquals(exp, lt);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAdd(Nd4jBackend backend){
        INDArray x = Nd4j.scalar(0);
        INDArray y = Nd4j.createFromArray(2,1,2);

        INDArray result = Nd4j.create(DataType.INT, 3);
        INDArray sum = Nd4j.exec(new AddOp(x,y,result))[0];

        INDArray exp = Nd4j.createFromArray(2, 1, 2);
        assertEquals(exp, sum);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testBroadcatableBool_1(Nd4jBackend backend) {
        val op = DynamicCustomOp.builder("greater_equal")
                .addInputs(Nd4j.create(DataType.FLOAT, 3), Nd4j.create(DataType.FLOAT, 3))
                .build();

        val l = op.calculateOutputShape();
        assertEquals(1, l.size());
        // Extract the encoded data type from the shape info buffer
        val shapeInfo = l.get(0).asLong();
        assertEquals(DataType.BOOL, ArrayOptionsHelper.dataType(shapeInfo));
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
