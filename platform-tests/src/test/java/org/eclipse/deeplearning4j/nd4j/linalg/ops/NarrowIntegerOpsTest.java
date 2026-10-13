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

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.bool.IsNaN;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Elementwise ops on 8- and 16-bit integer arrays, the same on every backend.
 *
 * <p>Vulkan used to reject BYTE/UBYTE/SHORT/UINT16 operands outright ("Vulkan eager metadata is not
 * recordable for these operands"), so even a scalar fill of a BYTE array failed. These types now
 * store narrow and compute in i32. Its integer widening also extended by the DESTINATION's
 * signedness, which turns UBYTE 200 into -56 when the compute type is signed; the cast and
 * comparison cases below fail on that.
 */
@DisplayName("8/16-bit integer elementwise ops")
public class NarrowIntegerOpsTest {

    private static INDArray of(DataType type, double... values) {
        return Nd4j.create(values, new long[]{values.length}, type);
    }

    private static long[] values(INDArray array) {
        long[] out = new long[(int) array.length()];
        for (int i = 0; i < out.length; i++) {
            out[i] = array.getLong(i);
        }
        return out;
    }

    @Test
    @DisplayName("scalar fill writes every element of a narrow integer array")
    void scalarFill() {
        for (DataType type : new DataType[]{DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16}) {
            INDArray filled = Nd4j.valueArrayOf(new long[]{5}, 99.0, type);
            assertEquals(type, filled.dataType());
            assertArrayEquals(new long[]{99, 99, 99, 99, 99}, values(filled), type.toString());
        }
    }

    @Test
    @DisplayName("an array created from double values stores every value of the narrow type")
    void createdValuesRoundTrip() {
        // CUDA's BYTE buffer used to store (value != 0 ? 1 : 0), and its UINT16 buffer zeroed every value
        // from 32768 up (the short holding it is negative).
        assertArrayEquals(new long[]{-128, -5, 0, 1, 127}, values(of(DataType.BYTE, -128, -5, 0, 1, 127)));
        assertArrayEquals(new long[]{0, 1, 128, 200, 255}, values(of(DataType.UBYTE, 0, 1, 128, 200, 255)));
        assertArrayEquals(new long[]{-32768, -1, 0, 32767}, values(of(DataType.SHORT, -32768, -1, 0, 32767)));
        assertArrayEquals(new long[]{0, 1, 32768, 40000, 65535}, values(of(DataType.UINT16, 0, 1, 32768, 40000, 65535)));
    }

    @Test
    @DisplayName("unsigned values keep their magnitude when widened into a signed type")
    void unsignedWidensByValue() {
        INDArray ubyte = of(DataType.UBYTE, 0, 128, 200, 255);
        assertArrayEquals(new long[]{0, 128, 200, 255}, values(ubyte.castTo(DataType.INT)));
        assertArrayEquals(new long[]{0, 128, 200, 255}, values(ubyte.castTo(DataType.SHORT)));

        INDArray uint16 = of(DataType.UINT16, 0, 32768, 65535);
        assertArrayEquals(new long[]{0, 32768, 65535}, values(uint16.castTo(DataType.INT)));
    }

    @Test
    @DisplayName("signed values keep their sign when widened")
    void signedWidensByValue() {
        INDArray bytes = of(DataType.BYTE, -128, -5, 0, 127);
        assertArrayEquals(new long[]{-128, -5, 0, 127}, values(bytes.castTo(DataType.SHORT)));
        assertArrayEquals(new long[]{-128, -5, 0, 127}, values(bytes.castTo(DataType.INT)));

        INDArray shorts = of(DataType.SHORT, -32768, -1, 32767);
        assertArrayEquals(new long[]{-32768, -1, 32767}, values(shorts.castTo(DataType.INT)));
    }

    @Test
    @DisplayName("narrow integer addition wraps at the storage width")
    void additionWraps() {
        INDArray bytes = of(DataType.BYTE, 100, -100, 127, 3).add(of(DataType.BYTE, 100, -100, 1, 4));
        assertEquals(DataType.BYTE, bytes.dataType());
        assertArrayEquals(new long[]{-56, 56, -128, 7}, values(bytes));

        INDArray ubytes = of(DataType.UBYTE, 200, 255, 1).add(of(DataType.UBYTE, 100, 1, 2));
        assertArrayEquals(new long[]{44, 0, 3}, values(ubytes));

        INDArray uint16 = of(DataType.UINT16, 60000, 1).add(of(DataType.UINT16, 10000, 2));
        assertArrayEquals(new long[]{4464, 3}, values(uint16));

        INDArray shorts = of(DataType.SHORT, 32767, -7).add(of(DataType.SHORT, 1, 2));
        assertArrayEquals(new long[]{-32768, -5}, values(shorts));
    }

    @Test
    @DisplayName("unsigned comparison orders values above the signed range")
    void unsignedComparison() {
        INDArray gt = of(DataType.UBYTE, 200, 10, 255).gt(of(DataType.UBYTE, 100, 250, 254));
        assertArrayEquals(new long[]{1, 0, 1}, values(gt.castTo(DataType.INT)));

        INDArray lt = of(DataType.UINT16, 40000, 5).lt(of(DataType.UINT16, 30000, 60000));
        assertArrayEquals(new long[]{0, 1}, values(lt.castTo(DataType.INT)));
    }

    @Test
    @DisplayName("scalar arithmetic on a narrow integer array")
    void scalarArithmetic() {
        INDArray bytes = of(DataType.BYTE, -3, 0, 5).mul(2);
        assertArrayEquals(new long[]{-6, 0, 10}, values(bytes));

        INDArray ushorts = of(DataType.UINT16, 65000, 10).sub(5);
        assertArrayEquals(new long[]{64995, 5}, values(ushorts));
    }

    @Test
    @DisplayName("a BOOL predicate widens to 1, never to -1")
    void boolPredicateWidensByZeroExtension() {
        // A predicate is an i1 on Vulkan; sign-extending it turns true into -1.
        INDArray x = Nd4j.createFromArray(1f, Float.NaN, 2f, Float.NaN);
        INDArray isNaN = Nd4j.create(DataType.BOOL, 4);
        Nd4j.getExecutioner().exec(new IsNaN(x, isNaN));
        assertArrayEquals(new long[]{0, 1, 0, 1}, values(isNaN.castTo(DataType.INT)));
    }
}
