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
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * {@code reshape(char order, <integral length>)} is an order plus a vector length (ruling 148544a2).
 *
 * <p>Before {@code INDArray.reshape(char, long)} existed, Java's phase-1 overload resolution picked
 * {@code reshape(long rows, long columns)} for such a call, widening the order character to a row count ('c' = 99,
 * 'f' = 102): {@code arange(12).reshape('c', 12L)} asked for shape [99, 12] and native's reshape refused it.
 */
@DisplayName("INDArray.reshape(char, length) flattens in that order")
public class ReshapeOrderLengthOverloadTest {

    @Test
    public void charAndLongIsOrderAndLength() {
        INDArray flat = Nd4j.arange(12).reshape('c', 12L);
        assertArrayEquals(new long[] {12}, flat.shape(), "reshape('c', 12L)");
        assertEquals(Nd4j.arange(12), flat, "reshape('c', 12L) values");
    }

    @Test
    public void charAndIntIsOrderAndLength() {
        INDArray flat = Nd4j.arange(12).reshape('c', 12);
        assertArrayEquals(new long[] {12}, flat.shape(), "reshape('c', 12)");
    }

    @Test
    public void fOrderLengthTraversesFOrder() {
        INDArray matrix = Nd4j.linspace(DataType.DOUBLE, 1, 12, 1).reshape(3, 4);
        INDArray viaOverload = matrix.reshape('f', 12L);
        INDArray viaArray = matrix.reshape('f', new long[] {12});
        assertArrayEquals(new long[] {12}, viaOverload.shape(), "reshape('f', 12L)");
        assertEquals(viaArray, viaOverload, "reshape('f', 12L) equals reshape('f', new long[] {12})");
        // f-order traversal of [[1,2,3,4],[5,6,7,8],[9,10,11,12]] reads columns first.
        assertEquals(5.0, viaOverload.getDouble(1), "second f-order element");
    }

    @Test
    public void rowsAndColumnsStillReshapeToAMatrix() {
        INDArray matrix = Nd4j.arange(12).reshape(3L, 4L);
        assertArrayEquals(new long[] {3, 4}, matrix.shape(), "reshape(3L, 4L)");
        INDArray fromInts = Nd4j.arange(12).reshape(3, 4);
        assertArrayEquals(new long[] {3, 4}, fromInts.shape(), "reshape(3, 4)");
    }
}
