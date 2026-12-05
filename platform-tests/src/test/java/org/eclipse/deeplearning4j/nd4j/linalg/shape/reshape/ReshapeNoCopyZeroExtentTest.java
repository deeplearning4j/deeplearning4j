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

package org.eclipse.deeplearning4j.nd4j.linalg.shape.reshape;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * reshape_no_copy's zero extents (INDArray.reshape runs it). With ONNX allowzero=0 a 0 in the target copies the
 * input's extent at that position. For an empty input and a target with no -1, a copy that leaves every extent
 * positive would name a shape with elements no reshape of that input has, so those zeros are the literal extents
 * the caller wrote. Every ONNX-valid call keeps its copy.
 */
@NativeTag
@Tag(TagNames.NDARRAY_INDEXING)
public class ReshapeNoCopyZeroExtentTest extends BaseNd4jTestWithBackends {

    private static void assertEmptyWithShape(INDArray actual, long... shape) {
        assertArrayEquals(shape, actual.shape(), "shape");
        assertTrue(actual.isEmpty(), "empty");
        assertEquals(0L, actual.length(), "length");
        assertEquals(DataType.DOUBLE, actual.dataType(), "dtype");
    }

    // (a) The harness's empty operand: [0] -> [1, 0] -> reshape(0, 5). Copying the 1 would give [1, 5], an empty array
    // claiming 5 elements; the literal zero gives [0, 5].
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void emptyInputKeepsTheLiteralZeroExtent(Nd4jBackend backend) {
        final INDArray empty = Nd4j.createFromArray(new double[0]).reshape('c', 1L, 0L);
        assertEmptyWithShape(empty, 1, 0);
        assertEmptyWithShape(empty.reshape('c', 0L, 5L), 0, 5);
    }

    // (b) A non-empty input keeps ONNX's copy: [2, 3, 4] reshape(0, 12) is [2, 12] over the same elements.
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void nonEmptyInputCopiesTheInputExtent(Nd4jBackend backend) {
        final INDArray input = Nd4j.linspace(1, 24, 24, DataType.DOUBLE).reshape('c', 2L, 3L, 4L);
        final INDArray reshaped = input.reshape('c', 0L, 12L);
        assertArrayEquals(new long[] {2, 12}, reshaped.shape(), "shape");
        assertFalse(reshaped.isEmpty(), "empty");
        assertEquals(24L, reshaped.length(), "length");
        assertEquals(Nd4j.linspace(1, 24, 24, DataType.DOUBLE).reshape('c', 2L, 12L), reshaped);
    }

    // (c) Unchanged: the copied 0 is a zero extent already, so the -1 resolves to 0.
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void emptyInputWithInferredExtentKeepsTheCopy(Nd4jBackend backend) {
        final INDArray empty = Nd4j.create(DataType.DOUBLE, 0, 3);
        assertEmptyWithShape(empty, 0, 3);
        assertEmptyWithShape(empty.reshape('c', 0L, -1L), 0, 0);
    }

    // (d) Unchanged: the copied extent is itself 0.
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void emptyInputWhoseCopiedExtentIsZero(Nd4jBackend backend) {
        final INDArray empty = Nd4j.create(DataType.DOUBLE, 3, 0);
        assertEmptyWithShape(empty, 3, 0);
        assertEmptyWithShape(empty.reshape('c', 3L, 0L), 3, 0);
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
