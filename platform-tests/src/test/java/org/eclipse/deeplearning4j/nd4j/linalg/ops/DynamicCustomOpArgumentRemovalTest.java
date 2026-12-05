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

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByAvgNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ReverseSequence;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;

/**
 * DynamicCustomOp's argument removers remove what they are given.
 * <ul>
 * <li>Integer arguments by value, given as an Integer or as a long: the list holds Longs, and removing the Integer
 * itself matched none of them and removed nothing.</li>
 * <li>Floating point arguments of an op built from arrays: the op kept the caller's list, often immutable, so removing
 * one threw, and changes to a mutable one reached the caller.</li>
 * <li>Input and output arrays by identity: removal compared values, so it took the first array holding the same
 * numbers.</li>
 * </ul>
 */
@Tag(TagNames.SAMEDIFF)
@NativeTag
public class DynamicCustomOpArgumentRemovalTest extends BaseNd4jTestWithBackends {

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void integerArgumentsAreRemovedByValue(Nd4jBackend backend) {
        ReverseSequence op = new ReverseSequence();
        op.addIArgument(3L, 7L, 3L, Long.MAX_VALUE);

        op.removeIArgument(Integer.valueOf(7));
        assertArrayEquals(new long[]{3, 3, Long.MAX_VALUE}, op.iArgs(), "after removing the Integer 7");

        op.removeIArgument(3L);
        assertArrayEquals(new long[]{3, Long.MAX_VALUE}, op.iArgs(), "after removing 3: the first occurrence only");

        op.removeIArgument(Long.MAX_VALUE);
        assertArrayEquals(new long[]{3}, op.iArgs(), "after removing a value no Integer can hold");

        op.removeIArgument(42L);
        op.removeIArgument((Integer) null);
        assertArrayEquals(new long[]{3}, op.iArgs(), "after removing an absent value and null");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void floatingPointArgumentsOfAnArrayBuiltOp(Nd4jBackend backend) {
        // built from arrays with the clip value in Collections.singletonList
        ClipByAvgNorm clip = new ClipByAvgNorm(Nd4j.ones(DataType.FLOAT, 2, 2), 1.0);
        clip.removeTArgument(1.0);
        assertEquals(0, clip.numTArguments(), "floating point arguments after removing the clip value");
        clip.addTArgument(2.0);
        assertArrayEquals(new double[]{2.0}, clip.tArgs(), "floating point arguments after adding one back");

        List<Double> callers = new ArrayList<>(Arrays.asList(1.0, 2.0));
        DynamicCustomOp op = new DynamicCustomOp("clipbyvalue", new INDArray[]{Nd4j.ones(DataType.FLOAT, 2)}, null,
                callers, new long[0]);
        op.removeTArgument(1.0);
        assertArrayEquals(new double[]{2.0}, op.tArgs(), "the op's floating point arguments");
        assertEquals(Arrays.asList(1.0, 2.0), callers, "the caller's list");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void arraysAreRemovedByIdentity(Nd4jBackend backend) {
        INDArray a = Nd4j.zeros(DataType.FLOAT, 2, 2);
        INDArray b = Nd4j.zeros(DataType.FLOAT, 2, 2);
        INDArray outA = Nd4j.zeros(DataType.FLOAT, 2, 2);
        INDArray outB = Nd4j.zeros(DataType.FLOAT, 2, 2);
        DynamicCustomOp op = new DynamicCustomOp("add", new INDArray[]{a, b}, new INDArray[]{outA, outB});

        op.removeInputArgument(b);
        assertEquals(1, op.numInputArguments(), "inputs after removing b");
        assertSame(a, op.getInputArgument(0), "the input left is a, not b, which holds the same values");

        op.removeOutputArgument(outB);
        assertEquals(1, op.numOutputArguments(), "outputs after removing outB");
        assertSame(outA, op.getOutputArgument(0), "the output left is outA, not outB, which holds the same values");

        op.removeInputArgument(Nd4j.zeros(DataType.FLOAT, 2, 2));
        assertEquals(1, op.numInputArguments(), "an equal array that is not an input removes nothing");
    }
}
