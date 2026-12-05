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
import org.nd4j.linalg.api.ops.impl.transforms.same.Abs;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.HashSet;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;

/**
 * BaseOp's hashCode agrees with its equals, which compares the operands by value and not the op's name: two
 * value-equal ops with different names hash alike and share a HashSet entry. The hash reads only the operands' shapes
 * and types, so it never runs a native op and still works once an operand is closed.
 */
@Tag(TagNames.SAMEDIFF)
@NativeTag
public class BaseOpHashContractTest extends BaseNd4jTestWithBackends {

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void valueEqualOpsWithDifferentNamesHashAlike(Nd4jBackend backend) {
        Abs first = new Abs(values(), Nd4j.create(DataType.FLOAT, 2, 3));
        first.setOwnName("abs_first");
        Abs second = new Abs(values(), Nd4j.create(DataType.FLOAT, 2, 3));
        second.setOwnName("abs_second");

        assertEquals(first, second, "value-equal ops with different names");
        assertEquals(first.hashCode(), second.hashCode(), "their hash codes");

        Set<Abs> set = new HashSet<>();
        set.add(first);
        set.add(second);
        assertEquals(1, set.size(), "value-equal ops in a HashSet");

        Abs otherShape = new Abs(Nd4j.create(DataType.FLOAT, 3, 2), Nd4j.create(DataType.FLOAT, 3, 2));
        assertNotEquals(first, otherShape, "an op on another shape");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void hashCodeOfAnOpWithClosedOperands(Nd4jBackend backend) {
        INDArray x = values();
        INDArray z = Nd4j.create(DataType.FLOAT, 2, 3);
        Abs op = new Abs(x, z);
        int before = op.hashCode();
        x.close();
        z.close();
        assertEquals(before, op.hashCode(), "the hash code once the operands are closed");
    }

    private static INDArray values() {
        return Nd4j.createFromArray(new float[][]{{1, -2, 3}, {-4, 5, -6}});
    }
}
