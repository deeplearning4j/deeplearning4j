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

package org.eclipse.deeplearning4j.nd4j.linalg.custom;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.controlflow.Where;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Unique;
import org.nd4j.linalg.api.ops.impl.transforms.custom.UniqueWithCounts;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Native unique and TAD-form Where on operands that are not dense C-order arrays.
 * unique flattens its input in C-logical order whatever the storage order or view
 * (helpers/impl/unique.cpp once read raw buffer positions); Where's 1-D condition
 * selects whole dim-0 rows of x/y, one condition element per row (CUDA once built
 * its TADs along dim 0, reading the condition out of bounds when dim 1 != dim 0).
 */
@NativeTag
@Tag(TagNames.FULL_CI)
public class NativeCompactionViewSemanticsTest extends BaseNd4jTestWithBackends {

    private static final DataType[] VALUE_TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.INT, DataType.LONG};

    @Override
    public char ordering() {
        return 'c';
    }

    private static long[] asLongs(INDArray array) {
        return array.dup('c').castTo(DataType.LONG).data().asLong();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testUniqueWithCountsReadsSteppedViewInLogicalOrder(Nd4jBackend backend) {
        for (DataType type : VALUE_TYPES) {
            INDArray base = Nd4j.createFromArray(new double[]{1, 9, 2, 9, 1, 9, 3, 9}).castTo(type);
            INDArray view = base.get(NDArrayIndex.interval(0, 2, 8));
            assertTrue(view.isView(), "stepped slice must stay a view");
            assertEquals(2, view.stride(0), "stepped slice stride");

            UniqueWithCounts op = new UniqueWithCounts();
            op.addInputArgument(view);
            INDArray[] out = Nd4j.exec(op);
            assertArrayEquals(new long[]{1, 2, 3}, asLongs(out[0]), "values " + type);
            assertArrayEquals(new long[]{0, 1, 0, 2}, asLongs(out[1]), "indices " + type);
            assertArrayEquals(new long[]{2, 1, 1}, asLongs(out[2]), "counts " + type);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testUniqueReadsTransposedViewInLogicalOrder(Nd4jBackend backend) {
        for (DataType type : VALUE_TYPES) {
            // Logical [[1, 3], [2, 1]] stored as the transpose of [[1, 2], [3, 1]]: C order 1, 3, 2, 1.
            INDArray transposed = Nd4j.createFromArray(new double[][]{{1, 2}, {3, 1}}).castTo(type).transpose();
            Unique op = new Unique();
            op.addInputArgument(transposed);
            INDArray[] out = Nd4j.exec(op);
            assertArrayEquals(new long[]{1, 3, 2}, asLongs(out[0]), "values " + type);
            assertArrayEquals(new long[]{0, 1, 2, 0}, asLongs(out[1]), "indices " + type);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testWhereRowConditionSelectsDim0Rows(Nd4jBackend backend) {
        for (DataType type : VALUE_TYPES) {
            INDArray condition = Nd4j.createFromArray(true, false);
            INDArray x = Nd4j.createFromArray(new double[][]{{1, 2, 3}, {4, 5, 6}}).castTo(type);
            INDArray y = Nd4j.createFromArray(new double[][]{{10, 20, 30}, {40, 50, 60}}).castTo(type);
            INDArray out = Nd4j.zeros(type, 2, 3);
            Nd4j.exec(new Where(new INDArray[]{condition, x, y}, new INDArray[]{out}));
            assertArrayEquals(new long[]{1, 2, 3, 40, 50, 60}, asLongs(out), "rows " + type);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testWhereRowConditionOverRankThreeViews(Nd4jBackend backend) {
        for (DataType type : VALUE_TYPES) {
            // Three dim-0 rows of [2, 4] each, x and y read through permuted (F-strided) views.
            INDArray condition = Nd4j.createFromArray(false, true, true);
            INDArray x = Nd4j.linspace(1, 24, 24, DataType.DOUBLE).reshape(4, 2, 3).permute(2, 1, 0).castTo(type);
            INDArray y = Nd4j.linspace(101, 124, 24, DataType.DOUBLE).reshape(4, 2, 3).permute(2, 1, 0).castTo(type);
            INDArray xView = Nd4j.linspace(1, 24, 24, DataType.DOUBLE).castTo(type).reshape(4, 2, 3).permute(2, 1, 0);
            assertTrue(xView.isView() || xView.ordering() != 'c', "permuted operand must be non-C-contiguous");
            INDArray out = Nd4j.zeros(type, 3, 2, 4);
            Nd4j.exec(new Where(new INDArray[]{condition, xView, y}, new INDArray[]{out}));

            INDArray expected = Nd4j.zeros(type, 3, 2, 4);
            expected.get(NDArrayIndex.point(0)).assign(y.get(NDArrayIndex.point(0)));
            expected.get(NDArrayIndex.point(1)).assign(x.get(NDArrayIndex.point(1)));
            expected.get(NDArrayIndex.point(2)).assign(x.get(NDArrayIndex.point(2)));
            assertArrayEquals(asLongs(expected), asLongs(out), "rank-3 rows " + type);
        }
    }
}
