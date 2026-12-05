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

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.shape.ReshapeNoCopy;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.api.shape.options.ArrayOptionsHelper;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Names the layer that drops the requested traversal when a C-ordered [3,4] matrix is reshaped to [12] in 'f' order
 * (ReshapeOrderLengthOverloadTest#fOrderLengthTraversesFOrder read 2.0 where numpy order='F' gives 5.0). Each test
 * checks one layer, so the pass/fail pattern names the fault:
 * <ul>
 *   <li>{@link #inputIsTheCOrderedMatrix}: the input itself (global order, linspace overload) is C [[1..4],[5..8],[9..12]];</li>
 *   <li>{@link #shapeFunctionFlagsACopy}: reshape_no_copy's shape function refuses the view (ARRAY_NEEDS_COPY, 'f');</li>
 *   <li>{@link #nativeCopyIntoACallerOutputIsFOrder}: the op body (writeReshapedElements 'f') writes F traversal into a
 *   caller-provided output, bypassing ReshapeNoCopy.initializeOutputs;</li>
 *   <li>{@link #reshapeResultIsACopyInFOrder}: BaseNDArray.reshape's result is a copy, not a view of the C buffer, and reads
 *   in F traversal.</li>
 * </ul>
 */
public class ReshapeFOrderFlattenLayerWitnessTest {

    private static final double[] F_TRAVERSAL = {1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 12};

    private static INDArray cMatrix() {
        return Nd4j.createFromArray(new double[][] {{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}});
    }

    @Test
    public void inputIsTheCOrderedMatrix() {
        INDArray viaLinspace = Nd4j.linspace(DataType.DOUBLE, 1, 12, 1).reshape(3, 4);
        assertEquals('c', Nd4j.order().charValue(), "global order");
        assertEquals(cMatrix(), viaLinspace, "linspace(DOUBLE,1,12,1).reshape(3,4) is the C matrix; strides "
                + Arrays.toString(viaLinspace.stride()) + " order " + viaLinspace.ordering());
    }

    @Test
    public void shapeFunctionFlagsACopy() {
        ReshapeNoCopy op = new ReshapeNoCopy(cMatrix(), new long[] {12}, null, 'f');
        List<DataBuffer> shapes = Nd4j.getExecutioner().calculateOutputShape(op);
        long[] shapeInfo = shapes.get(0).asLong();
        String described = Arrays.toString(Shape.shape(shapeInfo)) + " stride " + Arrays.toString(Shape.stride(shapeInfo))
                + " order " + Shape.order(shapeInfo) + " options " + Shape.options(shapeInfo);
        assertTrue(ArrayOptionsHelper.arrayNeedsCopy(shapeInfo), "ARRAY_NEEDS_COPY on " + described);
        assertEquals(-1, ArrayOptionsHelper.getCopyOffsetInputIndex(shapeInfo), "no copy-offset (view) flag on " + described);
    }

    @Test
    public void nativeCopyIntoACallerOutputIsFOrder() {
        INDArray out = Nd4j.create(DataType.DOUBLE, 12);
        Nd4j.exec(new ReshapeNoCopy(cMatrix(), new long[] {12}, out, 'f'));
        assertArrayEquals(F_TRAVERSAL, out.toDoubleVector(), 0.0, "reshape_no_copy 'f' into a caller output");
    }

    @Test
    public void reshapeResultIsACopyInFOrder() {
        INDArray matrix = cMatrix();
        INDArray flat = matrix.reshape('f', new long[] {12});
        String described = "strides " + Arrays.toString(flat.stride()) + " order " + flat.ordering() + " isView "
                + flat.isView() + " options " + Shape.options(flat.shapeInfoDataBuffer().asLong());
        assertFalse(flat.data().sameUnderlyingData(matrix.data()), "result shares the C input's buffer: " + described);
        assertArrayEquals(F_TRAVERSAL, flat.toDoubleVector(), 0.0, "reshape('f', [12]) values; " + described);
    }
}
