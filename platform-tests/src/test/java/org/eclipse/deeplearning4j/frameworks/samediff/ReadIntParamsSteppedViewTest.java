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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.frameworks.samediff;

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.shape.StridedSlice;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * ShapeUtils::readIntParams reads a shape-control tensor's LOGICAL elements (asVectorT: its own shape and strides),
 * for every dtype. strided_slice's op body and shape function both read begin/end/strides through it: a stepped view
 * read through its raw buffer returned elements 0, 1 instead of its logical 0, 2 -- here a begin of [1, 99], which
 * native rejects -- while the logical read is [1, 2].
 */
class ReadIntParamsSteppedViewTest {

    private static INDArray stepped(long... values) {
        INDArray full = Nd4j.createFromArray(values);
        INDArray view = full.get(NDArrayIndex.interval(0, 2, values.length));
        assertTrue(view.isView(), "the control must be a view");
        assertEquals(2, view.stride(0), "the control must be a stepped view");
        return view;
    }

    @Test
    void stridedSliceReadsSteppedViewControlsLogically() {
        INDArray x = Nd4j.arange(24).castTo(DataType.FLOAT).reshape(4, 6);
        INDArray begin = stepped(1, 99, 2, 99);
        INDArray end = stepped(3, 77, 5, 77);
        INDArray strides = stepped(1, 55, 1, 55);
        INDArray out = Nd4j.exec(new StridedSlice(x, begin, end, strides))[0];
        INDArray expected = x.get(NDArrayIndex.interval(1, 3), NDArrayIndex.interval(2, 5)).dup();
        assertArrayEquals(expected.shape(), out.shape());
        assertArrayEquals(expected.dup().data().asFloat(), out.dup().data().asFloat(), 0f);
    }
}
