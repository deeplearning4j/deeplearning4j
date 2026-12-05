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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.internal.TrainingSession;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.lang.reflect.Method;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The fused-update write-back in TrainingSession skips only a write of elements onto themselves. Views of one buffer
 * share its data() object, so the buffer alone does not decide it: two views at different offsets, or with a different
 * shape or strides, are different elements and must still be written.
 */
@Tag(TagNames.SAMEDIFF)
@NativeTag
public class TrainingSessionSelfWriteTest extends BaseNd4jTestWithBackends {

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void viewsOfOneBufferAreSameElementsOnlyAtTheSameOffsetShapeAndStrides(Nd4jBackend backend) throws Exception {
        Method sameElements = TrainingSession.class.getDeclaredMethod("sameElements", INDArray.class, INDArray.class);
        sameElements.setAccessible(true);

        INDArray flat = Nd4j.createFromArray(new float[][]{{1, 2, 3, 4}, {5, 6, 7, 8}});
        INDArray row0 = flat.getRow(0);
        INDArray row1 = flat.getRow(1);
        assertSame(row0.data(), row1.data(), "both rows are views of one buffer");

        assertFalse((Boolean) sameElements.invoke(null, row0, row1),
                "two non-overlapping views of one buffer are different elements");
        assertFalse((Boolean) sameElements.invoke(null, flat, flat.transpose()),
                "a view and its transpose (same buffer and offset, other shape and strides) are different elements");
        assertTrue((Boolean) sameElements.invoke(null, row0, flat.getRow(0)),
                "two view objects over the same row are the same elements");
        assertTrue((Boolean) sameElements.invoke(null, flat, flat), "an array is the same elements as itself");

        // The write the old buffer test skipped lands.
        row0.assign(row1);
        assertArrayEquals(new float[]{5, 6, 7, 8, 5, 6, 7, 8}, flat.dup().data().asFloat(), 0f,
                "row 1 written over row 0 of the same buffer");
    }
}
