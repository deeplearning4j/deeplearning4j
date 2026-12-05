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
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * DataBuffer equality keeps the Object contract: a buffer equals itself without reading its contents (so a closed
 * buffer still does), equals no non-buffer and not null, and equal-content buffers of every type family compare equal.
 */
@Tag(TagNames.SAMEDIFF)
@NativeTag
public class DataBufferEqualityContractTest extends BaseNd4jTestWithBackends {

    private static final DataType[] TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.INT,
            DataType.LONG, DataType.BOOL};

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void bufferEqualsNoNonBuffer(Nd4jBackend backend) {
        for (DataType type : TYPES) {
            DataBuffer buffer = values(type).data();
            assertFalse(buffer.equals(null), type + ": equals(null)");
            assertFalse(buffer.equals("not a buffer"), type + ": equals(a String)");
            assertFalse(buffer.equals(Integer.valueOf(1)), type + ": equals(an Integer)");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void equalContentBuffersCompareEqual(Nd4jBackend backend) {
        for (DataType type : TYPES) {
            DataBuffer first = values(type).data();
            DataBuffer second = values(type).data();
            assertEquals(first, second, type + ": equal contents");
            assertEquals(first.hashCode(), second.hashCode(), type + ": their hash codes");
            DataBuffer other = Nd4j.createFromArray(new double[]{4, 0, 6}).castTo(type).data();
            if (type != DataType.BOOL) {
                assertNotEquals(first, other, type + ": other contents");
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void closedBufferEqualsItself(Nd4jBackend backend) {
        for (DataType type : TYPES) {
            INDArray array = values(type);
            DataBuffer buffer = array.data();
            int hash = buffer.hashCode();
            array.close();
            assertTrue(buffer.equals(buffer), type + ": a closed buffer equals itself");
            assertEquals(hash, buffer.hashCode(), type + ": the hash code once closed");
        }
    }

    private static INDArray values(DataType type) {
        return Nd4j.createFromArray(new double[]{1, 0, 3}).castTo(type);
    }
}
