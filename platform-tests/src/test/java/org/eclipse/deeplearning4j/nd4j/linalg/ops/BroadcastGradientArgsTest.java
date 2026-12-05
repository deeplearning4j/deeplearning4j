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
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastGradientArgs;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Native {@code broadcastgradientargs} is TensorFlow's BroadcastGradientArgs: for the shapes of two broadcast operands,
 * the ascending axes of the broadcast shape where each operand's extent is 1 (shapes aligned at their trailing axes),
 * the axes its gradient is summed over. It was a KERNEL_FAILURE stub declared with its input's shape, and the Java op
 * ran legacy broadcast op 0 (Add) instead.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class BroadcastGradientArgsTest extends BaseNd4jTestWithBackends {

    private static void assertAxes(long[] expected, INDArray actual, DataType type, String what) {
        assertEquals(type, actual.dataType(), what + ": type");
        assertEquals(expected.length, actual.length(), what + ": length");
        if (expected.length > 0)
            assertArrayEquals(expected, actual.toLongVector(), what);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void reductionAxesAreTensorFlowBCasts(Nd4jBackend backend) {
        long[][][] cases = {
                // s0, s1, r0, r1 as tf.raw_ops.BroadcastGradientArgs returns them
                {{1, 2, 1}, {2, 1, 3}, {0, 2}, {1}},
                {{2, 3}, {3}, {}, {0}},
                {{2, 3}, {2, 3}, {}, {}},
                {{1}, {1}, {0}, {0}},
                {{5, 0}, {1}, {}, {0, 1}},
                {{4, 1, 6}, {1, 5, 1}, {1}, {0, 2}},
                {{2, 1, 3, 1}, {3, 1}, {1, 3}, {0, 1, 3}},
        };
        for (long[][] c : cases) {
            String what = Arrays.toString(c[0]) + " against " + Arrays.toString(c[1]);
            INDArray[] r = Nd4j.exec(new BroadcastGradientArgs(Nd4j.createFromArray(c[0]), Nd4j.createFromArray(c[1])));
            assertEquals(2, r.length, what + ": outputs");
            assertAxes(c[2], r[0], DataType.LONG, what + " r0");
            assertAxes(c[3], r[1], DataType.LONG, what + " r1");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void aScalarShapeIsReducedOnEveryAxis(Nd4jBackend backend) {
        INDArray[] r = Nd4j.exec(new BroadcastGradientArgs(Nd4j.empty(DataType.LONG), Nd4j.createFromArray(2L, 3L)));
        assertAxes(new long[]{0, 1}, r[0], DataType.LONG, "[] against [2, 3] r0");
        assertAxes(new long[0], r[1], DataType.LONG, "[] against [2, 3] r1");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void outputsCarryTheJoinOfTheShapeTypes(Nd4jBackend backend) {
        INDArray[] ints = Nd4j.exec(new BroadcastGradientArgs(Nd4j.createFromArray(1, 2, 1), Nd4j.createFromArray(2, 1, 3)));
        assertAxes(new long[]{0, 2}, ints[0], DataType.INT, "INT shapes r0");
        assertAxes(new long[]{1}, ints[1], DataType.INT, "INT shapes r1");

        INDArray[] mixed = Nd4j.exec(new BroadcastGradientArgs(Nd4j.createFromArray(1, 2, 1), Nd4j.createFromArray(2L, 1L, 3L)));
        assertAxes(new long[]{0, 2}, mixed[0], DataType.LONG, "INT against LONG r0");
        assertAxes(new long[]{1}, mixed[1], DataType.LONG, "INT against LONG r1");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void shapesThatCannotBroadcastAreRefused(Nd4jBackend backend) {
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(new BroadcastGradientArgs(Nd4j.createFromArray(2L, 3L), Nd4j.createFromArray(4L))));
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
