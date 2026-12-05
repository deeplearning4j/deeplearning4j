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
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * range's length is TF's / numpy's arange formula: ceil((limit - start) / delta), computed exactly for the
 * integer iArgs/tensor forms ({@code ops/declarable/helpers/range.h::rangeLengthInteger}) and in double for
 * the floating tArgs/tensor forms ({@code rangeLengthFloat}). An older, independently-reimplemented formula
 * in one compiled lowering lane (Vulkan's {@code readStaticRangeSpec}) instead floor-truncated a quotient
 * and tried to patch it up with a {@code start + steps*delta} magnitude comparison, then declined outright
 * whenever that truncated quotient was exactly 0 -- before the patch-up ever ran. That silently rejected
 * every native range whose span is smaller than its delta (e.g. {@code range(0, 1, 3)}, a valid
 * single-element {@code [0]}), not just genuinely unsupported cases.
 *
 * <p>These tests pin the correct, TF-matching length and values directly through the native {@code range}
 * op (iArgs and tArgs forms, bypassing any compiled lowering lane), including the boundary cases where a
 * floor-truncated quotient plus patch-up either declines or miscomputes the length: a non-exact
 * ceil-division, a reversed-direction (negative) delta, a span smaller than
 * {@code |delta|}, a wrong-direction delta that must fail rather than silently produce a bad length, and
 * {@code start == limit}, which must come back empty exactly as TF's {@code tf.range} does.
 */
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
@NativeTag
public class RangeSemanticsTest extends BaseNd4jTestWithBackends {

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void integerCeilDivisionMatchesTfSemantics(Nd4jBackend backend) {
        // One iArg is the limit (start=0, delta=1); two are {start, limit} (delta=1); three are
        // {start, limit, delta} -- range.cpp's own DECLARE_SHAPE_FN arity rule.
        long[][] arguments = {
                {5},                  // ceil(5/1)=5, exact
                {2, 6},                // ceil(4/1)=4, exact
                {1, 10, 3},            // ceil(9/3)=3, exact
                {0, 10, 3},            // ceil(10/3)=4, non-exact: must round up, not truncate
                {10, 0, -3},           // ceil(-10/-3)=ceil(10/3)=4, not floor-based truncation's 3
                {-5, -1, 3},           // ceil(4/3)=2
                {-10, 0, 3},           // ceil(10/3)=4
                {0, 1, 2},             // ceil(1/2)=1, single element
                {0, 1, 3},             // ceil(1/3)=1 -- span(1) < |delta|(3); the exact case that exposed
                                       // Vulkan's quotient==0 premature decline, even though this range is
                                       // perfectly valid.
        };
        long[][] expected = {
                {0, 1, 2, 3, 4},
                {2, 3, 4, 5},
                {1, 4, 7},
                {0, 3, 6, 9},
                {10, 7, 4, 1},
                {-5, -2},
                {-10, -7, -4, -1},
                {0},
                {0},
        };
        for (int i = 0; i < arguments.length; i++) {
            DynamicCustomOp op = DynamicCustomOp.builder("range")
                    .addIntegerArguments(arguments[i])
                    .build();
            List<DataBuffer> lsd = op.calculateOutputShape();
            INDArray output = Nd4j.createFromDescriptor(lsd.get(0));
            op.setOutputArgument(0, output);
            Nd4j.exec(op);
            assertArrayEquals(expected[i], output.data().asLong(), Arrays.toString(arguments[i]));
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void floatingCeilDivisionMatchesTfSemantics(Nd4jBackend backend) {
        // {start, limit, delta} as tArgs -> expected values. Same ceil-division formula
        // (rangeLengthFloat), computed in double, exercised here with fractional deltas an
        // integer ceil-division could never reach.
        double[][] arguments = {
                {0.0, 1.0, 0.3},    // ceil(1/0.3)=ceil(3.333..)=4
                {10.0, 0.0, -3.0},  // ceil(10/3)=4, not floor-based truncation's 3
                {-5.0, -1.0, 3.0},  // ceil(4/3)=2
                {0.0, 1.0, 3.0},    // ceil(1/3)=1, single element
        };
        double[][] expected = {
                {0.0, 0.3, 0.6, 0.9},
                {10.0, 7.0, 4.0, 1.0},
                {-5.0, -2.0},
                {0.0},
        };
        for (int i = 0; i < arguments.length; i++) {
            DynamicCustomOp op = DynamicCustomOp.builder("range")
                    .addFloatingPointArguments(arguments[i][0], arguments[i][1], arguments[i][2])
                    .build();
            List<DataBuffer> lsd = op.calculateOutputShape();
            INDArray output = Nd4j.createFromDescriptor(lsd.get(0));
            op.setOutputArgument(0, output);
            Nd4j.exec(op);
            double[] actual = output.data().asDouble();
            assertEquals(expected[i].length, actual.length, Arrays.toString(arguments[i]));
            for (int j = 0; j < expected[i].length; j++) {
                assertEquals(expected[i][j], actual[j], 1e-5, Arrays.toString(arguments[i]) + "[" + j + "]");
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void wrongDirectionDeltaThrowsInsteadOfBadLength(Nd4jBackend backend) {
        // start=0, limit=10, delta=-1: delta points away from limit. rangeLengthInteger's
        // sign-mismatch guard returns 0 here (not a negative count), and range.cpp's
        // DECLARE_SHAPE_FN turns steps<=0 into a hard failure -- a wrong-direction delta must
        // never silently come back as an empty or negative-length array.
        DynamicCustomOp intOp = DynamicCustomOp.builder("range")
                .addIntegerArguments(0, 10, -1)
                .build();
        assertThrows(RuntimeException.class, intOp::calculateOutputShape,
                "wrong-direction integer delta must fail shape inference, not silently produce a bad length");

        DynamicCustomOp floatOp = DynamicCustomOp.builder("range")
                .addFloatingPointArguments(0.0, 10.0, -1.0)
                .build();
        assertThrows(RuntimeException.class, floatOp::calculateOutputShape,
                "wrong-direction floating delta must fail shape inference, not silently produce a bad length");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void startEqualsLimitProducesEmptyOutputLikeTf(Nd4jBackend backend) {
        DynamicCustomOp intOp = DynamicCustomOp.builder("range")
                .addIntegerArguments(5, 5)
                .build();
        List<DataBuffer> intShape = intOp.calculateOutputShape();
        INDArray intOutput = Nd4j.createFromDescriptor(intShape.get(0));
        assertEquals(0, intOutput.length(), "start==limit must come back empty, matching TF's range(5,5)");

        DynamicCustomOp floatOp = DynamicCustomOp.builder("range")
                .addFloatingPointArguments(5.0, 5.0, 1.0)
                .build();
        List<DataBuffer> floatShape = floatOp.calculateOutputShape();
        INDArray floatOutput = Nd4j.createFromDescriptor(floatShape.get(0));
        assertEquals(0, floatOutput.length(), "start==limit must come back empty, matching TF's range(5.0,5.0,1.0)");
    }
}
