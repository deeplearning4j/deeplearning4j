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
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.BitsHammingDistance;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * {@code bits_hamming_distance} is the popcount of {@code x ^ y} summed over the two operands in logical (C) order.
 * The op needs only equal lengths, so y may have its own shape and layout; each element is first widened to
 * {@code unsigned long long}, so a signed element sign-extends (native's static_cast on CPU and CUDA alike).
 *
 * <p>The CPU helper used to address y with x's coordinates, which reads the wrong y elements whenever the two shapes
 * or layouts differ. The expected values are computed here from the known inputs, never from a native result.
 */
@NativeTag
@Tag(TagNames.SMOKE)
public class BitsHammingDistanceLayoutTest extends BaseNd4jTestWithBackends {

    private static final DataType[] TYPES = {
            DataType.BYTE, DataType.SHORT, DataType.INT, DataType.LONG,
            DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64};
    private static final int ROWS = 4;
    private static final int COLS = 6;
    // flipped in y at one element: two set bits, so that element contributes exactly 2
    private static final long FLIP = 0b101L;
    private static final int FLIPPED_INDEX = 13;

    enum YLayout {SAME_SHAPE_C, OTHER_SHAPE_C, OTHER_SHAPE_F, TRANSPOSED_VIEW}

    public static Stream<Arguments> cases() {
        List<Arguments> arguments = new ArrayList<>();
        for (Nd4jBackend backend : BaseNd4jTestWithBackends.BACKENDS)
            for (DataType type : TYPES)
                for (YLayout layout : YLayout.values())
                    arguments.add(Arguments.of(type + "/" + layout, backend, type, layout));
        return arguments.stream();
    }

    public static Stream<Arguments> backends() {
        List<Arguments> arguments = new ArrayList<>();
        for (Nd4jBackend backend : BaseNd4jTestWithBackends.BACKENDS)
            arguments.add(Arguments.of(backend));
        return arguments.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    public void testDistanceFollowsLogicalOrder(String name, Nd4jBackend backend, DataType type, YLayout layout) {
        int length = ROWS * COLS;
        long[] xValues = new long[length];
        long[] yValues = new long[length];
        for (int k = 0; k < length; k++) {
            // 3..118: distinct and inside every integer type
            xValues[k] = 5L * k + 3;
            yValues[k] = k == FLIPPED_INDEX ? xValues[k] ^ FLIP : xValues[k];
        }
        INDArray x = Nd4j.createFromArray(xValues).castTo(type).reshape('c', ROWS, COLS);
        INDArray y = yOperand(yValues, type, layout);
        assertEquals(length, y.length(), name + ": y must hold as many elements as x");

        INDArray[] out = Nd4j.exec(new BitsHammingDistance(x, y));
        assertEquals(DataType.LONG, out[0].dataType(), name + ": output type");
        assertEquals(2L, out[0].getLong(0), name + ": popcount(x ^ y) over the logical order");

        INDArray[] same = Nd4j.exec(new BitsHammingDistance(x, yOperand(xValues, type, layout)));
        assertEquals(0L, same[0].getLong(0), name + ": equal logical values are at distance 0");
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("backends")
    public void testElementsWidenToSixtyFourBits(Nd4jBackend backend) {
        // BYTE -1 sign-extends to 64 set bits; UBYTE 255 zero-extends to 8
        INDArray signedX = Nd4j.createFromArray(new byte[]{-1, 0});
        INDArray signedY = Nd4j.createFromArray(new byte[]{0, 0});
        assertEquals(64L, Nd4j.exec(new BitsHammingDistance(signedX, signedY))[0].getLong(0), "BYTE -1 vs 0");

        INDArray unsignedX = Nd4j.createFromArray(255L, 0L).castTo(DataType.UBYTE);
        INDArray unsignedY = Nd4j.createFromArray(0L, 0L).castTo(DataType.UBYTE);
        assertEquals(8L, Nd4j.exec(new BitsHammingDistance(unsignedX, unsignedY))[0].getLong(0), "UBYTE 255 vs 0");

        INDArray intX = Nd4j.createFromArray(-2, 1);
        INDArray intY = Nd4j.createFromArray(1, 1);
        // -2 ^ 1 = -1: 64 set bits once widened
        assertEquals(64L, Nd4j.exec(new BitsHammingDistance(intX, intY))[0].getLong(0), "INT -2 vs 1");
    }

    // y holding `values` in logical C order, in the layout under test
    private static INDArray yOperand(long[] values, DataType type, YLayout layout) {
        INDArray flat = Nd4j.createFromArray(values).castTo(type);
        switch (layout) {
            case SAME_SHAPE_C:
                return flat.reshape('c', ROWS, COLS);
            case OTHER_SHAPE_C:
                return flat.reshape('c', COLS, ROWS);
            case OTHER_SHAPE_F:
                return flat.reshape('c', COLS, ROWS).dup('f');
            case TRANSPOSED_VIEW:
                // a [ROWS, COLS] view whose C-order values are `values`: the transpose of a [COLS, ROWS] array
                // laid out so that element (i, j) of the view is values[i * COLS + j]
                return flat.reshape('c', ROWS, COLS).transpose().dup('c').transpose();
            default:
                throw new IllegalArgumentException(layout.name());
        }
    }
}
