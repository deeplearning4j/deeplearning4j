/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * conv2d over one integer type T (input, weights, bias and a caller-supplied output all T) is native's
 * ConvolutionUtils::conv2d in T: im2col in T, MmulHelper's usualGemm&lt;T, T, T&gt; accumulating in
 * WrappingArithmeticOf&lt;AggregateType&lt;T&gt;&gt; (INT8/INT16 in INT32, INT32/INT64 in themselves) and narrowed to T once,
 * then addBias in T. The UINT8/INT8 x INT8 quantized branch (int32 accumulator, FLOAT32 output) is taken only for a
 * floating output (conv2d.cpp), so an INT8 output is this product too. The oracle sums in Java long, whose wrap is
 * modulo 2^64 and so agrees with every narrower accumulator's wrap modulo the storage width.
 */
public class Conv2dIntegerOutputNativeTest {

    private static final int BATCH = 1, IN_CHANNELS = 2, HEIGHT = 4, WIDTH = 4, KERNEL = 2, OUT_CHANNELS = 3;
    private static final int OUT_HEIGHT = HEIGHT - KERNEL + 1, OUT_WIDTH = WIDTH - KERNEL + 1;

    static Stream<Arguments> integerTypes() {
        List<Arguments> cases = new ArrayList<>();
        for (DataType type : new DataType[] {DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64}) {
            for (boolean nchw : new boolean[] {true, false}) {
                for (boolean bias : new boolean[] {false, true}) cases.add(Arguments.of(type, nchw, bias));
            }
        }
        return cases.stream();
    }

    // Magnitudes that wrap INT8 (and the INT8 bias add) and INT32's accumulator; INT64 stays in range.
    // Switch labels name the enum constants: INT8/INT16/INT32 are static aliases of BYTE/SHORT/INT (DataType.java).
    private static long magnitudeOf(DataType type) {
        switch (type) {
            case BYTE: return 100;
            case SHORT: return 30000;
            case INT: return 2_000_000_000L;
            default: return 1000;
        }
    }

    private static long[] values(int count, long magnitude, int salt) {
        long[] out = new long[count];
        for (int i = 0; i < count; i++) {
            long step = ((long) (i * 37 + salt * 11) % 201) - 100;
            out[i] = step * magnitude / 100;
        }
        return out;
    }

    private static long narrow(DataType type, long value) {
        switch (type) {
            case BYTE: return (byte) value;
            case SHORT: return (short) value;
            case INT: return (int) value;
            default: return value;
        }
    }

    @ParameterizedTest(name = "conv2d {0} -> {0} nchw={1} bias={2}")
    @MethodSource("integerTypes")
    void conv2dIntegerOutputIsNativesIntegerGemm(DataType type, boolean nchw, boolean withBias) {
        long magnitude = magnitudeOf(type);
        // Logical NCHW input x[c][h][w] and weights w[kh][kw][ic][oc] (wFormat 0).
        long[] x = values(IN_CHANNELS * HEIGHT * WIDTH, magnitude, 1);
        long[] w = values(KERNEL * KERNEL * IN_CHANNELS * OUT_CHANNELS, magnitude, 2);
        long[] b = values(OUT_CHANNELS, magnitude, 3);

        INDArray inputNchw = Nd4j.createFromArray(x).reshape(BATCH, IN_CHANNELS, HEIGHT, WIDTH);
        INDArray input = (nchw ? inputNchw : inputNchw.permute(0, 2, 3, 1).dup('c')).castTo(type);
        INDArray weights = Nd4j.createFromArray(w).reshape(KERNEL, KERNEL, IN_CHANNELS, OUT_CHANNELS).castTo(type);
        INDArray bias = Nd4j.createFromArray(b).castTo(type);
        long[] outShape = nchw ? new long[] {BATCH, OUT_CHANNELS, OUT_HEIGHT, OUT_WIDTH}
                               : new long[] {BATCH, OUT_HEIGHT, OUT_WIDTH, OUT_CHANNELS};
        INDArray output = Nd4j.create(type, outShape);

        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("conv2d")
                .addInputs(input, weights)
                .addOutputs(output)
                // kH, kW, sH, sW, pH, pW, dH, dW, isSameMode, layout (0 = NCHW, 1 = NHWC), wFormat
                .addIntegerArguments(KERNEL, KERNEL, 1, 1, 0, 0, 1, 1, 0, nchw ? 0 : 1, 0);
        if (withBias) {
            builder = DynamicCustomOp.builder("conv2d")
                    .addInputs(input, weights, bias)
                    .addOutputs(output)
                    .addIntegerArguments(KERNEL, KERNEL, 1, 1, 0, 0, 1, 1, 0, nchw ? 0 : 1, 0);
        }
        Nd4j.exec(builder.build());

        assertEquals(type, output.dataType(), "conv2d keeps the caller's integer output type");
        for (int oc = 0; oc < OUT_CHANNELS; oc++) {
            for (int oh = 0; oh < OUT_HEIGHT; oh++) {
                for (int ow = 0; ow < OUT_WIDTH; ow++) {
                    long sum = 0;
                    for (int kh = 0; kh < KERNEL; kh++)
                        for (int kw = 0; kw < KERNEL; kw++)
                            for (int ic = 0; ic < IN_CHANNELS; ic++)
                                sum += x[(ic * HEIGHT + oh + kh) * WIDTH + ow + kw]
                                        * w[((kh * KERNEL + kw) * IN_CHANNELS + ic) * OUT_CHANNELS + oc];
                    long expected = narrow(type, sum);
                    if (withBias) expected = narrow(type, expected + b[oc]);
                    long actual = nchw ? output.getLong(0, oc, oh, ow) : output.getLong(0, oh, ow, oc);
                    assertEquals(expected, actual, "conv2d " + type + " nchw=" + nchw + " bias=" + withBias
                            + " at oc=" + oc + " oh=" + oh + " ow=" + ow);
                }
            }
        }
    }

    @Test
    void quantizedPairWithoutAnOutputStillWritesFloat32() {
        INDArray input = Nd4j.createFromArray(values(IN_CHANNELS * HEIGHT * WIDTH, 100, 1))
                .reshape(BATCH, IN_CHANNELS, HEIGHT, WIDTH).castTo(DataType.INT8);
        INDArray weights = Nd4j.createFromArray(values(KERNEL * KERNEL * IN_CHANNELS * OUT_CHANNELS, 100, 2))
                .reshape(KERNEL, KERNEL, IN_CHANNELS, OUT_CHANNELS).castTo(DataType.INT8);
        INDArray[] result = Nd4j.exec(DynamicCustomOp.builder("conv2d")
                .addInputs(input, weights)
                .addIntegerArguments(KERNEL, KERNEL, 1, 1, 0, 0, 1, 1, 0, 0, 0)
                .build());
        assertEquals(DataType.FLOAT, result[0].dataType(),
                "the default INT8 x INT8 conv2d output is the quantized contract's FLOAT32");
    }
}
