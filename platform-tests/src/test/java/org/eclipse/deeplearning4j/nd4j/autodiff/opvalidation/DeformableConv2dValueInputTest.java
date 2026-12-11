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
package org.eclipse.deeplearning4j.nd4j.autodiff.opvalidation;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeformableConv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeformableConv2DConfig;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

/**
 * deformable_conv2d's operands are value inputs (ADR-0131 / ADR-0166): each input admits ALL_FLOATS on its own, so a
 * call may mix float types, every non-empty operand is widened to the ADR-0166 floating join of output 0 (input 0's
 * type) and all floating value inputs, and the output (if narrower) is staged in that compute type and rounded once to
 * input 0's type. A mixed-type call must therefore produce exactly the bits of running the op with every operand
 * widened to that compute type and casting the result once to input 0's type.
 */
public class DeformableConv2dValueInputTest {

    private static final int BATCH = 2, IN_C = 4, OUT_C = 4, H = 6, W = 7, K = 3, GROUPS = 2, OFFSET_GROUPS = 2;

    static Stream<Arguments> cases() {
        List<Arguments> out = new ArrayList<>();
        // {input, weights, offsets, bias, mask}
        DataType[][] mixes = {
                {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16, DataType.HALF},
                {DataType.DOUBLE, DataType.FLOAT, DataType.FLOAT, DataType.FLOAT, DataType.FLOAT},
                {DataType.HALF, DataType.FLOAT, DataType.FLOAT, DataType.FLOAT, DataType.FLOAT},
                {DataType.BFLOAT16, DataType.DOUBLE, DataType.DOUBLE, DataType.DOUBLE, DataType.DOUBLE},
        };
        for (DataType[] mix : mixes)
            for (boolean bias : new boolean[]{false, true})
                for (boolean mask : new boolean[]{false, true})
                    out.add(Arguments.of(mix[0], mix[1], mix[2], mix[3], mix[4], bias, mask));
        return out.stream();
    }

    /** Deterministic values in [lo, lo + span), stepped so that neighbours differ and fractions are not dyadic. */
    private static INDArray values(long[] shape, int step, int modulus, double scale, double lo, DataType type) {
        long length = 1;
        for (long d : shape) length *= d;
        double[] v = new double[(int) length];
        for (int i = 0; i < v.length; i++) v[i] = ((i * (long) step) % modulus) * scale + lo;
        return Nd4j.createFromArray(v).reshape(shape).castTo(type);
    }

    private static INDArray run(INDArray x, INDArray w, INDArray offsets, INDArray bias, INDArray mask) {
        DeformableConv2DConfig config = new DeformableConv2DConfig(K, K, 1, 1, 1, 1, 1, 1, GROUPS, OFFSET_GROUPS, true);
        return Nd4j.exec(new DeformableConv2D(x, w, offsets, bias, mask, config))[0].dup('c');
    }

    private static INDArray castOrNull(INDArray array, DataType type) {
        return array == null ? null : array.castTo(type);
    }

    private static byte[] raw(INDArray array) {
        byte[] bytes = new byte[Math.toIntExact(array.length() * array.dataType().width())];
        array.data().asNio().duplicate().get(bytes);
        return bytes;
    }

    private static DataType widenedFloatJoin(DataType a, DataType b) {
        if (a == b) return a;
        if (a == DataType.DOUBLE || b == DataType.DOUBLE) return DataType.DOUBLE;
        return DataType.FLOAT;
    }

    private static DataType computeType(DataType xType, DataType wType, DataType offsetType,
                                        DataType biasType, boolean withBias,
                                        DataType maskType, boolean withMask) {
        DataType joined = widenedFloatJoin(widenedFloatJoin(xType, wType), offsetType);
        if (withBias) joined = widenedFloatJoin(joined, biasType);
        if (withMask) joined = widenedFloatJoin(joined, maskType);
        return joined;
    }

    @ParameterizedTest(name = "x={0} w={1} offsets={2} bias={3}:{5} mask={4}:{6}")
    @MethodSource("cases")
    void mixedFloatOperandsAreComputedInTheOutputType(DataType xType, DataType wType, DataType offsetType,
                                                      DataType biasType, DataType maskType, boolean withBias,
                                                      boolean withMask) {
        INDArray x = values(new long[]{BATCH, IN_C, H, W}, 37, 101, 1.0 / 17.0, -2.9, xType);
        INDArray w = values(new long[]{OUT_C, IN_C / GROUPS, K, K}, 11, 23, 1.0 / 9.0, -1.2, wType);
        // Offsets in [-2, 2): fractional sample positions, some outside the input.
        INDArray offsets = values(new long[]{BATCH, 2 * K * K * OFFSET_GROUPS, H, W}, 13, 29, 1.0 / 7.0, -2.0,
                offsetType);
        INDArray bias = withBias ? values(new long[]{OUT_C}, 3, 7, 0.25, -0.5, biasType) : null;
        INDArray mask = withMask ? values(new long[]{BATCH, K * K * OFFSET_GROUPS, H, W}, 7, 11, 0.1, 0.0, maskType)
                : null;

        DataType compType = computeType(xType, wType, offsetType, biasType, withBias, maskType, withMask);
        INDArray mixed = run(x, w, offsets, bias, mask);
        INDArray uniform = run(x.castTo(compType), w.castTo(compType), offsets.castTo(compType),
                castOrNull(bias, compType), castOrNull(mask, compType));
        if (compType != xType) {
            uniform = uniform.castTo(xType);
        }

        assertEquals(xType, mixed.dataType(), "the output takes input 0's type");
        assertArrayEquals(uniform.shape(), mixed.shape(), "output shape");
        assertArrayEquals(raw(uniform), raw(mixed),
                "a mixed-type call must equal the widened ADR-0166 compute-type call rounded once to input 0's type");
    }

    /**
     * A mask given without a bias is the op's mask (input 4), not its bias: the Java builders hold input 3 open with
     * an empty bias the op reads as none. The op seeds its sum with the bias, so an absent bias and a zero bias give
     * the same bits; the mask must also change the result.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("floatTypes")
    void maskWithoutBiasIsTheMask(DataType type) {
        INDArray x = values(new long[]{BATCH, IN_C, H, W}, 37, 101, 1.0 / 17.0, -2.9, type);
        INDArray w = values(new long[]{OUT_C, IN_C / GROUPS, K, K}, 11, 23, 1.0 / 9.0, -1.2, type);
        INDArray offsets = values(new long[]{BATCH, 2 * K * K * OFFSET_GROUPS, H, W}, 13, 29, 1.0 / 7.0, -2.0, type);
        INDArray mask = values(new long[]{BATCH, K * K * OFFSET_GROUPS, H, W}, 7, 11, 0.1, 0.0, type);

        INDArray maskOnly = run(x, w, offsets, null, mask);
        INDArray zeroBias = run(x, w, offsets, Nd4j.zeros(type, OUT_C), mask);
        INDArray neither = run(x, w, offsets, null, null);

        assertArrayEquals(raw(zeroBias), raw(maskOnly), "a mask without a bias must act as the mask");
        assertFalse(Arrays.equals(raw(neither), raw(maskOnly)), "the mask must change the result");
    }

    static Stream<DataType> floatTypes() {
        return Stream.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16);
    }
}
