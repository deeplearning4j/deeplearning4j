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
package org.eclipse.deeplearning4j.nd4j.linalg.convolution;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.MaxPoolWithArgmax;
import org.nd4j.linalg.api.ops.impl.layers.convolution.MaxPooling2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * max_pool_with_argmax: values must equal maxpool2d for the same iArgs, indices must follow the TensorFlow
 * MaxPoolWithArgmax flat-index contract ((b*H+y)*W+x)*C+c / (y*W+x)*C+c with the first max in scan order winning
 * ties, and doDiff must scatter-add the upstream values-gradient back to the argmax positions.
 */
public class MaxPoolWithArgmaxTest {

    private static Pooling2DConfig config(PaddingMode mode, boolean nhwc, long stride, long dilation) {
        return Pooling2DConfig.builder().kH(3).kW(3).sH(stride).sW(stride).dH(dilation).dW(dilation)
                .paddingMode(mode).isNHWC(nhwc).build();
    }

    static Stream<Arguments> poolingConfigs() {
        List<Arguments> cases = new ArrayList<>();
        for (PaddingMode mode : new PaddingMode[]{PaddingMode.SAME, PaddingMode.VALID}) {
            for (boolean nhwc : new boolean[]{false, true}) {
                for (long stride : new long[]{1, 2}) {
                    for (long dilation : new long[]{1, 2}) {
                        cases.add(Arguments.of(mode, nhwc, stride, dilation));
                    }
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}_{1}_stride{2}_dilation{3}")
    @MethodSource("poolingConfigs")
    void valuesMatchMaxpool2d(PaddingMode mode, boolean nhwc, long stride, long dilation) {
        long batch = 2, channels = 3, height = 11, width = 13;
        long[] shape = nhwc ? new long[]{batch, height, width, channels} : new long[]{batch, channels, height, width};
        INDArray input = Nd4j.rand(DataType.FLOAT, shape).subi(0.5);

        INDArray expectedValues = Nd4j.exec(new MaxPooling2D(input, config(mode, nhwc, stride, dilation)))[0];
        INDArray[] results = Nd4j.exec(new MaxPoolWithArgmax(input.dup(), config(mode, nhwc, stride, dilation)));

        String ctx = mode + "/" + (nhwc ? "NHWC" : "NCHW") + "/stride" + stride + "/dilation" + dilation;
        assertArrayEquals(expectedValues.shape(), results[0].shape(), ctx + ": values shape");
        assertArrayEquals(expectedValues.shape(), results[1].shape(), ctx + ": indices shape");
        assertEquals(DataType.INT64, results[1].dataType(), ctx + ": default indices dtype");
        assertArrayEquals(expectedValues.dup('c').data().asFloat(), results[0].dup('c').data().asFloat(), 1e-6f,
                ctx + ": values vs maxpool2d");
    }

    /**
     * 2x2, non-overlapping (stride 2) windows over a hand-picked 4x4 NCHW grid with three distinct tie scenarios:
     * a 2-way tie resolved by column, a 2-way tie resolved by row, and a 4-way tie resolved by scan order. Verifies
     * both the includeBatchInIndex=false (per-example) and =true (global) flat-index contracts in the same input by
     * duplicating the grid across two batch examples.
     */
    @ParameterizedTest(name = "includeBatchInIndex={0}")
    @ValueSource(booleans = {false, true})
    void indicesMatchHandComputedReferenceWithTies(boolean includeBatchInIndex) {
        float[][] grid = {
                {1, 5, 2, 2},
                {5, 1, 0, 0},
                {3, 3, 9, 9},
                {3, 3, 9, 8}
        };
        float[] flatOneBatch = new float[16];
        for (int y = 0; y < 4; y++)
            for (int x = 0; x < 4; x++)
                flatOneBatch[y * 4 + x] = grid[y][x];

        float[] data = new float[32];
        System.arraycopy(flatOneBatch, 0, data, 0, 16);
        System.arraycopy(flatOneBatch, 0, data, 16, 16);
        INDArray input = Nd4j.create(data, new long[]{2, 1, 4, 4}, 'c');

        Pooling2DConfig cfg = Pooling2DConfig.builder().kH(2).kW(2).sH(2).sW(2).paddingMode(PaddingMode.VALID)
                .isNHWC(false).build();
        INDArray[] results = Nd4j.exec(new MaxPoolWithArgmax(input, null, null, cfg, includeBatchInIndex));
        INDArray values = results[0];
        INDArray indices = results[1];

        assertArrayEquals(new long[]{2, 1, 2, 2}, values.shape(), "values shape");
        assertArrayEquals(new long[]{2, 1, 2, 2}, indices.shape(), "indices shape");

        float[] expectedValues = {5, 2, 3, 9};
        long[] expectedLocalIndex = {1, 2, 8, 10};

        for (int b = 0; b < 2; b++) {
            long batchOffset = includeBatchInIndex ? (long) b * 16L : 0L;
            for (int oh = 0; oh < 2; oh++) {
                for (int ow = 0; ow < 2; ow++) {
                    int flat = oh * 2 + ow;
                    assertEquals(expectedValues[flat], values.getFloat(b, 0, oh, ow), 1e-6f,
                            "value b=" + b + " oh=" + oh + " ow=" + ow);
                    assertEquals(expectedLocalIndex[flat] + batchOffset, indices.getLong(b, 0, oh, ow),
                            "index b=" + b + " oh=" + oh + " ow=" + ow);
                }
            }
        }
    }

    static Stream<DataType> dtypes() {
        return Stream.of(DataType.FLOAT, DataType.HALF, DataType.DOUBLE, DataType.INT);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("dtypes")
    void dtypesPropagateAndMatchBruteForceReference(DataType dtype) {
        INDArray base = Nd4j.create(new double[]{
                1, 5, 2, 2,
                5, 1, 0, 0,
                3, 3, 9, 9,
                3, 3, 9, 8
        }, new long[]{1, 1, 4, 4}, 'c').castTo(dtype);

        Pooling2DConfig cfg = Pooling2DConfig.builder().kH(2).kW(2).sH(2).sW(2).paddingMode(PaddingMode.VALID)
                .isNHWC(false).build();
        INDArray[] results = Nd4j.exec(new MaxPoolWithArgmax(base, cfg));

        assertEquals(dtype, results[0].dataType(), "values dtype must match input dtype");
        assertEquals(DataType.INT64, results[1].dataType(), "default indices dtype must be INT64");

        double[] expectedValues = {5, 2, 3, 9};
        for (int oh = 0; oh < 2; oh++) {
            for (int ow = 0; ow < 2; ow++) {
                assertEquals(expectedValues[oh * 2 + ow], results[0].getDouble(0, 0, oh, ow), 1e-2,
                        "value at oh=" + oh + " ow=" + ow + " dtype=" + dtype);
            }
        }
    }

    /**
     * DECLARE_TYPES(max_pool_with_argmax) used to exclude BOOL from output0 even though its native kernel
     * (helpers/cpu/max_pooling.cpp maxPoolingFunctor_, instantiated over SD_COMMON_TYPES) already handles it:
     * maxFoldSeed&lt;bool&gt;() is DataTypeUtils::min&lt;bool&gt;() = false, and a plain '&gt;' comparison makes the
     * fold a logical OR over the window. Every 2x2 window in this grid holds at least one nonzero tap, so every
     * pooled value is true.
     */
    @Test
    void boolValuesMatchOrReductionReference() {
        INDArray base = Nd4j.create(new double[]{
                1, 5, 2, 2,
                5, 1, 0, 0,
                3, 3, 9, 9,
                3, 3, 9, 8
        }, new long[]{1, 1, 4, 4}, 'c').castTo(DataType.BOOL);

        Pooling2DConfig cfg = Pooling2DConfig.builder().kH(2).kW(2).sH(2).sW(2).paddingMode(PaddingMode.VALID)
                .isNHWC(false).build();
        INDArray[] results = Nd4j.exec(new MaxPoolWithArgmax(base, cfg));

        assertEquals(DataType.BOOL, results[0].dataType(), "values dtype must match input dtype");
        assertEquals(DataType.INT64, results[1].dataType(), "default indices dtype must be INT64");

        for (int oh = 0; oh < 2; oh++) {
            for (int ow = 0; ow < 2; ow++) {
                assertEquals(1.0, results[0].getDouble(0, 0, oh, ow), 1e-12,
                        "every window here has a nonzero tap, oh=" + oh + " ow=" + ow);
            }
        }
    }

    @Test
    void gradcheckArrayTypedInput() {
        DataType prevFloat = Nd4j.defaultFloatingPointType();
        DataType prevData = Nd4j.dataType();
        Nd4j.setDefaultDataTypes(DataType.DOUBLE, DataType.DOUBLE);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable leaf = sd.var("leaf", Nd4j.rand(DataType.DOUBLE, new long[]{2, 2, 5, 5}).subi(0.5));
            // .mul(1.0) makes this an ARRAY-type variable (an op output), not a leaf VAR/PLACEHOLDER.
            SDVariable arrayTypedInput = leaf.mul(1.0);

            Pooling2DConfig cfg = Pooling2DConfig.builder().kH(2).kW(2).sH(1).sW(1).paddingMode(PaddingMode.VALID)
                    .isNHWC(false).build();
            SDVariable[] out = new MaxPoolWithArgmax(sd, arrayTypedInput, cfg).outputVariables();
            SDVariable values = out[0];

            SDVariable weight = sd.var("w", Nd4j.rand(DataType.DOUBLE, new long[]{2, 2, 4, 4}).addi(0.5));
            values.mul(weight).sum().markAsLoss();

            assertTrue(GradCheckUtil.checkGradients(sd, null),
                    "Grad check failed for max_pool_with_argmax (ARRAY-typed input)");
        } finally {
            Nd4j.setDefaultDataTypes(prevData, prevFloat);
        }
    }
}
