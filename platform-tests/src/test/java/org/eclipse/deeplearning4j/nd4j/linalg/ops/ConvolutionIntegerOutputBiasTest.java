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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;

/**
 * conv2d into a caller-supplied integer output beside a floating bias (conv2d admits {ALL_FLOATS, ALL_INTS} for both,
 * conv2d.cpp). The convolution computes in the join of the output and every operand (convolution_output_type.h
 * convolutionComputeType): INT32 data and weights with a FLOAT bias compute in FLOAT, the bias adds at its own value,
 * and the result rounds into the INT32 output once, by native's saturating float-to-int cast (truncation toward zero).
 * Before the fix the compute target was the INT32 output itself, and addBias rounded the bias into it before the add:
 * -1.5 became -1 and -0.5 became 0.
 *
 * <p>DSP allocates every output by the native shape function, which gives FLOAT here; a supplied integer output is an
 * eager call's (Nd4j.exec with outputs), so that is how this test runs.
 *
 * <p>Expected before the fix: RED (every positive sum with bias -1.5 was one too large). With it: GREEN on nd4j-native
 * and nd4j-cuda-12.9.
 */
@NativeTag
public class ConvolutionIntegerOutputBiasTest extends BaseNd4jTestWithBackends {

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void suppliedIntegerOutputComputesInTheJoin(Nd4jBackend backend) {
        Conv2DConfig cfg = Conv2DConfig.builder().kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID).dataFormat(Conv2DConfig.NCHW).build();
        // Positive integers, so every sum is positive and truncation toward zero is a floor.
        INDArray x = Nd4j.linspace(1, 18, 18, DataType.FLOAT).reshape(1, 2, 3, 3).castTo(DataType.INT32);
        INDArray w = Nd4j.createFromArray(new float[]{1, 2, 1, 1, 2, 1, 1, 2, 1, 1, 2, 2, 1, 1, 1, 2})
                .reshape(2, 2, 2, 2).castTo(DataType.INT32);
        INDArray bias = Nd4j.createFromArray(new float[]{-1.5f, -0.5f});

        INDArray out = Nd4j.create(DataType.INT32, 1, 2, 2, 2);
        Nd4j.exec(new Conv2D(x, w, bias, out, cfg));

        // The same convolution in FLOAT (every product and sum of these integers is exact there), then one saturating
        // cast into INT32.
        INDArray wide = Nd4j.exec(new Conv2D(x.castTo(DataType.FLOAT), w.castTo(DataType.FLOAT), bias, null, cfg))[0];
        INDArray expected = wide.castTo(DataType.INT32);
        assertEquals(DataType.INT32, out.dataType());
        assertEquals(expected, out, "conv2d into a supplied INT32 output with a FLOAT bias computes in FLOAT and "
                + "rounds once; got " + out + ", expected " + expected);

        // The witness separates the two semantics: the bias rounded into INT32 first (trunc: -1 and 0) is different.
        INDArray narrowed = Nd4j.create(DataType.INT32, 1, 2, 2, 2);
        Nd4j.exec(new Conv2D(x, w, bias.castTo(DataType.INT32), narrowed, cfg));
        assertNotEquals(expected, narrowed, "the bias rounded into the output first must give another result");
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
