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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.AvgPooling3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.MaxPooling3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling3DConfig;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

/**
 * Regression coverage for the pool3d-int-shape coordinator finding: every pre-existing
 * avgpool3dnew/maxpool3dnew shape test used SYMMETRIC-ish per-axis kernel/padding (the only
 * asymmetric case was W-only, see {@link PoolingIntTruncationParityTest}), so a D/H/W axis
 * mix-up in the shape computation (iD/iH/iW extraction, or kD/kH/kW, pD/pH/pW, dD/dH/dW routing
 * into {@code ConvolutionUtils::calcOutSizePool3D}) could in principle hide behind coincidentally
 * matching output extents. Every case below uses a DISTINCT input size, kernel size, and padding
 * value on each of D/H/W (iD=2,iH=3,iW=4; kD=1,kH=2,kW=3; pD=0,pH=1,pW=0), with input data chosen
 * so that a D&lt;-&gt;H, H&lt;-&gt;W, or D&lt;-&gt;W swap of either the output axis position or the
 * per-axis kernel/padding arguments changes the result -- the full output array is checked
 * exactly, not just its shape, so a value-level mix-up is caught too.
 *
 * <p>Window layout (identical for every case): D is trivial (kD=1, pD=0 -&gt; oD=iD=2, one-to-one,
 * never overlaps). W is trivial VALID (kW=3, pW=0, iW=4 -&gt; oW=2, always a full 3-wide window, no
 * padding). H is the only padded axis (kH=2, pH=1, iH=3 -&gt; oH=4), with per-output real-element
 * windows {{h0},{h0,h1},{h1,h2},{h2}} (sizes 1,2,2,1) -- the same proven padded-window shape
 * already exercised on the W axis by {@link PoolingIntTruncationParityTest}, rotated onto H here
 * specifically so a H&lt;-&gt;W argument swap is detectable.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class Pooling3DAsymmetricAxisShapeTest extends BaseNd4jTestWithBackends {

    private static final DataType[] INT_TYPES = {DataType.INT32, DataType.INT8, DataType.UINT8};
    private static final DataType[] FLOAT_TYPES = {DataType.FLOAT, DataType.DOUBLE};

    private static final long[] IN_SHAPE = {1, 1, 2, 3, 4};   // [bS, iC, iD=2, iH=3, iW=4]
    private static final long[] OUT_SHAPE = {1, 1, 2, 4, 2};  // [bS, iC, oD=2, oH=4, oW=2]

    private static Pooling3DConfig config() {
        return Pooling3DConfig.builder()
                .kD(1).kH(2).kW(3)
                .sD(1).sH(1).sW(1)
                .pD(0).pH(1).pW(0)
                .dD(1).dH(1).dW(1)
                .isNCDHW(true)
                .build();
    }

    private static INDArray array(DataType type, long[] shape, double... data) {
        return Nd4j.createFromArray(data).castTo(type).reshape('c', shape);
    }

    private static double[] flat(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    // Value depends only on h (replicated identically across d and w): h=0,1,2 -> 10,20,30.
    // avgpool3dnew excludes padding from the divisor, so every window average below is an exact
    // integer quotient (no truncation ambiguity): oh=0 -> 30/3=10, oh=1 -> 90/6=15,
    // oh=2 -> 150/6=25, oh=3 -> 90/3=30. Constant across d and ow since the input is.
    private static final double[] AVG_INPUT = {
            10, 10, 10, 10, 20, 20, 20, 20, 30, 30, 30, 30,
            10, 10, 10, 10, 20, 20, 20, 20, 30, 30, 30, 30
    };
    private static final double[] AVG_EXPECTED = {
            10, 10, 15, 15, 25, 25, 30, 30,
            10, 10, 15, 15, 25, 25, 30, 30
    };

    // Value = flat (d,h,w) index + 1 (1..24), strictly increasing in w, then h, then d, so every
    // window's argmax is unambiguous and a D/H/W mix-up of either axis values or shape-slot
    // placement changes the result.
    private static final double[] MAX_INPUT = {
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
            13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24
    };
    private static final double[] MAX_EXPECTED = {
            3, 4, 7, 8, 11, 12, 11, 12,
            15, 16, 19, 20, 23, 24, 23, 24
    };

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAvgPool3dAsymmetricAxisShapeInt(Nd4jBackend backend) {
        for (DataType type : INT_TYPES) {
            INDArray x = array(type, IN_SHAPE, AVG_INPUT);
            INDArray out = Nd4j.exec(new AvgPooling3D(x, config()))[0];
            assertArrayEquals(OUT_SHAPE, out.shape(), type + " avgpool3dnew asymmetric-axis shape");
            assertArrayEquals(AVG_EXPECTED, flat(out), 0.0, type + " avgpool3dnew asymmetric-axis values");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMaxPool3dAsymmetricAxisShapeInt(Nd4jBackend backend) {
        for (DataType type : INT_TYPES) {
            INDArray x = array(type, IN_SHAPE, MAX_INPUT);
            INDArray out = Nd4j.exec(new MaxPooling3D(x, config()))[0];
            assertArrayEquals(OUT_SHAPE, out.shape(), type + " maxpool3dnew asymmetric-axis shape");
            assertArrayEquals(MAX_EXPECTED, flat(out), 0.0, type + " maxpool3dnew asymmetric-axis values");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAvgPool3dAsymmetricAxisShapeFloat(Nd4jBackend backend) {
        for (DataType type : FLOAT_TYPES) {
            INDArray x = array(type, IN_SHAPE, AVG_INPUT);
            INDArray out = Nd4j.exec(new AvgPooling3D(x, config()))[0];
            assertArrayEquals(OUT_SHAPE, out.shape(), type + " avgpool3dnew asymmetric-axis shape");
            assertArrayEquals(AVG_EXPECTED, flat(out), 1e-5, type + " avgpool3dnew asymmetric-axis values");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMaxPool3dAsymmetricAxisShapeFloat(Nd4jBackend backend) {
        for (DataType type : FLOAT_TYPES) {
            INDArray x = array(type, IN_SHAPE, MAX_INPUT);
            INDArray out = Nd4j.exec(new MaxPooling3D(x, config()))[0];
            assertArrayEquals(OUT_SHAPE, out.shape(), type + " maxpool3dnew asymmetric-axis shape");
            assertArrayEquals(MAX_EXPECTED, flat(out), 1e-5, type + " maxpool3dnew asymmetric-axis values");
        }
    }
}
