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
import org.nd4j.linalg.api.ops.impl.layers.convolution.AvgPooling2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.AvgPooling3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.MaxPoolWithArgmax;
import org.nd4j.linalg.api.ops.impl.layers.convolution.MaxPooling3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.MaxPooling2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling3DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling3DConfig;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

/**
 * avgpool2d/avgpool3dnew/maxpool3dnew(_bp) now admit INT32/INT8/UINT8 (DECLARE_TYPES widened alongside the
 * CPU/CUDA kernel selectors in convolutions_pooling{2d,3d,3dBP}.{cpp,cu}). This class is backend-agnostic
 * (runs on both nd4j-native and nd4j-cuda-12.9 via {@link BaseNd4jTestWithBackends}, unlike
 * {@link OneDnnDerivedPoolParityTest} which is CPU-only) and checks EXACT native integer arithmetic against
 * hand-computed values, not a tolerance band: average pooling divides a window sum by its element count with
 * plain integer division (truncation toward zero), so every case below picks data whose true quotient has a
 * fractional part of exactly .5 -- round-to-nearest-even would produce a different integer than truncation --
 * making a truncate-vs-round regression (e.g. a backend accidentally routing through a rounding divide)
 * fail loudly instead of passing by coincidence.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class PoolingIntTruncationParityTest extends BaseNd4jTestWithBackends {

    private static final DataType[] INT_TYPES = {DataType.INT32, DataType.INT8, DataType.UINT8};

    private static INDArray intArray(DataType type, long[] shape, double... data) {
        return Nd4j.createFromArray(data).castTo(type).reshape('c', shape);
    }

    private static double[] flat(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    private static void assertExact(String what, double[] expected, INDArray actual, long[] expectedShape) {
        assertArrayEquals(expectedShape, actual.shape(), what + ": shape");
        assertArrayEquals(expected, flat(actual), 0.0, what);
    }

    // ------------------------------------------------------------------------------------------------------------
    // 2D avg, forward + backward: single 2x2 window, sum=6 -> true quotient 1.5 (tie). Truncation gives 1;
    // round-to-nearest-even would give 2. avgpool2d(_bp) kernels (pooling2d_/pooling2dBP_, CPU and CUDA)
    // divide with plain integer '/', so the correct answer here is 1, never 2.
    // ------------------------------------------------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAvgPool2dForwardAndBackwardIntTruncation(Nd4jBackend backend) {
        for (DataType type : INT_TYPES) {
            INDArray x = intArray(type, new long[]{1, 1, 2, 2}, 1, 1, 2, 2);

            Pooling2DConfig fwdConfig = Pooling2DConfig.builder()
                    .kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .isNHWC(false).divisor(Pooling2D.Divisor.EXCLUDE_PADDING).paddingMode(PaddingMode.VALID)
                    .build();
            INDArray out = Nd4j.exec(new AvgPooling2D(x, fwdConfig))[0];
            assertExact(type + " avgpool2d forward", new double[]{1}, out, new long[]{1, 1, 1, 1});

            Pooling2DConfig bpConfig = Pooling2DConfig.builder()
                    .kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .isNHWC(false).divisor(Pooling2D.Divisor.EXCLUDE_PADDING).paddingMode(PaddingMode.VALID)
                    .type(Pooling2D.Pooling2DType.AVG)
                    .build();
            INDArray gradO = intArray(type, new long[]{1, 1, 1, 1}, 6);
            Pooling2DDerivative bp = new Pooling2DDerivative(x, gradO, null, bpConfig);
            INDArray gradI = Nd4j.exec(bp)[0];
            assertExact(type + " avgpool2d_bp", new double[]{1, 1, 1, 1}, gradI, new long[]{1, 1, 2, 2});
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // 3D avg, forward + backward: single 2x2x2 window (the whole volume), sum=12 -> true quotient 1.5 (tie),
    // same truncation-sensitive data as the 2D case above (ratio preserved: 12/8 == 6/4 == 1.5).
    // ------------------------------------------------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAvgPool3dForwardAndBackwardIntTruncation(Nd4jBackend backend) {
        for (DataType type : INT_TYPES) {
            INDArray x = intArray(type, new long[]{1, 1, 2, 2, 2}, 1, 1, 1, 1, 2, 2, 2, 2);

            Pooling3DConfig fwdConfig = Pooling3DConfig.builder()
                    .kD(2).kH(2).kW(2).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                    .isNCDHW(true)
                    .build();
            INDArray out = Nd4j.exec(new AvgPooling3D(x, fwdConfig))[0];
            assertExact(type + " avgpool3dnew forward", new double[]{1}, out, new long[]{1, 1, 1, 1, 1});

            Pooling3DConfig bpConfig = Pooling3DConfig.builder()
                    .kD(2).kH(2).kW(2).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                    .isNCDHW(true)
                    .build();
            INDArray gradO = intArray(type, new long[]{1, 1, 1, 1, 1}, 12);
            Pooling3DDerivative bp = Pooling3DDerivative.derivativeBuilder()
                    .inputArrays(new INDArray[]{x, gradO})
                    .pooling3DConfig(bpConfig)
                    .type(Pooling3D.Pooling3DType.AVG)
                    .build();
            INDArray gradI = Nd4j.exec(bp)[0];
            assertExact(type + " avgpool3dnew_bp", new double[]{1, 1, 1, 1, 1, 1, 1, 1}, gradI,
                    new long[]{1, 1, 2, 2, 2});
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // 3D avg, forward + backward with an explicit padded window (VALID mode with pW=1, exclude-padding
    // divisor): iW=2, kW=2, sW=1, pW=1 gives oW=3 with per-output window sizes {1, 2, 1} (the middle window
    // is the only one NOT clipped by padding). x={3,4} makes the middle window's sum 7 -> true quotient 3.5
    // (tie): truncation gives 3, round-to-nearest-even would give 4.
    // ------------------------------------------------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAvgPool3dPaddedWindowIntTruncation(Nd4jBackend backend) {
        for (DataType type : INT_TYPES) {
            INDArray x = intArray(type, new long[]{1, 1, 1, 1, 2}, 3, 4);

            Pooling3DConfig fwdConfig = Pooling3DConfig.builder()
                    .kD(1).kH(1).kW(2).sD(1).sH(1).sW(1).pD(0).pH(0).pW(1).dD(1).dH(1).dW(1)
                    .isNCDHW(true)
                    .build();
            INDArray out = Nd4j.exec(new AvgPooling3D(x, fwdConfig))[0];
            // ow=0: window={x0}/1=3; ow=1: window={x0,x1}=7/2=3 (truncated tie); ow=2: window={x1}/1=4.
            assertExact(type + " avgpool3dnew forward padded window", new double[]{3, 3, 4}, out,
                    new long[]{1, 1, 1, 1, 3});

            Pooling3DConfig bpConfig = Pooling3DConfig.builder()
                    .kD(1).kH(1).kW(2).sD(1).sH(1).sW(1).pD(0).pH(0).pW(1).dD(1).dH(1).dW(1)
                    .isNCDHW(true)
                    .build();
            INDArray gradO = intArray(type, new long[]{1, 1, 1, 1, 3}, 10, 7, 10);
            Pooling3DDerivative bp = Pooling3DDerivative.derivativeBuilder()
                    .inputArrays(new INDArray[]{x, gradO})
                    .pooling3DConfig(bpConfig)
                    .type(Pooling3D.Pooling3DType.AVG)
                    .build();
            INDArray gradI = Nd4j.exec(bp)[0];
            // gradI[0] = g0/1 + g1/2 = 10 + (7/2=3 truncated) = 13; gradI[1] = g1/2 + g2/1 = 3 + 10 = 13.
            assertExact(type + " avgpool3dnew_bp padded window", new double[]{13, 13}, gradI,
                    new long[]{1, 1, 1, 1, 2});
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // 3D max, forward + backward with the same explicit padded window as testAvgPool3dPaddedWindowIntTruncation
    // above (iW=2, kW=2, sW=1, pW=1 gives oW=3 with per-output window sizes {1, 2, 1}). Max has no truncation
    // question, but a padded-window shape or argmax-index bug would still show up here.
    // ------------------------------------------------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMaxPool3dPaddedWindowIntTruncation(Nd4jBackend backend) {
        for (DataType type : INT_TYPES) {
            INDArray x = intArray(type, new long[]{1, 1, 1, 1, 2}, 3, 4);

            Pooling3DConfig fwdConfig = Pooling3DConfig.builder()
                    .kD(1).kH(1).kW(2).sD(1).sH(1).sW(1).pD(0).pH(0).pW(1).dD(1).dH(1).dW(1)
                    .isNCDHW(true)
                    .build();
            INDArray out = Nd4j.exec(new MaxPooling3D(x, fwdConfig))[0];
            // ow=0: window={x0}=3; ow=1: window={x0,x1}=max(3,4)=4; ow=2: window={x1}=4.
            assertExact(type + " maxpool3dnew forward padded window", new double[]{3, 4, 4}, out,
                    new long[]{1, 1, 1, 1, 3});

            Pooling3DConfig bpConfig = Pooling3DConfig.builder()
                    .kD(1).kH(1).kW(2).sD(1).sH(1).sW(1).pD(0).pH(0).pW(1).dD(1).dH(1).dW(1)
                    .isNCDHW(true)
                    .build();
            INDArray gradO = intArray(type, new long[]{1, 1, 1, 1, 3}, 10, 7, 10);
            Pooling3DDerivative bp = Pooling3DDerivative.derivativeBuilder()
                    .inputArrays(new INDArray[]{x, gradO})
                    .pooling3DConfig(bpConfig)
                    .type(Pooling3D.Pooling3DType.MAX)
                    .build();
            INDArray gradI = Nd4j.exec(bp)[0];
            // x1 (value 4) is the argmax of both ow=1 and ow=2; x0 (value 3) is the argmax of ow=0 only.
            // gradI[0] = g0 = 10; gradI[1] = g1 + g2 = 7 + 10 = 17.
            assertExact(type + " maxpool3dnew_bp padded window", new double[]{10, 17}, gradI,
                    new long[]{1, 1, 1, 1, 2});
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // 3D max, forward + backward: single 2x2x2 window (the whole volume), distinct values so the argmax is
    // unambiguous. Exact equality (no averaging, no truncation question) across every admitted int type.
    // ------------------------------------------------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMaxPool3dForwardAndBackwardInt(Nd4jBackend backend) {
        for (DataType type : INT_TYPES) {
            INDArray x = intArray(type, new long[]{1, 1, 2, 2, 2}, 3, 1, 7, 2, 5, 8, 4, 6);

            Pooling3DConfig fwdConfig = Pooling3DConfig.builder()
                    .kD(2).kH(2).kW(2).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                    .isNCDHW(true)
                    .build();
            INDArray out = Nd4j.exec(new MaxPooling3D(x, fwdConfig))[0];
            assertExact(type + " maxpool3dnew forward", new double[]{8}, out, new long[]{1, 1, 1, 1, 1});

            Pooling3DConfig bpConfig = Pooling3DConfig.builder()
                    .kD(2).kH(2).kW(2).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                    .isNCDHW(true)
                    .build();
            INDArray gradO = intArray(type, new long[]{1, 1, 1, 1, 1}, 100);
            Pooling3DDerivative bp = Pooling3DDerivative.derivativeBuilder()
                    .inputArrays(new INDArray[]{x, gradO})
                    .pooling3DConfig(bpConfig)
                    .type(Pooling3D.Pooling3DType.MAX)
                    .build();
            INDArray gradI = Nd4j.exec(bp)[0];
            // The winning tap (value 8, flat index 5 in C order) alone receives gradO; every other tap is 0.
            assertExact(type + " maxpool3dnew_bp", new double[]{0, 0, 0, 0, 0, 100, 0, 0}, gradI,
                    new long[]{1, 1, 2, 2, 2});
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // 2D avg, forward + backward with an explicit padded window (VALID mode with pW=1, exclude-padding divisor):
    // the 2D collapse of testAvgPool3dPaddedWindowIntTruncation's window layout (iW=2, kW=2, sW=1, pW=1 gives
    // oW=3 with per-output window sizes {1, 2, 1}); same truncation-sensitive data (sum=7 -> true quotient 3.5).
    // ------------------------------------------------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAvgPool2dPaddedWindowIntTruncation(Nd4jBackend backend) {
        for (DataType type : INT_TYPES) {
            INDArray x = intArray(type, new long[]{1, 1, 1, 2}, 3, 4);

            Pooling2DConfig fwdConfig = Pooling2DConfig.builder()
                    .kH(1).kW(2).sH(1).sW(1).pH(0).pW(1).dH(1).dW(1)
                    .isNHWC(false).divisor(Pooling2D.Divisor.EXCLUDE_PADDING).paddingMode(PaddingMode.VALID)
                    .build();
            INDArray out = Nd4j.exec(new AvgPooling2D(x, fwdConfig))[0];
            // ow=0: window={x0}/1=3; ow=1: window={x0,x1}=7/2=3 (truncated tie); ow=2: window={x1}/1=4.
            assertExact(type + " avgpool2d forward padded window", new double[]{3, 3, 4}, out,
                    new long[]{1, 1, 1, 3});

            Pooling2DConfig bpConfig = Pooling2DConfig.builder()
                    .kH(1).kW(2).sH(1).sW(1).pH(0).pW(1).dH(1).dW(1)
                    .isNHWC(false).divisor(Pooling2D.Divisor.EXCLUDE_PADDING).paddingMode(PaddingMode.VALID)
                    .type(Pooling2D.Pooling2DType.AVG)
                    .build();
            INDArray gradO = intArray(type, new long[]{1, 1, 1, 3}, 10, 7, 10);
            Pooling2DDerivative bp = new Pooling2DDerivative(x, gradO, null, bpConfig);
            INDArray gradI = Nd4j.exec(bp)[0];
            // gradI[0] = g0/1 + g1/2 = 10 + (7/2=3 truncated) = 13; gradI[1] = g1/2 + g2/1 = 3 + 10 = 13.
            assertExact(type + " avgpool2d_bp padded window", new double[]{13, 13}, gradI,
                    new long[]{1, 1, 1, 2});
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // 2D max, forward + backward with the same explicit padded window as testAvgPool2dPaddedWindowIntTruncation
    // above (iW=2, kW=2, sW=1, pW=1 gives oW=3 with per-output window sizes {1, 2, 1}).
    // ------------------------------------------------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMaxPool2dPaddedWindowIntTruncation(Nd4jBackend backend) {
        for (DataType type : INT_TYPES) {
            INDArray x = intArray(type, new long[]{1, 1, 1, 2}, 3, 4);

            Pooling2DConfig fwdConfig = Pooling2DConfig.builder()
                    .kH(1).kW(2).sH(1).sW(1).pH(0).pW(1).dH(1).dW(1)
                    .isNHWC(false).paddingMode(PaddingMode.VALID)
                    .build();
            INDArray out = Nd4j.exec(new MaxPooling2D(x, fwdConfig))[0];
            // ow=0: window={x0}=3; ow=1: window={x0,x1}=max(3,4)=4; ow=2: window={x1}=4.
            assertExact(type + " maxpool2d forward padded window", new double[]{3, 4, 4}, out,
                    new long[]{1, 1, 1, 3});

            Pooling2DConfig bpConfig = Pooling2DConfig.builder()
                    .kH(1).kW(2).sH(1).sW(1).pH(0).pW(1).dH(1).dW(1)
                    .isNHWC(false).paddingMode(PaddingMode.VALID)
                    .type(Pooling2D.Pooling2DType.MAX)
                    .build();
            INDArray gradO = intArray(type, new long[]{1, 1, 1, 3}, 10, 7, 10);
            Pooling2DDerivative bp = new Pooling2DDerivative(x, gradO, null, bpConfig);
            INDArray gradI = Nd4j.exec(bp)[0];
            // x1 (value 4) is the argmax of both ow=1 and ow=2; x0 (value 3) is the argmax of ow=0 only.
            assertExact(type + " maxpool2d_bp padded window", new double[]{10, 17}, gradI,
                    new long[]{1, 1, 1, 2});
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // Native max-pool-style folds (convolutions_pooling2d.cpp/.cu, convolutions_pooling3d.cpp/.cu,
    // max_pooling.cpp/.cu) used to seed their running maximum with -DataTypeUtils::max<T>() instead of the
    // type's own lowest value: for an unsigned T that wraps (max<uint8>()=255, so -255 as uint8 is 1 -- an
    // all-zero window pooled to 1, not 0), and for a signed T it is one more than the true minimum (max<int8>()
    // =127, so -127, not -128 -- a window holding only the type's minimum pooled to minimum+1). The fix
    // (helpers/max_fold_seed.h's maxFoldSeed<T>(), DataTypeUtils::min<T>() for an integer) makes both cases
    // below pool to the window's real, unseeded value. Every window here covers the whole input (no padding
    // clip), so the seed is the only value compared against every real tap and a stale seed cannot hide behind
    // a real value that already exceeds it. dilation2d's integer and BOOL images (the same seed) are covered by
    // Dilation2dApiTest#integerAndBoolImagesMatchFloatComputation.
    // ------------------------------------------------------------------------------------------------------------

    private static final DataType[] UNSIGNED_INT_TYPES =
            {DataType.UINT8, DataType.UINT16, DataType.UINT32, DataType.UINT64};
    private static final DataType[] SIGNED_INT_TYPES =
            {DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64};

    private static double signedMinOf(DataType type) {
        switch (type) {
            // DataType.INT8/INT16/INT32/INT64 are static aliases of these enum constants.
            case BYTE: return Byte.MIN_VALUE;
            case SHORT: return Short.MIN_VALUE;
            case INT: return Integer.MIN_VALUE;
            case LONG: return Long.MIN_VALUE;
            default: throw new IllegalArgumentException("no signed minimum for " + type);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMaxPoolAllZeroWindowSeed(Nd4jBackend backend) {
        Pooling2DConfig cfg2d = Pooling2DConfig.builder()
                .kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .isNHWC(false).paddingMode(PaddingMode.VALID).build();
        Pooling3DConfig cfg3d = Pooling3DConfig.builder()
                .kD(2).kH(2).kW(2).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                .isNCDHW(true).build();
        for (DataType type : UNSIGNED_INT_TYPES) {
            INDArray x2d = intArray(type, new long[]{1, 1, 2, 2}, 0, 0, 0, 0);
            INDArray out2d = Nd4j.exec(new MaxPooling2D(x2d, cfg2d))[0];
            assertExact(type + " maxpool2d all-zero window seed", new double[]{0}, out2d, new long[]{1, 1, 1, 1});

            INDArray x3d = intArray(type, new long[]{1, 1, 2, 2, 2}, 0, 0, 0, 0, 0, 0, 0, 0);
            INDArray out3d = Nd4j.exec(new MaxPooling3D(x3d, cfg3d))[0];
            assertExact(type + " maxpool3dnew all-zero window seed", new double[]{0}, out3d,
                    new long[]{1, 1, 1, 1, 1});

            INDArray[] argmax = Nd4j.exec(new MaxPoolWithArgmax(x2d.dup(), cfg2d));
            assertExact(type + " max_pool_with_argmax all-zero window seed", new double[]{0}, argmax[0],
                    new long[]{1, 1, 1, 1});
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMaxPoolMinValueWindowSeed(Nd4jBackend backend) {
        Pooling2DConfig cfg2d = Pooling2DConfig.builder()
                .kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .isNHWC(false).paddingMode(PaddingMode.VALID).build();
        Pooling3DConfig cfg3d = Pooling3DConfig.builder()
                .kD(2).kH(2).kW(2).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                .isNCDHW(true).build();
        for (DataType type : SIGNED_INT_TYPES) {
            double min = signedMinOf(type);
            INDArray x2d = intArray(type, new long[]{1, 1, 2, 2}, min, min, min, min);
            INDArray out2d = Nd4j.exec(new MaxPooling2D(x2d, cfg2d))[0];
            assertExact(type + " maxpool2d minimum-value window seed", new double[]{min}, out2d,
                    new long[]{1, 1, 1, 1});

            INDArray x3d = intArray(type, new long[]{1, 1, 2, 2, 2}, min, min, min, min, min, min, min, min);
            INDArray out3d = Nd4j.exec(new MaxPooling3D(x3d, cfg3d))[0];
            assertExact(type + " maxpool3dnew minimum-value window seed", new double[]{min}, out3d,
                    new long[]{1, 1, 1, 1, 1});

            INDArray[] argmax = Nd4j.exec(new MaxPoolWithArgmax(x2d.dup(), cfg2d));
            assertExact(type + " max_pool_with_argmax minimum-value window seed", new double[]{min}, argmax[0],
                    new long[]{1, 1, 1, 1});
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // avgpool2d(_bp)/avgpool3dnew(_bp)/maxpool2d_bp/maxpool3dnew_bp DECLARE_TYPES used to admit only
    // {ALL_FLOATS, INT32, INT8, UINT8} even though their CPU/CUDA kernels (pooling2d_/pooling2dBP_/
    // pooling3d_/pooling3dBP_) already instantiate the full SD_NUMERIC_TYPES list. These cases repeat the
    // truncation-sensitive data above (sum=6 over 4 taps -> true quotient 1.5, a tie that truncation and
    // round-to-nearest-even resolve differently) for every integer width newly admitted by that widening:
    // INT16, UINT16, UINT32, INT64, UINT64. maxpool2d/maxpool3dnew forward and max_pool_with_argmax were
    // already unrestricted (setSameMode(true) + ANY) and are covered for every int width by
    // testMaxPoolAllZeroWindowSeed/testMaxPoolMinValueWindowSeed above; only the backward ops needed new
    // coverage here.
    // ------------------------------------------------------------------------------------------------------------

    private static final DataType[] WIDENED_INT_TYPES =
            {DataType.INT16, DataType.UINT16, DataType.UINT32, DataType.INT64, DataType.UINT64};

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAvgPool2dForwardAndBackwardWidenedIntTypes(Nd4jBackend backend) {
        for (DataType type : WIDENED_INT_TYPES) {
            INDArray x = intArray(type, new long[]{1, 1, 2, 2}, 1, 1, 2, 2);

            Pooling2DConfig fwdConfig = Pooling2DConfig.builder()
                    .kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .isNHWC(false).divisor(Pooling2D.Divisor.EXCLUDE_PADDING).paddingMode(PaddingMode.VALID)
                    .build();
            INDArray out = Nd4j.exec(new AvgPooling2D(x, fwdConfig))[0];
            assertExact(type + " avgpool2d forward", new double[]{1}, out, new long[]{1, 1, 1, 1});

            Pooling2DConfig bpConfig = Pooling2DConfig.builder()
                    .kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .isNHWC(false).divisor(Pooling2D.Divisor.EXCLUDE_PADDING).paddingMode(PaddingMode.VALID)
                    .type(Pooling2D.Pooling2DType.AVG)
                    .build();
            INDArray gradO = intArray(type, new long[]{1, 1, 1, 1}, 6);
            Pooling2DDerivative bp = new Pooling2DDerivative(x, gradO, null, bpConfig);
            INDArray gradI = Nd4j.exec(bp)[0];
            assertExact(type + " avgpool2d_bp", new double[]{1, 1, 1, 1}, gradI, new long[]{1, 1, 2, 2});
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAvgPool3dForwardAndBackwardWidenedIntTypes(Nd4jBackend backend) {
        for (DataType type : WIDENED_INT_TYPES) {
            INDArray x = intArray(type, new long[]{1, 1, 2, 2, 2}, 1, 1, 1, 1, 2, 2, 2, 2);

            Pooling3DConfig fwdConfig = Pooling3DConfig.builder()
                    .kD(2).kH(2).kW(2).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                    .isNCDHW(true)
                    .build();
            INDArray out = Nd4j.exec(new AvgPooling3D(x, fwdConfig))[0];
            assertExact(type + " avgpool3dnew forward", new double[]{1}, out, new long[]{1, 1, 1, 1, 1});

            Pooling3DConfig bpConfig = Pooling3DConfig.builder()
                    .kD(2).kH(2).kW(2).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                    .isNCDHW(true)
                    .build();
            INDArray gradO = intArray(type, new long[]{1, 1, 1, 1, 1}, 12);
            Pooling3DDerivative bp = Pooling3DDerivative.derivativeBuilder()
                    .inputArrays(new INDArray[]{x, gradO})
                    .pooling3DConfig(bpConfig)
                    .type(Pooling3D.Pooling3DType.AVG)
                    .build();
            INDArray gradI = Nd4j.exec(bp)[0];
            assertExact(type + " avgpool3dnew_bp", new double[]{1, 1, 1, 1, 1, 1, 1, 1}, gradI,
                    new long[]{1, 1, 2, 2, 2});
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMaxPool2dBackwardWidenedIntTypes(Nd4jBackend backend) {
        for (DataType type : WIDENED_INT_TYPES) {
            INDArray x = intArray(type, new long[]{1, 1, 1, 2}, 3, 4);

            Pooling2DConfig bpConfig = Pooling2DConfig.builder()
                    .kH(1).kW(2).sH(1).sW(1).pH(0).pW(1).dH(1).dW(1)
                    .isNHWC(false).paddingMode(PaddingMode.VALID)
                    .type(Pooling2D.Pooling2DType.MAX)
                    .build();
            INDArray gradO = intArray(type, new long[]{1, 1, 1, 3}, 10, 7, 10);
            Pooling2DDerivative bp = new Pooling2DDerivative(x, gradO, null, bpConfig);
            INDArray gradI = Nd4j.exec(bp)[0];
            // x1 (value 4) is the argmax of both ow=1 and ow=2; x0 (value 3) is the argmax of ow=0 only.
            assertExact(type + " maxpool2d_bp widened int type", new double[]{10, 17}, gradI,
                    new long[]{1, 1, 1, 2});
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMaxPool3dBackwardWidenedIntTypes(Nd4jBackend backend) {
        for (DataType type : WIDENED_INT_TYPES) {
            INDArray x = intArray(type, new long[]{1, 1, 1, 1, 2}, 3, 4);

            Pooling3DConfig bpConfig = Pooling3DConfig.builder()
                    .kD(1).kH(1).kW(2).sD(1).sH(1).sW(1).pD(0).pH(0).pW(1).dD(1).dH(1).dW(1)
                    .isNCDHW(true)
                    .build();
            INDArray gradO = intArray(type, new long[]{1, 1, 1, 1, 3}, 10, 7, 10);
            Pooling3DDerivative bp = Pooling3DDerivative.derivativeBuilder()
                    .inputArrays(new INDArray[]{x, gradO})
                    .pooling3DConfig(bpConfig)
                    .type(Pooling3D.Pooling3DType.MAX)
                    .build();
            INDArray gradI = Nd4j.exec(bp)[0];
            // x1 (value 4) is the argmax of both ow=1 and ow=2; x0 (value 3) is the argmax of ow=0 only.
            assertExact(type + " maxpool3dnew_bp widened int type", new double[]{10, 17}, gradI,
                    new long[]{1, 1, 1, 1, 2});
        }
    }
}
